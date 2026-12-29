"""Manual, bounded Lovelace pilot using the existing ADMETInterpreter client."""
import argparse
import csv
import json
import logging
import math
import os
import platform
import socket
import subprocess
import sys
from importlib.metadata import version
import threading
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import build_opener, ProxyHandler, Request

from admet_interpreter.catalog import load_catalog, resource, validate_schema
from admet_interpreter.common import digest, fingerprint, read_csv, write_json
from admet_interpreter.config import load_yaml
from admet_interpreter.ingestion import resolve_columns
from admet_interpreter.llm import (LlamaServerClient, NoRedirect, response_contract, interpretation_version,
                                   reasoning_record, request_with_retries)
from admet_interpreter.quality import assess_endpoint, coverage
from admet_interpreter.state import run_lock

from .pilot_server import preflight, start_owned, sample_selected, stop_owned, owns_loopback_listener

PILOT_ADDENDUM = (
    "Write the interpretation in Spanish. The raw_value and original_percentile fields are exact source text. "
    "Blank or null fields are missing; status and flags qualify the numerical interpretation. "
    "Quote exact original numbers when describing findings, and identify the corresponding endpoint IDs. "
    "A completely missing prediction profile requires explicit abstention; never infer ADMET from SMILES. "
    "Explain oral chronic CNS context, including desirable properties, unfavorable signals and tradeoffs. "
    "No molecular target, dose, efficacy, ranking or definitive safety judgment may be inferred."
)


INTEGRATED_PILOT_ADDENDUM = (
    "Read endpoint rows using endpoint_columns. The zero-based definition_index selects a row in definitions, "
    "whose fields are definition_columns. Use the original values and endpoint-specific quality notes. "
    "Only cite numerals in structured citations, not in observation or recommendation text."
)


def pilot_contract(cfg):
    version = interpretation_version(cfg["inference"])
    prompt_version, prompt, schema = response_contract(version)
    addendum = INTEGRATED_PILOT_ADDENDUM if version == 2 else PILOT_ADDENDUM
    return prompt_version, prompt, schema, addendum


def pilot_code_hash():
    module = Path(__file__).parent
    import admet_interpreter.llm as llm_module
    return fingerprint({str(path.name): digest(path) for path in
                        (module / "pilot_2a.py", module / "pilot_server.py", Path(llm_module.__file__))})


def settings(path, csv_override=None, root_override=None):
    path = Path(path).resolve()
    cfg = load_yaml(path)
    if cfg["schema_version"] != 1 or not cfg["pilot_id"].replace("_", "").replace("-", "").isalnum():
        raise ValueError("Invalid pilot identity")
    rows = cfg["case_rows"]
    version = interpretation_version(cfg["inference"])
    minimum = 2 if version == 2 else 5
    if not minimum <= len(rows) <= 10 or len(set(rows)) != len(rows) or any(type(i) is not int or i < 1 for i in rows):
        raise ValueError(f"Choose {minimum}–10 distinct positive data record numbers")
    if version == 2 and cfg["missing_control_rows"]:
        raise ValueError("Integrated interpretation requires prediction data; keep missing controls in the legacy pilot")
    if not set(cfg["missing_control_rows"]) <= set(rows):
        raise ValueError("Missing controls must belong to selected rows")
    server = cfg["server"]
    if (len(server["gpu_ids"]) != 2 or len(set(map(str, server["gpu_ids"]))) != 2
            or len(server["tensor_split"]) != 2 or any(not math.isfinite(x) or x <= 0 for x in server["tensor_split"])
            or server["parallel"] != 1 or server["split_mode"] not in ("layer", "row")):
        raise ValueError("Pilot requires two distinct GPUs, two positive split proportions and one slot")
    inference = cfg["inference"]
    if not (0 < inference["max_tokens"] < server["context_size"] and inference["timeout_seconds"] > 0
            and math.isfinite(inference["temperature"]) and inference["temperature"] >= 0
            and inference["structured_output"] in ("json_schema", "json_object", "prompt")
            and inference["cache_prompt"] is False):
        raise ValueError("Invalid comparable inference settings")
    for key in ("context_size", "gpu_layers", "batch_size", "threads", "startup_timeout_seconds", "sample_interval_seconds", "stop_timeout_seconds"):
        if not math.isfinite(server[key]) or server[key] <= 0:
            raise ValueError(f"Invalid server setting: {key}")
    if not 1024 <= server["port"] <= 65535 or not 0 <= server["max_idle_vram_mib"]:
        raise ValueError("Invalid port or idle-memory guard")
    margin = inference.get("context_margin_tokens", 0)
    if type(margin) is not int or margin < 0 or inference["max_tokens"] + margin >= server["context_size"]:
        raise ValueError("Invalid context safety margin")
    if version == 2 and margin <= 0:
        raise ValueError("Integrated pilot requires a positive context safety margin")
    if set(cfg["models"]) != {"deepseek", "qwen3"}:
        raise ValueError("Both model definitions required")
    cfg["profile"] = load_yaml(path.parent / cfg["profile"])
    validate_schema("profile.schema.json", cfg["profile"])
    cfg["input_csv"] = str(Path(csv_override or cfg["input_csv"]).resolve())
    cfg["output_root"] = str(Path(root_override).resolve() if root_override else (path.parent / cfg["output_root"]).resolve())
    return cfg


def common_hash(cfg):
    return fingerprint({key: value for key, value in cfg.items() if key not in ("input_csv", "output_root")})


def pilot_dir(cfg):
    return Path(cfg["output_root"]) / cfg["pilot_id"]


def prepare(cfg):
    source = Path(cfg["input_csv"])
    actual_hash = digest(source)
    if actual_hash != cfg["input_sha256"]:
        raise ValueError("Input CSV hash differs from the audited source; do not reuse row numbers")
    columns, rows = read_csv(source)
    if digest(source) != actual_hash:
        raise ValueError("Input changed during preparation")
    catalog, catalog_hash = load_catalog()
    definitions = catalog["endpoints"]
    mapping = resolve_columns(columns, definitions)
    if any(pair["value"] is None or pair["percentile"] is None for pair in mapping.values()):
        raise ValueError("Pilot requires all 52 original prediction/percentile pairs")
    packets = []
    selected = []
    for index in cfg["case_rows"]:
        row = rows[index - 1]
        selected.append(row)
        assessments = [assess_endpoint(row, item, mapping[item["id"]]) for item in definitions]
        cov = coverage(assessments, [item["id"] for item in definitions])
        missing = index in cfg["missing_control_rows"]
        if missing != (cov["valid"] == 0):
            raise ValueError(f"Unexpected data availability at record {index}")
        # Compact packet keeps exact original numbers and flags, without redundant nested metadata.
        data = []
        for item, definition in zip(assessments, definitions, strict=True):
            record = {key: item[key] for key in ("endpoint_id", "raw_value", "status", "flags", "unit",
                                                  "original_percentile", "percentile_status")}
            record.update({key: definition[key] for key in ("kind", "species", "interpretation", "quality_notes")})
            data.append(record)
        packets.append({"row_id": f"row_{index:08d}", "smiles": None if missing else row["SMILES"],
                        "structure_status": "invalid_smiles_in_historical_qc" if missing else "historical_qc_valid",
                        "profile": cfg["profile"], "endpoints": data,
                        "coverage": cov, "reference_metadata": {"percentiles": "original DrugBank ranks; predicted reference, not desirability"},
                        "evidence_ids": [],
                        "instruction": ("All predictions are missing. Explicitly abstain from molecular ADMET conclusions; report missing data."
                                        if missing else "Use only these predictions; quote source values and endpoint IDs for main observations. "
                                        "Discuss oral, chronic CNS context, relevant compromises and uncertainties. "
                                        "Do not infer molecular target, dose, actual unbound brain exposure or clinical safety.")})
    directory = pilot_dir(cfg)
    directory.mkdir(parents=True, mode=0o700, exist_ok=False)
    write_json(directory / "packets.json", packets)
    with (directory / "selected.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["pilot_source_record", *columns])
        writer.writeheader()
        for index, row in zip(cfg["case_rows"], selected, strict=True):
            writer.writerow({"pilot_source_record": index, **row})
    prompt_version, prompt, schema, addendum = pilot_contract(cfg)
    write_json(directory / "pilot_manifest.json", {
        "config_hash": common_hash(cfg), "input_sha256": actual_hash, "source": str(source),
        "catalog_hash": catalog_hash, "packet_hash": digest(directory / "packets.json"),
        "selected_csv_hash": digest(directory / "selected.csv"), "rows": cfg["case_rows"],
        "prompt_version": prompt_version, "prompt_hash": fingerprint(prompt + addendum), "pilot_code_hash": pilot_code_hash(),
        "schema_hash": fingerprint(resource(schema)), "profile": cfg["profile"],
        "effective_config": cfg,
    })
    return directory


def frozen_packets(cfg):
    directory = pilot_dir(cfg)
    manifest = json.loads((directory / "pilot_manifest.json").read_text())
    _, prompt, schema, addendum = pilot_contract(cfg)
    if (manifest["config_hash"] != common_hash(cfg) or manifest["packet_hash"] != digest(directory / "packets.json")
            or manifest["selected_csv_hash"] != digest(directory / "selected.csv")
            or manifest["prompt_hash"] != fingerprint(prompt + addendum)
            or manifest["pilot_code_hash"] != pilot_code_hash()
            or manifest["schema_hash"] != fingerprint(resource(schema))
            or manifest["catalog_hash"] != load_catalog()[1]):
        raise ValueError("Frozen pilot inputs or implementation changed; use a new pilot ID")
    packets = json.loads((directory / "packets.json").read_text())
    if [p["row_id"] for p in packets] != [f"row_{i:08d}" for i in cfg["case_rows"]]:
        raise ValueError("Frozen packet identities differ")
    return packets


def response_metrics(result, wall):
    raw = result.get("response") or {}
    if not raw and result.get("errors"):
        candidate = result["errors"][-1].get("raw_response")
        if isinstance(candidate, dict):
            raw = candidate
    usage = raw.get("usage") or {}
    timings = raw.get("timings") or {}
    completion = usage.get("completion_tokens")
    return {"prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": completion,
            "wall_seconds": wall,
            "completion_tokens_per_wall_second": completion / wall if isinstance(completion, int) and wall is not None and wall > 0 else None,
            "native_decode_tokens_per_second": timings.get("predicted_per_second"),
            "native_prompt_tokens_per_second": timings.get("prompt_per_second"),
            "native_timings": timings, "usage": usage,
            "finish_reason": (raw.get("choices") or [{}])[0].get("finish_reason")}


class RecordedTransport:
    def __init__(self, base_url, directory, row_id, inference, context_size, owner_check):
        self.url = base_url + "/chat/completions"
        self.directory = directory
        self.row_id = row_id
        self.inference = inference
        self.context_size = context_size
        self.owner_check = owner_check
        self.wall_seconds = None

    def _post(self, url, payload):
        if not self.owner_check():
            raise RuntimeError("Loopback listener is not owned by the launched server")
        request = Request(url, data=json.dumps(payload, allow_nan=False).encode(), headers={"Content-Type": "application/json"}, method="POST")
        opener = build_opener(ProxyHandler({}), NoRedirect())
        with opener.open(request, timeout=self.inference["timeout_seconds"]) as response:
            return response.read()

    def _check_context(self, payload):
        base = self.url.removesuffix("/v1/chat/completions")
        try:
            template_request = {"messages": payload["messages"]}
            if "chat_template_kwargs" in payload:
                template_request["chat_template_kwargs"] = payload["chat_template_kwargs"]
            rendered = json.loads(self._post(base + "/apply-template", template_request))
            tokenized = json.loads(self._post(base + "/tokenize", {"content": rendered["prompt"], "add_special": True}))
            tokens = tokenized["tokens"]
            if not isinstance(tokens, list) or not tokens:
                raise ValueError("Server returned no valid token list")
            count = len(tokens)
        except (HTTPError, KeyError, ValueError, OSError) as exc:
            write_json(self.directory / f"{self.row_id}.context.json", {"status": "unavailable", "reason": str(exc)[:300]})
            if interpretation_version(self.inference) == 2:
                raise ValueError("Cannot verify integrated-pilot context budget") from exc
            return
        margin = self.inference.get("context_margin_tokens", 0)
        remaining = self.context_size - count - self.inference["max_tokens"]
        write_json(self.directory / f"{self.row_id}.context.json", {"status": "estimated_from_server_template",
            "prompt_tokens": count, "max_tokens": self.inference["max_tokens"], "context_size": self.context_size,
            "required_margin_tokens": margin, "remaining_tokens": remaining, "fits": remaining >= margin})
        if remaining < margin:
            raise ValueError("Rendered prompt plus output budget exceeds configured context or required margin")

    def __call__(self, payload):
        payload["cache_prompt"] = self.inference["cache_prompt"]
        payload["messages"][0]["content"] += "\n" + (INTEGRATED_PILOT_ADDENDUM if interpretation_version(self.inference) == 2 else PILOT_ADDENDUM)
        write_json(self.directory / f"{self.row_id}.request.json", payload)
        self._check_context(payload)
        started = time.monotonic()
        try:
            raw = self._post(self.url, payload)
        except HTTPError as exc:
            (self.directory / f"{self.row_id}.http_error.txt").write_bytes(exc.read())
            raise
        finally:
            self.wall_seconds = time.monotonic() - started
        (self.directory / f"{self.row_id}.response.json").write_bytes(raw)
        return json.loads(raw)


def monitor(proc, cfg, directory, selected, done, reason):
    while not done.is_set():
        try:
            if (directory / "stop.request").exists():
                raise RuntimeError("Manual stop requested")
            sample_selected(directory, selected, proc.pid, "inference")
        except Exception as exc:
            reason.append(str(exc))
            if proc.poll() is None:
                proc.terminate()  # only the direct, unreaped child
            return
        done.wait(cfg["server"]["sample_interval_seconds"])


def run_model(cfg, model_id):
    packets = frozen_packets(cfg)
    root = pilot_dir(cfg)
    directory = root / model_id
    model = cfg["models"][model_id]
    # One server from our pilot root at a time; additionally check physical occupancy.
    with run_lock(Path(cfg["output_root"]) / ".llama_pilot.lock"):
        directory.mkdir(mode=0o700, exist_ok=False)
        proc = None
        thread = None
        done = threading.Event()
        reason = []
        reports = []
        logger = logging.getLogger("pilot")
        logger.setLevel(logging.INFO)
        handler = logging.FileHandler(directory / "pilot.log")
        logger.addHandler(handler)
        try:
            proc = start_owned(cfg["server"], model, directory)
            plan = json.loads((directory / "server_manifest.json").read_text())
            write_json(directory / "experiment.json", {"model": model_id, "common_config_hash": common_hash(cfg),
                "packet_hash": digest(root / "packets.json"), "parameters": cfg["inference"],
                "python": platform.python_version(), "python_executable": sys.executable, "platform": platform.platform(),
                "dependencies": {"PyYAML": version("PyYAML"), "jsonschema": version("jsonschema")},
                "gpu_uuids": [gpu["uuid"] for gpu in plan["selected"]],
                "driver_versions": [gpu["driver_version"] for gpu in plan["selected"]],
                "model_sha256": plan["gguf_sha256"], "binary_sha256": plan["binary_sha256"]})
            thread = threading.Thread(target=monitor, args=(proc, cfg, directory, plan["selected"], done, reason), daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{cfg['server']['port']}/v1"
            for packet in packets:
                if reason or proc.poll() is not None:
                    raise RuntimeError("Server stopped during pilot: " + "; ".join(reason))
                if not owns_loopback_listener(proc.pid, cfg["server"]["port"]):
                    raise RuntimeError("Owned listener unavailable")
                transport = RecordedTransport(base, directory, packet["row_id"], cfg["inference"],
                                              cfg["server"]["context_size"],
                                              lambda: proc.poll() is None and owns_loopback_listener(proc.pid, cfg["server"]["port"]))
                client = LlamaServerClient({"base_url": base, "model_id": model["alias"], **cfg["inference"]},
                                           transport=transport)
                start = time.monotonic()
                result = request_with_retries(client, packet, 0, logger)
                total_wall = time.monotonic() - start
                metrics = response_metrics(result, transport.wall_seconds)
                metrics["total_case_seconds"] = total_wall
                report = {"row_id": packet["row_id"], "packet_hash": fingerprint(packet),
                          "metrics": metrics, **result}
                if interpretation_version(cfg["inference"]) == 2:
                    context_file = directory / f"{packet['row_id']}.context.json"
                    context = json.loads(context_file.read_text()) if context_file.exists() else {"status": "not_checked"}
                    actual = metrics["prompt_tokens"]
                    if isinstance(actual, int):
                        available = cfg["server"]["context_size"] - cfg["inference"]["max_tokens"] - actual
                        context["actual_prompt_tokens"] = actual
                        context["actual_remaining_tokens"] = available
                        context["actual_fits_margin"] = available >= cfg["inference"]["context_margin_tokens"]
                    report["context_budget"] = context
                write_json(directory / f"{packet['row_id']}.evaluation.json", report)
                if interpretation_version(cfg["inference"]) == 2:
                    raw = result.get("response")
                    if not raw and result.get("errors"):
                        raw = result["errors"][-1].get("raw_response")
                    reasoning = reasoning_record(raw) if isinstance(raw, dict) else reasoning_record({})
                    write_json(directory / f"{packet['row_id']}.reasoning.json", reasoning)
                    if result["status"] == "completed":
                        write_json(directory / f"{packet['row_id']}.interpretation.json", result["result"])
                reports.append({"row_id": packet["row_id"], "status": result["status"], **report["metrics"]})
            if reason:
                raise RuntimeError("; ".join(reason))
        finally:
            done.set()
            if thread is not None:
                thread.join(timeout=35)
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=cfg["server"]["stop_timeout_seconds"])
                except subprocess.TimeoutExpired:
                    reason.append("Own server did not stop after SIGTERM; inspect process record")
            samples = []
            path = directory / "gpu_samples.jsonl"
            if path.exists():
                samples = [json.loads(line) for line in path.read_text().splitlines()]
            peaks = {}
            for sample in samples:
                for gpu in sample["devices"]:
                    peak = peaks.setdefault(gpu["uuid"], {"device_peak_mib": 0, "own_process_peak_mib": None})
                    peak["device_peak_mib"] = max(peak["device_peak_mib"], int(gpu["used_mib"]))
                for own in sample["own_processes"]:
                    if own["used_mib"].isdigit():
                        peak = peaks[own["uuid"]]
                        peak["own_process_peak_mib"] = max(peak["own_process_peak_mib"] or 0, int(own["used_mib"]))
            write_json(directory / "summary.json", {"expected": len(packets), "attempted": len(reports),
                "schema_valid": sum(r["status"] == "completed" for r in reports), "reports": reports,
                "gpu_peaks_sampled": peaks, "monitor_errors": reason,
                "server_exit_confirmed": proc is not None and proc.poll() is not None})
            logger.removeHandler(handler)
            handler.close()
            if proc is not None and proc.poll() is None:
                raise RuntimeError("Could not confirm owned server stopped; inspect summary and stop record")
        return directory


def compare(cfg):
    packets = frozen_packets(cfg)
    root = pilot_dir(cfg)
    runs = {model: json.loads((root / model / "experiment.json").read_text()) for model in cfg["models"]}
    for key in ("common_config_hash", "packet_hash", "parameters", "binary_sha256", "gpu_uuids", "driver_versions"):
        if runs["deepseek"][key] != runs["qwen3"][key]:
            raise ValueError(f"Incomparable runs: {key}")
    summaries = {model: json.loads((root / model / "summary.json").read_text()) for model in cfg["models"]}
    by_case = []
    for packet in packets:
        row = {"row_id": packet["row_id"], "packet_hash": fingerprint(packet)}
        for model in cfg["models"]:
            path = root / model / f"{packet['row_id']}.evaluation.json"
            if path.exists():
                result = json.loads(path.read_text())
                if result["packet_hash"] != row["packet_hash"]:
                    raise ValueError("Case packet diverged between models")
                row[model] = {"status": result["status"], "metrics": result["metrics"]}
            else:
                row[model] = {"status": "not_attempted"}
        requests = {}
        for model in cfg["models"]:
            request_file = root / model / f"{packet['row_id']}.request.json"
            if request_file.exists():
                payload = json.loads(request_file.read_text())
                payload.pop("model")
                requests[model] = fingerprint(payload)
        if len(requests) == 2 and len(set(requests.values())) != 1:
            raise ValueError(f"Different actual request parameters for {packet['row_id']}")
        row["request_hashes_excluding_model_alias"] = requests
        by_case.append(row)
    report = {"scope": "technical_pilot_only", "runs": runs, "summaries": summaries, "cases": by_case}
    if interpretation_version(cfg["inference"]) == 2:
        historical = root.parent / "alzheimer_2a_v1"
        baseline = {}
        for packet in packets:
            for folder in (historical / "deepseek", historical):
                path = folder / f"{packet['row_id']}.response.json"
                if path.exists():
                    raw = json.loads(path.read_text())
                    request_path = folder / f"{packet['row_id']}.request.json"
                    evaluation_path = folder / f"{packet['row_id']}.evaluation.json"
                    old_request = json.loads(request_path.read_text()) if request_path.exists() else {}
                    old_evaluation = json.loads(evaluation_path.read_text()) if evaluation_path.exists() else {}
                    baseline[packet["row_id"]] = {"source": str(path), "sha256": digest(path),
                        "original_max_tokens": old_request.get("max_tokens"),
                        "status": old_evaluation.get("status"),
                        **response_metrics({"response": raw}, old_evaluation.get("metrics", {}).get("wall_seconds"))}
                    break
        report["historical_deepseek"] = {"cases": baseline,
            "note": "Historical comparison changes both prompt and generation budget; not a controlled attribution of effects."}
    write_json(root / "comparison.json", report)
    review = root / "manual_review.csv"
    if not review.exists():
        columns = ["row_id", "model", "json_status", "numeric_fidelity", "invalid_missing_handling",
                   "contextual_interpretation", "tradeoffs", "unsupported_claims", "reviewer_notes"]
        with review.open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            for item in by_case:
                for model in cfg["models"]:
                    writer.writerow({"row_id": item["row_id"], "model": model, "json_status": item[model]["status"]})
    return root / "comparison.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--csv", help="Override source location, hash must match")
    parser.add_argument("--output-root")
    parser.add_argument("action", choices=("prepare", "preflight", "run", "stop", "compare"))
    parser.add_argument("--model", choices=("deepseek", "qwen3"))
    args = parser.parse_args()
    cfg = settings(args.config, args.csv, args.output_root)
    if args.action == "prepare":
        print(prepare(cfg))
    elif args.action == "compare":
        print(compare(cfg))
    else:
        if not args.model:
            parser.error("--model required")
        if args.action == "preflight":
            plan = preflight(cfg["server"], cfg["models"][args.model])
            print(json.dumps({key: value for key, value in plan.items() if key != "help"}, indent=2))
        elif args.action == "run":
            directory = run_model(cfg, args.model)
            print(directory)
            summary = json.loads((directory / "summary.json").read_text())
            if summary["schema_valid"] != summary["expected"] or not summary["server_exit_confirmed"]:
                return 2
        else:
            if socket.gethostname().split(".")[0] != cfg["server"]["hostname"]:
                raise RuntimeError("Stop requests must be issued on configured node")
            directory = pilot_dir(cfg) / args.model
            # The supervisor notices this request and terminates only its own child.
            if not (directory / "server_process.json").exists():
                raise ValueError("No recorded server for this run")
            (directory / "stop.request").touch()
            try:
                print(stop_owned(directory, cfg["server"]["stop_timeout_seconds"]))
            except (OSError, RuntimeError) as exc:
                print(f"Stop request recorded. If active, the supervisor will terminate its own child. Confirm exit. {exc}")


if __name__ == "__main__":
    raise SystemExit(main())
