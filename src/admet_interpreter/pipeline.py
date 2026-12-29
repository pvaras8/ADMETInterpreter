"""Run preflight, row-quality checks, optional pilot interpretation and export."""
import csv
import json
import logging
import platform
import sys
from importlib.metadata import version
from pathlib import Path
from collections import Counter

from . import __version__
from .benchmark import benchmark_plan, overlap_report
from .catalog import load_catalog, resource
from .common import atomic_write, canonical_json, digest, fingerprint, write_json
from .config import load_config
from .ingestion import load_candidates
from .llm import LlamaServerClient, PROMPT_VERSION, SYSTEM_PROMPT, request_with_retries, local_endpoint, validate_interpretation
from .quality import assess_endpoint, coverage, structure_status
from .reference import Reference
from .state import State, run_lock


def _implementation_hash():
    root = Path(__file__).parent
    return fingerprint({str(path.relative_to(root)): digest(path)
                        for path in sorted(root.rglob("*"))
                        if path.is_file() and path.suffix in (".py", ".json")})


def _prepare(config):
    catalog, catalog_hash = load_catalog(Path(config["catalog"]) if config.get("catalog") else None)
    endpoints = catalog["endpoints"]
    input_path = Path(config["input"]["csv"])
    input_hash = digest(input_path)
    columns, rows, structure, identity, mapping = load_candidates(input_path, endpoints, config["input"])
    if digest(input_path) != input_hash:
        raise ValueError("Input changed during reading")
    expected = config.get("coverage", {}).get("expected_endpoints", [item["id"] for item in endpoints])
    if set(expected) - set(mapping):
        raise ValueError("Unknown coverage endpoint")
    specs = config.get("references", [])
    if len({item["id"] for item in specs}) != len(specs):
        raise ValueError("Duplicate reference IDs")
    references = [Reference(item, endpoints) for item in specs]
    llm = config.get("llm", {})
    if llm.get("enabled"):
        local_endpoint(llm["base_url"])
    source_file = config["input"].get("provenance_file")
    provenance = {"input_file": str(input_path), "input_sha256": input_hash,
                  "upstream_manifest": {"path": source_file, "sha256": digest(Path(source_file))} if source_file else None,
                  "catalog_version": catalog["catalog_version"], "catalog_hash": catalog_hash,
                  "catalog_source": catalog["source"], "original_percentile_method": "as_supplied",
                  "original_reference_identity": "not_verified_from_csv"}
    populations = [{"id": "candidates", "csv": str(input_path), "smiles_column": structure}] + config.get("populations", [])
    overlap = overlap_report(populations, config.get("overlap", {}).get("identity", "exact"))
    if overlap["populations"]["candidates"]["sha256"] != input_hash:
        raise ValueError("Input changed during population analysis")
    dependencies = {"PyYAML": version("PyYAML"), "jsonschema": version("jsonschema")}
    if config["input"].get("validate_smiles") or config.get("overlap", {}).get("identity", "exact") != "exact":
        from rdkit import rdBase
        dependencies["rdkit"] = rdBase.rdkitVersion
    ids = [row[identity] for row in rows if identity is not None and row[identity].strip()]
    manifest = {"schema_version": 1, "software_version": __version__, "python": platform.python_version(),
                "python_executable": sys.executable, "platform": platform.platform(),
                "input_identity": {"smiles_column": structure, "id_column": identity,
                                   "nonempty_ids": len(ids), "duplicate_id_records": len(ids) - len(set(ids))},
                "implementation_hash": _implementation_hash(), "dependencies": dependencies,
                "config_hash": fingerprint(config), "config": config, "provenance": provenance, "references": [r.provenance for r in references],
                "population_overlap": overlap, "prompt_version": PROMPT_VERSION,
                "prompt_hash": fingerprint(SYSTEM_PROMPT), "response_schema_hash": fingerprint(resource("interpretation.schema.json")),
                "column_mapping": mapping, "expected_endpoints": expected, "rows": len(rows), "columns": columns}
    manifest["benchmark_plan"] = benchmark_plan(manifest)
    return manifest, endpoints, rows, structure, identity, references


def _output_mapping(columns):
    names = ("row_id", "structure_status", "valid_endpoints", "expected_endpoints", "coverage", "unknown_fraction",
             "valid_pair_fraction", "extreme_count", "quality_issues", "llm_status", "detail_id")
    used = set(columns)
    result = {}
    for name in names:
        column = "AINT_" + name
        while column in used:
            column = "AINT_" + column
        result[name] = column
        used.add(column)
    return result


def _export(run_dir, columns, rows, state, output_map):
    def write_csv(handle):
        writer = csv.DictWriter(handle, fieldnames=columns + list(output_map.values()))
        writer.writeheader()
        for row, detail in zip(rows, state.iter_rows(), strict=True):
            cov = detail["coverage"]
            fields = {"row_id": detail["row_id"], "structure_status": detail["structure_status"],
                      "valid_endpoints": cov["valid"], "expected_endpoints": cov["expected"],
                      "coverage": cov["valid_fraction"], "unknown_fraction": cov["unknown_fraction"],
                      "valid_pair_fraction": cov["pair_fraction"], "extreme_count": cov["extreme_count"],
                      "quality_issues": canonical_json(cov["issue_counts"]), "llm_status": detail["llm"]["status"],
                      "detail_id": detail["row_id"]}
            writer.writerow({**row, **{output_map[key]: value for key, value in fields.items()}})
    atomic_write(run_dir / "results.csv", write_csv)
    def write_details(handle):
        for detail in state.iter_rows():
            handle.write(canonical_json(detail) + "\n")
    atomic_write(run_dir / "details.jsonl", write_details)
    statuses = Counter()
    endpoint_states = {}
    all_missing = 0
    impossible = 0
    for detail in state.iter_rows():
        statuses[detail["llm"]["status"]] += 1
        all_missing += int(detail["coverage"]["valid"] == 0)
        impossible += int(any(e["status"] == "physically_impossible" for e in detail["endpoints"]))
        for endpoint in detail["endpoints"]:
            endpoint_states.setdefault(endpoint["endpoint_id"], Counter())[endpoint["status"]] += 1
    summary = {"rows": len(rows), "llm_statuses": dict(statuses),
               "endpoint_statuses": {key: dict(value) for key, value in endpoint_states.items()},
               "all_missing_rows": all_missing,
               "rows_with_physically_impossible": impossible,
               "output_columns": output_map}
    write_json(run_dir / "summary.json", summary)
    return summary


def run(config_path, *, resume=False, preflight=False, client=None):
    config = load_config(config_path)
    manifest, endpoints, rows, structure, identity, references = _prepare(config)
    manifest["client_kind"] = (
        f"{type(client).__module__}.{type(client).__qualname__}" if client is not None else "llama-server"
    ) if config.get("llm", {}).get("enabled") else "disabled"
    if preflight:
        return manifest
    run_dir = Path(config["output"]["root"]) / config["run_id"]
    if not resume:
        run_dir.mkdir(parents=True, exist_ok=False)
    elif not run_dir.is_dir():
        raise ValueError("Cannot resume nonexistent run")
    with run_lock(run_dir / ".lock"):
        manifest_path = run_dir / "manifest.json"
        if resume:
            if not manifest_path.exists() or json.loads(manifest_path.read_text()) != manifest:
                raise ValueError("Resume manifest mismatch; start a new run")
        else:
            write_json(manifest_path, manifest)
        logger = logging.getLogger(f"admet_interpreter.{config['run_id']}")
        logger.setLevel(logging.INFO)
        logger.propagate = False
        handler = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
        state = State(run_dir / "state.sqlite")
        cache = None
        try:
            llm = config.get("llm", {})
            enabled = llm.get("enabled", False)
            if enabled and client is None:
                client = LlamaServerClient(llm)
            logger.info("Starting %s; %d records; LLM=%s; resume=%s", config["run_id"], len(rows), enabled, resume)
            limit = llm.get("max_molecules", 0)
            if enabled and llm.get("use_cache", True):
                cache = State(run_dir.parent / ".inference_cache.sqlite")
            for index, row in enumerate(rows):
                row_id = f"row_{index+1:08d}"
                previous = state.get_row(row_id)
                if previous and previous["llm"]["status"] != "failed":
                    continue
                assessments = [assess_endpoint(row, item, manifest["column_mapping"][item["id"]]) for item in endpoints]
                for item in assessments:
                    for reference in references:
                        reference.apply(item)
                cov = coverage(assessments, manifest["expected_endpoints"])
                structure_state = structure_status(row[structure], config["input"].get("validate_smiles", False))
                detail = {"schema_version": 1, "row_id": row_id, "source_row_number": index + 1,
                          "source_row_hash": fingerprint(row), "source_id": row[identity] if identity else None,
                          "smiles": row[structure], "structure_status": structure_state,
                          "provenance": manifest["provenance"], "coverage": cov, "endpoints": assessments,
                          "llm": {"status": "disabled" if not enabled else "outside_pilot_limit"}}
                if enabled and index < limit:
                    if structure_state in ("missing", "invalid_smiles") or cov["valid"] == 0:
                        detail["llm"] = {"status": "insufficient_input"}
                    else:
                        packet = {"row_id": row_id, "smiles": row[structure], "profile": config["profile"],
                                  "endpoints": assessments, "definitions": endpoints,
                                  "coverage": cov, "reference_metadata": manifest["references"], "evidence_ids": []}
                        cache_key = fingerprint({"packet": packet, "llm": llm, "prompt": manifest["prompt_hash"],
                                                 "schema": manifest["response_schema_hash"], "catalog": manifest["provenance"]["catalog_hash"],
                                                 "implementation": manifest["implementation_hash"], "client": manifest["client_kind"]})
                        cached = cache.cache_get(cache_key) if cache else None
                        if cached is not None:
                            validate_interpretation(cached["result"], row_id, [item["endpoint_id"] for item in assessments])
                            detail["llm"] = {**cached, "cache_hit": True}
                        else:
                            response = request_with_retries(client, packet, llm.get("retries", 2), logger)
                            detail["llm"] = {**response, "cache_hit": False}
                            if response["status"] == "completed" and cache is not None:
                                cache.cache_put(cache_key, response)
                state.save(row_id, detail)
                if (index + 1) % 100 == 0:
                    logger.info("Committed through record %d", index + 1)
            summary = _export(run_dir, manifest["columns"], rows, state, _output_mapping(manifest["columns"]))
            logger.info("Exported %d rows; LLM states: %s", len(rows), summary["llm_statuses"])
            return run_dir
        finally:
            if cache is not None:
                cache.close()
            state.close()
            logger.removeHandler(handler)
            handler.close()
