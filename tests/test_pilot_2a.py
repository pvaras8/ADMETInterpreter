import csv
import json
from pathlib import Path

import pytest
import yaml

from admet_interpreter.catalog import load_catalog
from admet_interpreter.common import digest
from tools import pilot_2a as pilot
from tools import pilot_server as server


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/pilots/lovelace_2a.yaml"


def gpu(index, used="0", util="0"):
    return {"index": str(index), "uuid": f"GPU-{index}", "name": "Tesla V100-PCIE-16GB",
            "total_mib": "16160", "used_mib": used, "utilization": util, "driver_version": "test"}


def test_server_command_and_gpu_guards():
    config = pilot.settings(CONFIG)["server"]
    snapshot = {"devices": [gpu(0), gpu(1), gpu(2, "2000")], "processes": []}
    assert [g["uuid"] for g in server.select_idle_gpus(config, snapshot)] == ["GPU-0", "GPU-1"]
    with pytest.raises(RuntimeError, match="outside inherited"):
        server.select_idle_gpus(config, snapshot, "2,3")
    snapshot["processes"] = [{"uuid": "GPU-1", "pid": 42}]
    with pytest.raises(RuntimeError, match="occupied"):
        server.select_idle_gpus(config, snapshot)
    model = pilot.settings(CONFIG)["models"]["deepseek"]
    args = server.server_command(config, model)
    assert args[args.index("--host") + 1] == "127.0.0.1"
    assert args[args.index("--tensor-split") + 1] == "1,1"
    assert args[args.index("--parallel") + 1] == "1"
    with pytest.raises(RuntimeError, match="flags"):
        server.verify_flags("--model --host", args)


def test_listener_only_exact_loopback():
    table = "header\n0: 0100007F:46A1 00000000:0000 0A 0:0 00:0 0 1 0 123\n1: 00000000:46A1 00000000:0000 0A 0:0 00:0 0 1 0 456"
    assert server.listener_inodes(table, 18081) == {"123"}


def test_stop_refuses_recycled_identity(tmp_path, monkeypatch):
    (tmp_path / "server_process.json").write_text(json.dumps({"pid": 123}))
    monkeypatch.setattr(server, "same_process", lambda _: False)
    assert server.stop_owned(tmp_path, 1) == "already_stopped_or_identity_changed"


def mock_config(tmp_path):
    cfg = pilot.settings(CONFIG, root_override=tmp_path)
    catalog, _ = load_catalog()
    keys = [x["id"] for x in catalog["endpoints"]]
    file = tmp_path / "source.csv"
    columns = ["SMILES"] + [f"ADMET_{k}" for k in keys] + [f"ADMET_{k}_drugbank_approved_percentile" for k in keys]
    with file.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for i in range(5):
            writer.writerow(["C"] + ([""] * 104 if i == 4 else ["1"] * 52 + ["20"] * 52))
    cfg["input_csv"] = str(file)
    cfg["input_sha256"] = digest(file)
    cfg["case_rows"] = [1, 2, 3, 4, 5]
    cfg["missing_control_rows"] = [5]
    return cfg


def test_freeze_and_missing_control(tmp_path):
    cfg = mock_config(tmp_path)
    directory = pilot.prepare(cfg)
    packets = pilot.frozen_packets(cfg)
    assert len(packets) == 5
    assert len(packets[0]["endpoints"]) == 52
    assert packets[0]["endpoints"][0]["raw_value"] == "1"
    assert packets[-1]["smiles"] is None
    assert packets[-1]["coverage"]["valid"] == 0
    with pytest.raises(FileExistsError):
        pilot.prepare(cfg)
    cfg["inference"]["seed"] = 99
    with pytest.raises(ValueError, match="Frozen pilot"):
        pilot.frozen_packets(cfg)


def test_mocked_sequential_pilot(tmp_path, monkeypatch):
    cfg = mock_config(tmp_path)
    root = pilot.prepare(cfg)
    children = []

    class FakeProcess:
        pid = 123
        stopped = False

        def poll(self):
            return 0 if self.stopped else None

        def terminate(self):
            self.stopped = True

        def wait(self, timeout):
            return 0

    def fake_start(cfg, model, directory):
        assert not children or children[-1].stopped
        child = FakeProcess()
        children.append(child)
        (directory / "server_manifest.json").write_text(json.dumps({
            "selected": [gpu(0), gpu(1)], "gguf_sha256": model["alias"], "binary_sha256": "same"
        }))
        return child

    def fake_monitor(proc, cfg, directory, selected, done, reason):
        done.wait()

    def fake_post(self, url, payload):
        if url.endswith("/apply-template"):
            return b'{"prompt":"test"}'
        if url.endswith("/tokenize"):
            return b'{"tokens":[1,2]}'
        packet = json.loads(payload["messages"][1]["content"])
        response = {"schema_version": 1, "row_id": packet["row_id"], "findings": [],
                    "tradeoffs": [], "recommended_experiments": [], "limitations": ["mock"]}
        return json.dumps({"choices": [{"message": {"content": json.dumps(response)}, "finish_reason": "stop"}],
                           "usage": {"prompt_tokens": 2, "completion_tokens": 10}}).encode()

    monkeypatch.setattr(pilot, "start_owned", fake_start)
    monkeypatch.setattr(pilot, "monitor", fake_monitor)
    monkeypatch.setattr(pilot, "owns_loopback_listener", lambda *args: True)
    monkeypatch.setattr(pilot.RecordedTransport, "_post", fake_post)
    for model in ("deepseek", "qwen3"):
        output = pilot.run_model(cfg, model)
        summary = json.loads((output / "summary.json").read_text())
        assert summary["schema_valid"] == 5
        assert summary["server_exit_confirmed"]
    result = json.loads(pilot.compare(cfg).read_text())
    assert len(result["cases"]) == 5
    assert all(len(set(case["request_hashes_excluding_model_alias"].values())) == 1 for case in result["cases"])
    assert (root / "manual_review.csv").exists()


def test_context_overflow_stops_completion(tmp_path, monkeypatch):
    transport = pilot.RecordedTransport("http://127.0.0.1:18081/v1", tmp_path, "case",
                                        {"cache_prompt": False, "max_tokens": 10, "timeout_seconds": 1},
                                        12, lambda: True)
    calls = []

    def fake_post(url, payload):
        calls.append(url)
        if url.endswith("/apply-template"):
            return b'{"prompt":"test"}'
        return b'{"tokens":[1,2,3]}'

    monkeypatch.setattr(transport, "_post", fake_post)
    with pytest.raises(ValueError, match="exceeds configured context"):
        transport({"messages": [{"role": "system", "content": "test"}]})
    assert len(calls) == 2


def test_independent_probe_review(tmp_path):
    from tools.audit_probe_report import review
    from tools.probe_regression import TARGETS

    csv_path = tmp_path / "historical.csv"
    ref_path = tmp_path / "reference.csv"
    report_path = tmp_path / "probe.json"
    csv_path.write_text(",".join(["ADMET_" + key for key in TARGETS] +
                               ["ADMET_" + key + "_drugbank_approved_percentile" for key in TARGETS]) +
                        "\n" + ",".join(["1"] * 5 + ["50"] * 5) + "\n")
    ref_path.write_text(",".join(TARGETS) + "\n" + ",".join(["1"] * 5) + "\n")
    report_path.write_text(json.dumps({"input_sha256": digest(csv_path),
                                      "inverse_checks": [{"inverse_matches": True}], "ensemble_matches": True,
                                      "observations": [{"source_record": 1, "endpoints": {
                                          key: {"historical_matches": True} for key in TARGETS}}]}))
    result = review(report_path, csv_path, ref_path)
    assert result["inverse_checks_passed"]
    assert len(result["percentile_checks"]) == 5
    assert all(x["recomputed_original_percentile"] == 100 for x in result["percentile_checks"])
