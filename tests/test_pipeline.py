import csv
import json

import pytest
import yaml

from admet_interpreter.benchmark import ARMS, overlap_report
from admet_interpreter.llm import LlamaServerClient, local_endpoint
from admet_interpreter.pipeline import run


def setup_run(tmp_path, enabled=True):
    source = tmp_path / "input.csv"
    source.write_text("SMILES,ID,extra,ADMET_PPBR_AZ,ADMET_PPBR_AZ_drugbank_approved_percentile,AINT_row_id\nCC,0001,quoted text,110,99,original\nCC,0002,extra,45,20,second\nC,0003,missing,,,third\n")
    config = {
        "schema_version": 1, "run_id": "integration", "input": {"csv": "input.csv"},
        "output": {"root": "runs"},
        "profile": {"schema_version": 1, "id": "test", "target": {"name": "example"}, "indication": "test",
                    "site_of_action": "peripheral", "compartment": "peripheral", "bbb_requirement": "avoided",
                    "route": "oral", "regimen": "chronic"},
        "llm": {"enabled": enabled, "base_url": "http://127.0.0.1:8080/v1", "model_id": "local",
                "model_revision": "mock-sha256", "family": "qwen3", "max_tokens": 128, "max_molecules": 3, "retries": 0},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return path, source, config


def mock_response(packet):
    return {"schema_version": 1, "row_id": packet["row_id"], "findings": [], "tradeoffs": [],
            "recommended_experiments": [], "limitations": ["mock"]}


class MockClient:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def interpret(self, packet):
        self.calls.append(packet["row_id"])
        result = mock_response(packet)
        if self.fail:
            result["row_id"] = "wrong"
        return {"result": result, "usage": {}}


def test_pipeline_resume_and_preservation(tmp_path):
    path, source, _ = setup_run(tmp_path)
    original = source.read_bytes()
    client = MockClient()
    output = run(path, client=client)
    assert client.calls == ["row_00000002"]
    with (output / "results.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert [r["ID"] for r in rows] == ["0001", "0002", "0003"]
    assert rows[0]["ADMET_PPBR_AZ"] == "110"
    assert rows[0]["AINT_row_id"] == "original"
    assert rows[0]["AINT_AINT_row_id"] == "row_00000001"
    assert source.read_bytes() == original
    details = [json.loads(line) for line in (output / "details.jsonl").read_text().splitlines()]
    assert len(details) == 3
    assert details[0]["coverage"]["expected"] == 52
    assert details[0]["coverage"]["unknown_fraction"] == 1
    assert details[1]["llm"]["status"] == "completed"
    again = MockClient()
    assert run(path, resume=True, client=again) == output
    assert again.calls == []
    source.write_text(source.read_text().replace("45,20", "46,20"))
    with pytest.raises(ValueError, match="manifest mismatch"):
        run(path, resume=True, client=again)


def test_failed_response_can_resume(tmp_path):
    path, _, _ = setup_run(tmp_path)
    output = run(path, client=MockClient(fail=True))
    summary = json.loads((output / "summary.json").read_text())
    assert summary["llm_statuses"]["failed"] == 1
    client = MockClient()
    run(path, resume=True, client=client)
    assert client.calls == ["row_00000002"]
    assert json.loads((output / "summary.json").read_text())["llm_statuses"]["completed"] == 1


@pytest.mark.parametrize("family,thinking", [("deepseek", True), ("qwen3", False)])
def test_llama_adapter_mock_transport(family, thinking):
    calls = []
    packet = {"row_id": "row_a", "endpoints": [], "evidence_ids": []}
    result = mock_response(packet)
    def transport(payload):
        calls.append(payload)
        text = json.dumps(result)
        if thinking:
            text = "<think>test</think>" + text
        return {"choices": [{"message": {"content": text}, "finish_reason": "stop"}], "usage": {"total_tokens": 10}}
    client = LlamaServerClient({"base_url": "http://localhost:8080/v1", "family": family, "model_id": family,
                                "max_tokens": 128, "enable_thinking": thinking}, transport)
    assert client.interpret(packet)["result"] == result
    assert calls[0]["response_format"]["type"] == "json_schema"
    assert calls[0]["chat_template_kwargs"]["enable_thinking"] is thinking
    assert client.url == "http://127.0.0.1:8080/v1/chat/completions"


@pytest.mark.parametrize("url", ["https://example.com/v1", "http://example.com", "http://127.0.0.1@example.com", "http://127.0.0.1/v1?redirect=x"])
def test_remote_url_rejected(url):
    with pytest.raises(ValueError):
        local_endpoint(url)


def test_benchmark_overlap(tmp_path):
    first = tmp_path / "a.csv"
    second = tmp_path / "b.csv"
    first.write_text("SMILES\nC\nCC\nCC\n")
    second.write_text("smiles\nCC\nCCC\n")
    report = overlap_report([{"id": "FDA", "csv": str(first)}, {"id": "training", "csv": str(second)}])
    assert report["comparisons"][0]["shared_keys"] == 1
    assert report["populations"]["FDA"]["unique_keys"] == 2
    assert report["independence"] == "not_established"
    assert len(ARMS) == 6


def test_cache_reused_between_identical_runs(tmp_path):
    path, _, config = setup_run(tmp_path)
    client = MockClient()
    run(path, client=client)
    assert len(client.calls) == 1
    config["run_id"] = "repeat"
    path.write_text(yaml.safe_dump(config))
    client = MockClient()
    output = run(path, client=client)
    assert client.calls == []
    detail = [json.loads(line) for line in (output / "details.jsonl").read_text().splitlines()][1]
    assert detail["llm"]["cache_hit"] is True


def test_preflight_has_no_output(tmp_path):
    path, _, _ = setup_run(tmp_path, enabled=False)
    report = run(path, preflight=True)
    assert report["rows"] == 3
    assert len(report["column_mapping"]) == 52
    assert not (tmp_path / "runs").exists()


def test_cache_disabled_for_replicates(tmp_path):
    path, _, config = setup_run(tmp_path)
    config["llm"]["use_cache"] = False
    path.write_text(yaml.safe_dump(config))
    first = MockClient()
    run(path, client=first)
    config["run_id"] = "replicate"
    path.write_text(yaml.safe_dump(config))
    second = MockClient()
    run(path, client=second)
    assert first.calls == second.calls == ["row_00000002"]


def test_preflight_benchmark_plan(tmp_path):
    path, _, _ = setup_run(tmp_path, enabled=False)
    m = run(path, preflight=True)
    plan = m["benchmark_plan"]
    assert [arm["id"] for arm in plan["arms"]] == list("ABCDEF")
    assert len({arm["common_input_hash"] for arm in plan["arms"]}) == 1
    assert all(arm["status"] == "not_executed" for arm in plan["arms"])


def test_interrupted_run_resumes(tmp_path):
    path, _, _ = setup_run(tmp_path)
    class InterruptClient(MockClient):
        def interpret(self, packet):
            if self.fail:
                raise KeyboardInterrupt
            return super().interpret(packet)
    with pytest.raises(KeyboardInterrupt):
        run(path, client=InterruptClient(fail=True))
    client = InterruptClient()
    output = run(path, resume=True, client=client)
    assert client.calls == ["row_00000002"]
    assert json.loads((output / "summary.json").read_text())["rows"] == 3


def test_rejects_bad_json_and_unknown_endpoint():
    from admet_interpreter.llm import decode_response, validate_interpretation
    with pytest.raises(ValueError, match="Duplicate JSON"):
        decode_response('{"a": 1, "a": 2}')
    packet = {"row_id": "row_a"}
    result = mock_response(packet)
    result["findings"].append({"endpoint_ids": ["unknown"], "observation": "test", "uncertainties": [], "evidence_ids": []})
    with pytest.raises(ValueError, match="unknown endpoint"):
        validate_interpretation(result, "row_a", ["PPBR_AZ"])


def test_invalid_llm_response_retained():
    import logging
    from admet_interpreter.llm import request_with_retries
    malformed = {"choices": [{"message": {"content": "not JSON"}, "finish_reason": "stop"}]}
    client = LlamaServerClient({"base_url": "http://127.0.0.1:8080/v1", "model_id": "mock", "max_tokens": 64},
                               lambda payload: malformed)
    response = request_with_retries(client, {"row_id": "x", "endpoints": []}, 0, logging.getLogger("test"))
    assert response["status"] == "failed"
    assert response["errors"][0]["raw_response"] == malformed
