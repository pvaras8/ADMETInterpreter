import copy
import json
import logging
from pathlib import Path

import pytest

from admet_interpreter.catalog import load_catalog
from admet_interpreter.llm import (
    AREAS, CITATION_KINDS, LlamaServerClient, compact_packet, request_with_retries,
    validate_integrated,
)
from tools import pilot_2a as pilot


@pytest.fixture
def packet():
    endpoints = []
    values = {"HIA_Hou": "0.997", "BBB_Martins": "0.75", "PPBR_AZ": "90",
              "CYP3A4_Veith": "0.1", "Half_Life_Obach": "12", "hERG": "0.8",
              "VDss_Lombardo": "-2"}
    for e in load_catalog()[0]["endpoints"]:
        if e["id"] in values:
            key = e["id"]
            endpoints.append({"endpoint_id": key, "kind": e["kind"], "unit": e["units"],
                              "species": e["species"], "interpretation": e["interpretation"],
                              "quality_notes": e["quality_notes"], "raw_value": values[key],
                              "original_percentile": "80.25", "percentile_status": "valid",
                              "status": "physically_impossible" if key == "VDss_Lombardo" else "valid",
                              "flags": ["physically_impossible"] if key == "VDss_Lombardo" else []})
    return {"row_id": "row_test", "endpoints": endpoints, "profile": {},
            "coverage": {"expected": 7, "valid": 6}, "reference_metadata": {},
            "smiles": "C", "evidence_ids": []}


def citation(packet, key, percentile=False):
    e = next(e for e in packet["endpoints"] if e["endpoint_id"] == key)
    return {"endpoint_id": key,
            "kind": "drugbank_percentile" if percentile else CITATION_KINDS[e["kind"]],
            "value": e["original_percentile"] if percentile else e["raw_value"],
            "unit": "percentile" if percentile else e["unit"],
            "status": e["percentile_status"] if percentile else e["status"]}


def valid_result(packet):
    keys = ["HIA_Hou", "BBB_Martins", "PPBR_AZ", "CYP3A4_Veith", "Half_Life_Obach", "hERG"]
    findings = [{"area": area, "observation": "Señal predictiva relevante.",
                 "citations": [citation(packet, key)], "uncertainty": "Requiere confirmación."}
                for area, key in zip(AREAS, keys, strict=True)]
    return {"schema_version": 2, "row_id": packet["row_id"], "findings": findings,
            "tradeoffs": [
                {"observation": "Exposición y riesgo en conflicto.",
                 "citations": [citation(packet, "HIA_Hou"), citation(packet, "hERG"), citation(packet, "hERG", True)],
                 "uncertainty": "Exposición real desconocida."},
                {"observation": "Permeabilidad y distribución interactúan.",
                 "citations": [citation(packet, "BBB_Martins"), citation(packet, "PPBR_AZ")],
                 "uncertainty": "Fracción libre cerebral desconocida."}],
            "recommended_experiments": [
                {"experiment": "Confirmar permeabilidad.", "endpoint_ids": ["BBB_Martins"]},
                {"experiment": "Medir bloqueo de canal.", "endpoint_ids": ["hERG"]}],
            "limitations": [
                {"text": "Semivida con fiabilidad reducida; unión a proteínas depende de exposición.",
                 "endpoint_ids": ["Half_Life_Obach", "PPBR_AZ"], "citations": []},
                {"text": "Volumen imposible, no interpreta distribución.",
                 "endpoint_ids": ["VDss_Lombardo"], "citations": [citation(packet, "VDss_Lombardo")]}]}


def test_compact_table_preserves_data(packet):
    compressed = compact_packet(packet)
    columns = compressed["definition_columns"]
    data_columns = compressed["endpoint_columns"]
    for row, original in zip(compressed["endpoints"], packet["endpoints"], strict=True):
        reconstructed = dict(zip(data_columns, row, strict=True))
        index = reconstructed.pop("definition_index (zero-based)")
        reconstructed.update(zip(columns, compressed["definitions"][index], strict=True))
        assert reconstructed == original


@pytest.mark.parametrize("field,value", [
    ("endpoint_id", "invented"), ("kind", "regression_prediction"), ("value", "0.5"),
    ("unit", "%"), ("status", "missing"),
])
def test_bad_citation_rejected(packet, field, value):
    result = valid_result(packet)
    result["findings"][0]["citations"][0][field] = value
    with pytest.raises(ValueError):
        validate_integrated(result, packet)


def test_integrated_valid_and_quality_checks(packet):
    result = valid_result(packet)
    assert validate_integrated(result, packet) == result
    bad = copy.deepcopy(result)
    bad["findings"][0]["observation"] = "La absorción fue del 90%."
    with pytest.raises(ValueError, match="Numerical claim"):
        validate_integrated(bad, packet)
    bad = copy.deepcopy(result)
    bad["findings"][0]["citations"] = [citation(packet, "VDss_Lombardo", True)]
    with pytest.raises(ValueError, match="Invalid or missing"):
        validate_integrated(bad, packet)
    bad = copy.deepcopy(result)
    bad["limitations"][0]["endpoint_ids"] = []
    with pytest.raises(ValueError, match="unacknowledged"):
        validate_integrated(bad, packet)
    bad = copy.deepcopy(result)
    bad["findings"] = bad["findings"][:4]
    with pytest.raises(Exception):
        validate_integrated(bad, packet)


def test_integrated_client_and_truncated_reasoning(packet):
    result = valid_result(packet)
    captured = []
    def transport(payload):
        captured.append(payload)
        return {"choices": [{"finish_reason": "stop", "message": {
            "content": json.dumps(result), "reasoning_content": "razonamiento"}}]}
    config = {"base_url": "http://127.0.0.1:8080/v1", "model_id": "mock", "max_tokens": 4096,
              "interpretation_version": 2}
    client = LlamaServerClient(config, transport)
    response = client.interpret(packet)
    assert response["result"] == result
    assert response["reasoning"]["reasoning_content"] == "razonamiento"
    assert isinstance(json.loads(captured[0]["messages"][1]["content"])["endpoints"][0], list)
    incomplete = LlamaServerClient(config, lambda _: {"choices": [{"finish_reason": "length",
        "message": {"content": "{", "reasoning_content": "razonamiento parcial"}}]})
    rejected = request_with_retries(incomplete, packet, 0, logging.getLogger("test"))
    assert rejected["status"] == "failed"
    assert rejected["errors"][0]["reasoning"]["reasoning_content"] == "razonamiento parcial"


def test_v2_context_margin_and_unavailable(tmp_path, monkeypatch):
    cfg = {"interpretation_version": 2, "max_tokens": 4096, "context_margin_tokens": 512, "cache_prompt": False}
    transport = pilot.RecordedTransport("http://127.0.0.1:8080/v1", tmp_path, "case",
                                        cfg, 12288, lambda: True)
    calls = []

    def too_large(url, payload):
        calls.append(url)
        if url.endswith("/apply-template"):
            return b'{"prompt":"test"}'
        return json.dumps({"tokens": [1] * 7681}).encode()

    monkeypatch.setattr(transport, "_post", too_large)
    with pytest.raises(ValueError, match="required margin"):
        transport({"messages": [{"role": "system", "content": "test"}]})
    assert len(calls) == 2

    def missing(url, payload):
        raise OSError("no tokenizer")

    monkeypatch.setattr(transport, "_post", missing)
    with pytest.raises(ValueError, match="Cannot verify"):
        transport({"messages": [{"role": "system", "content": "test"}]})


def test_integrated_two_model_run_separates_reasoning(tmp_path, monkeypatch):
    import csv
    from admet_interpreter.common import digest

    root = Path(__file__).resolve().parents[1]
    cfg = pilot.settings(root / "configs/pilots/lovelace_2a_v2.yaml", root_override=tmp_path)
    keys = [e["id"] for e in load_catalog()[0]["endpoints"]]
    source = tmp_path / "source.csv"
    with source.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["SMILES"] + ["ADMET_" + k for k in keys] +
                        ["ADMET_" + k + "_drugbank_approved_percentile" for k in keys])
        for _ in range(2):
            writer.writerow(["CC"] + ["-2" if key == "VDss_Lombardo" else "1" for key in keys] + ["20"] * 52)
    cfg.update(input_csv=str(source), input_sha256=digest(source), case_rows=[1, 2])
    directory = pilot.prepare(cfg)
    packets = {p["row_id"]: p for p in pilot.frozen_packets(cfg)}

    class FakeProcess:
        pid = 123
        stopped = False

        def poll(self):
            return 0 if self.stopped else None

        def terminate(self):
            self.stopped = True

        def wait(self, timeout):
            return 0

    def fake_start(server, model, directory):
        (directory / "server_manifest.json").write_text(json.dumps({
            "selected": [{"uuid": "GPU-0", "driver_version": "test"}, {"uuid": "GPU-1", "driver_version": "test"}],
            "gguf_sha256": model["alias"], "binary_sha256": "same"
        }))
        return FakeProcess()

    def fake_monitor(proc, cfg, directory, selected, done, reason):
        done.wait()

    def fake_post(self, url, payload):
        if url.endswith("/apply-template"):
            return b'{"prompt":"test"}'
        if url.endswith("/tokenize"):
            return b'{"tokens":[1,2]}'
        wire = json.loads(payload["messages"][1]["content"])
        packet = packets[wire["row_id"]]
        response = valid_result(packet)
        return json.dumps({"choices": [{"message": {"content": json.dumps(response), "reasoning_content": "mock"},
                                       "finish_reason": "stop"}],
                           "usage": {"prompt_tokens": 2, "completion_tokens": 10}}).encode()

    monkeypatch.setattr(pilot, "start_owned", fake_start)
    monkeypatch.setattr(pilot, "monitor", fake_monitor)
    monkeypatch.setattr(pilot, "owns_loopback_listener", lambda *args: True)
    monkeypatch.setattr(pilot.RecordedTransport, "_post", fake_post)
    for model in ("deepseek", "qwen3"):
        output = pilot.run_model(cfg, model)
        summary = json.loads((output / "summary.json").read_text())
        assert summary["schema_valid"] == 2
        for row in packets:
            assert json.loads((output / f"{row}.reasoning.json").read_text())["reasoning_content"] == "mock"
            assert json.loads((output / f"{row}.interpretation.json").read_text())["schema_version"] == 2
            assert json.loads((output / f"{row}.evaluation.json").read_text())["context_budget"]["actual_fits_margin"]
    report = json.loads(pilot.compare(cfg).read_text())
    assert len(report["cases"]) == 2
    assert (directory / "manual_review.csv").exists()


def test_percentile_must_accompany_original(packet):
    result = valid_result(packet)
    result["findings"][0]["citations"] = [citation(packet, "HIA_Hou", True)]
    with pytest.raises(ValueError, match="requires the original"):
        validate_integrated(result, packet)
