import csv
import json
from pathlib import Path

import pytest

from admet_interpreter.catalog import load_catalog
from admet_interpreter.common import read_csv
from admet_interpreter.ingestion import resolve_columns, smiles_column
from admet_interpreter.quality import assess_endpoint, coverage
from admet_interpreter.reference import rank_percentile, Reference


@pytest.fixture
def endpoints():
    return load_catalog()[0]["endpoints"]


def test_catalog(endpoints):
    assert len(endpoints) == 52
    assert {kind: sum(e["kind"] == kind for e in endpoints) for kind in ("descriptor", "classification", "regression")} == {
        "descriptor": 11, "classification": 31, "regression": 10
    }
    assert all(e["interpretation"] for e in endpoints)


def test_invalid_predictions_and_coverage(endpoints):
    selected = [next(e for e in endpoints if e["id"] == key) for key in ("PPBR_AZ", "Half_Life_Obach", "VDss_Lombardo", "BBB_Martins")]
    row = {"ADMET_PPBR_AZ": "101.2", "ADMET_Half_Life_Obach": "-3", "ADMET_VDss_Lombardo": "900",
           "ADMET_PPBR_AZ_drugbank_approved_percentile": "99.5", "ADMET_BBB_Martins": ""}
    mapping = resolve_columns(row, selected)
    results = [assess_endpoint(row, e, mapping[e["id"]]) for e in selected]
    assert [r["status"] for r in results] == ["physically_impossible", "physically_impossible", "valid", "missing"]
    assert results[0]["raw_value"] == "101.2"
    assert results[0]["original_percentile"] == "99.5"
    assert results[1]["value"] == -3
    assert "outside_observed_training_range" in results[2]["flags"]
    cov = coverage(results, [e["id"] for e in selected])
    assert cov["valid_fraction"] == 0.25
    assert cov["unknown_fraction"] == 0.75
    assert cov["valid_pairs"] == 0


def test_units_numeric_and_ambiguous(endpoints):
    endpoint = next(e for e in endpoints if e["id"] == "PPBR_AZ")
    with pytest.raises(ValueError, match="Ambiguous"):
        resolve_columns(["ADMET_PPBR_AZ", "PPBR_AZ"], [endpoint])
    row = {"PPBR_AZ": "55", "ADMET_PPBR_AZ": "invalid"}
    pair = resolve_columns(row, [endpoint], {"PPBR_AZ": {"value": "PPBR_AZ", "units": "fraction"}})
    assert assess_endpoint(row, endpoint, pair["PPBR_AZ"])["status"] == "unit_mismatch"
    pair = resolve_columns(row, [endpoint], {"PPBR_AZ": {"value": "ADMET_PPBR_AZ"}})
    assert assess_endpoint(row, endpoint, pair["PPBR_AZ"])["status"] == "not_numeric"
    with pytest.raises(ValueError):
        smiles_column(["SMILES", "smiles"])


def test_reference_rank_and_conditional(tmp_path, endpoints):
    endpoint = next(e for e in endpoints if e["id"] == "PPBR_AZ")
    path = tmp_path / "reference.csv"
    path.write_text("smiles,PPBR_AZ,group\nC,10,central\nCC,10,central\nCCC,90,central\nCCCC,110,central\nCCO,30,peripheral\n")
    ref = Reference({"id": "test", "csv": str(path), "exclude_invalid": True, "filters": {"group": ["central"]}}, [endpoint])
    row = {"PPBR_AZ": "10", "PPBR_AZ_drugbank_approved_percentile": "75"}
    item = assess_endpoint(row, endpoint, resolve_columns(row, [endpoint])["PPBR_AZ"])
    ref.apply(item)
    assert item["alternative_percentiles"]["test"]["reference_n"] == 3
    assert item["alternative_percentiles"]["test"]["value"] == 50
    assert item["original_percentile"] == "75"
    assert rank_percentile([1, 1, 3], 0) == 0
    assert rank_percentile([1, 1, 3], 4) == 100
    assert rank_percentile([], 4) is None


def test_csv_rejects_duplicate_and_bad_width(tmp_path):
    p = tmp_path / "input.csv"
    p.write_text("SMILES,SMILES\nC,C\n")
    with pytest.raises(ValueError):
        read_csv(p)
    p.write_text("SMILES,ID\nC\n")
    with pytest.raises(ValueError):
        read_csv(p)


def test_atc_percentile_alias(endpoints):
    endpoint = next(e for e in endpoints if e["id"] == "BBB_Martins")
    row = {"BBB_Martins": "0.5", "ADMET_BBB_Martins_drugbank_approved_nervous system_percentile": "40"}
    item = assess_endpoint(row, endpoint, resolve_columns(row, [endpoint])["BBB_Martins"])
    assert item["original_percentile"] == "40"
    assert item["percentile_status"] == "valid"


def test_structure_states():
    from admet_interpreter.quality import structure_status
    assert structure_status("") == "missing"
    assert structure_status("C") == "present_unverified"
    pytest.importorskip("rdkit")
    assert structure_status("C", True) == "valid_smiles"
    assert structure_status("not smiles", True) == "invalid_smiles"


def test_mismatched_unit_is_not_a_physical_conclusion(endpoints):
    endpoint = next(e for e in endpoints if e["id"] == "PPBR_AZ")
    row = {"PPBR_AZ": "200"}
    pair = resolve_columns(row, [endpoint], {"PPBR_AZ": {"units": "unknown"}})
    assessment = assess_endpoint(row, endpoint, pair["PPBR_AZ"])
    assert assessment["status"] == "unit_mismatch"
    assert assessment["raw_value"] == "200"
    assert "above_physical_maximum" not in assessment["flags"]
