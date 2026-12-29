"""Check numerical integrity and quantify information coverage, not desirability."""
import math

MISSING = {"", "na", "n/a", "nan", "null", "none"}


def parse_number(raw):
    if raw is None or raw.strip().lower() in MISSING:
        return None, "missing"
    try:
        value = float(raw)
    except ValueError:
        return None, "not_numeric"
    if not math.isfinite(value):
        return None, "non_finite"
    return value, "valid"


def physical_issue(value, endpoint):
    bounds = endpoint["physical_bounds"]
    if bounds["minimum"] is not None and value < bounds["minimum"]:
        return "below_physical_minimum"
    if bounds["maximum"] is not None and value > bounds["maximum"]:
        return "above_physical_maximum"
    if bounds["integer"] and not value.is_integer():
        return "noninteger_count"
    return None


def assess_endpoint(row, endpoint, pair):
    raw = row[pair["value"]] if pair["value"] else None
    original_percentile = row[pair["percentile"]] if pair["percentile"] else None
    value, state = parse_number(raw)
    flags = []
    percentile, percentile_state = parse_number(original_percentile)
    if percentile_state == "valid" and not 0 <= percentile <= 100:
        percentile_state = "out_of_range"
    declared = pair["declared_units"]
    unit_state = "assumed_from_catalog" if declared is None else "declared_match"
    if declared is not None and declared != endpoint["units"]:
        unit_state = "declared_mismatch"
        flags.append("unit_mismatch")
        if state == "valid":
            state = "unit_mismatch"
    elif state == "valid":
        issue = physical_issue(value, endpoint)
        if issue:
            state = "physically_impossible"
            flags.append(issue)
    observed = endpoint["training_observed_range"]
    if state == "valid" and observed and not observed[0] <= value <= observed[1]:
        flags.append("outside_observed_training_range")
    if percentile_state != "valid":
        flags.append(f"percentile_{percentile_state}")
    if state != "valid" and state not in flags:
        flags.append(state)
    return {
        "endpoint_id": endpoint["id"], "raw_value": raw, "value": value,
        "status": state, "flags": flags, "unit": endpoint["units"],
        "declared_unit": declared, "unit_status": unit_state,
        "original_percentile": original_percentile, "percentile_value": percentile,
        "percentile_status": percentile_state, "source_columns": pair,
        "quality_notes": endpoint["quality_notes"], "alternative_percentiles": {},
    }


def coverage(assessments, expected):
    by_id = {item["endpoint_id"]: item for item in assessments}
    active = [by_id[key] for key in expected]
    total = len(active)
    valid = sum(item["status"] == "valid" for item in active)
    paired = sum(item["status"] == "valid" and item["percentile_status"] == "valid" for item in active)
    issue_counts = {}
    for item in active:
        if item["status"] != "valid":
            issue_counts[item["status"]] = issue_counts.get(item["status"], 0) + 1
    training_extremes = sum("outside_observed_training_range" in item["flags"] for item in active)
    reference_extremes = sum(any(flag.startswith("outside_reference_range:") for flag in item["flags"]) for item in active)
    return {
        "expected": total, "valid": valid, "valid_fraction": valid / total,
        "unknown_fraction": (total - valid) / total, "valid_pairs": paired,
        "pair_fraction": paired / total, "issue_counts": issue_counts,
        "extreme_count": sum(any(flag == "outside_observed_training_range" or flag.startswith("outside_reference_range:")
                                 for flag in item["flags"]) for item in active),
        "outside_training_range_count": training_extremes, "outside_reference_range_count": reference_extremes,
        "model_limitation_count": sum(bool(item["quality_notes"]) for item in active),
        "individual_predictive_uncertainty": "not_available_from_input",
    }


def structure_status(smiles, check_rdkit=False):
    if not smiles.strip():
        return "missing"
    if not check_rdkit:
        return "present_unverified"
    from rdkit import Chem
    from rdkit import rdBase
    with rdBase.BlockLogs():
        try:
            molecule = Chem.MolFromSmiles(smiles)
        except Exception:
            return "invalid_smiles"
    return "valid_smiles" if molecule is not None and molecule.GetNumAtoms() else "invalid_smiles"
