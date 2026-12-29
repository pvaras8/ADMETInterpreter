"""Summarize a completed independent regression audit and check original ranks."""
import argparse
import csv
import json
from pathlib import Path

from admet_interpreter.common import digest, write_json
from admet_interpreter.reference import rank_percentile
from .probe_regression import TARGETS


def review(report_path, csv_path, reference_path):
    report = json.loads(report_path.read_text())
    if report["input_sha256"] != digest(csv_path):
        raise ValueError("Audit report refers to a different historical CSV")
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    with reference_path.open(encoding="utf-8-sig", newline="") as handle:
        reference = list(csv.DictReader(handle))
    distributions = {key: sorted(float(row[key]) for row in reference) for key in TARGETS}
    checks = []
    for case in report["observations"]:
        row = rows[case["source_record"] - 1]
        for key in TARGETS:
            raw = float(row["ADMET_" + key])
            original = float(row[f"ADMET_{key}_drugbank_approved_percentile"])
            calculated = rank_percentile(distributions[key], raw)
            checks.append({"record": case["source_record"], "endpoint": key, "original_value": raw,
                           "original_percentile": original, "recomputed_original_percentile": calculated,
                           "difference_percentage_points": calculated - original,
                           "reference_size": len(distributions[key]),
                           "historical_prediction_matches_cpu": case["endpoints"][key]["historical_matches"]})
    return {"report_sha256": digest(report_path), "input_sha256": digest(csv_path),
            "reference_sha256": digest(reference_path),
            "inverse_checks_passed": all(check["inverse_matches"] for check in report["inverse_checks"]),
            "ensemble_matches": report["ensemble_matches"], "percentile_checks": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output must be a new file")
    result = review(args.report, args.csv, args.reference)
    write_json(args.output, result)
    print(args.output)


if __name__ == "__main__":
    main()
