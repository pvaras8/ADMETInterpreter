"""Opt-in CPU-only diagnostic for historical ADMET-AI regression checkpoints.

This tool is independent of the interpreter and is never executed by its CLI.
"""
import argparse
import csv
import hashlib
import json
import math
import platform
import sys
from pathlib import Path


TARGETS = (
    "PPBR_AZ", "VDss_Lombardo", "Half_Life_Obach",
    "Clearance_Hepatocyte_AZ", "Clearance_Microsome_AZ",
)


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True, help="Directory containing ensemble subdirectories")
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--rows", type=int, nargs="+", required=True, help="1-based data record numbers; small pilot, at most 10")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--atol", type=float, required=True, help="Numerical comparison tolerance")
    parser.add_argument("--rtol", type=float, required=True)
    parser.add_argument("--execute", action="store_true", help="Explicitly run the CPU diagnostic")
    args = parser.parse_args()
    if not args.execute:
        parser.error("Provide --execute after authorizing the pilot")
    if len(args.rows) > 10 or len(set(args.rows)) != len(args.rows) or min(args.rows) < 1:
        parser.error("Select 1–10 distinct positive data record numbers")
    if any(not math.isfinite(value) or value < 0 for value in (args.atol, args.rtol)):
        parser.error("Numerical tolerances must be nonnegative")
    if args.output.exists() or args.output.resolve() == args.csv.resolve():
        parser.error("Output must be a new file")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.repo.resolve()))

    import numpy as np
    import torch
    import chemprop
    import admet_ai
    from admet_ai import ADMETModel
    from rdkit import Chem, rdBase

    if not Path(admet_ai.__file__).resolve().is_relative_to(args.repo.resolve()):
        raise RuntimeError("The imported ADMET-AI package is not from --repo")
    with args.csv.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    selected = [rows[number - 1] for number in args.rows]
    smiles = [row["SMILES"] for row in selected]
    if any(not value or Chem.MolFromSmiles(value) is None for value in smiles):
        raise ValueError("Selected controls must contain RDKit-valid SMILES")

    model = ADMETModel(models_dir=args.models, include_physchem=False, drugbank_path=None, num_workers=0)
    model.device = "cpu"
    ensemble_indexes = [i for i, tasks in enumerate(model.task_lists) if set(TARGETS).issubset(tasks)]
    if len(ensemble_indexes) != 1:
        raise RuntimeError("Expected one regression ensemble containing the five audited tasks")
    index = ensemble_indexes[0]
    tasks = model.task_lists[index]
    members = model.model_lists[index]
    if len(members) != 5:
        raise RuntimeError("Historical audit expects five regression checkpoints")
    model.task_lists, model.model_lists = [tasks], [members]
    traces = []
    hooks = []
    for member in members:
        transform = member.predictor.output_transform
        trace = {"raw": [], "restored": [], "mean": transform.mean.detach().cpu().numpy(),
                 "scale": transform.scale.detach().cpu().numpy()}
        traces.append(trace)
        def record_raw(module, inputs, output, trace=trace):
            trace["raw"].append(output.detach().cpu().numpy())
        def record_restored(module, inputs, output, trace=trace):
            trace["restored"].append(output.detach().cpu().numpy())
        hooks.extend([member.predictor.ffn.register_forward_hook(record_raw),
                      transform.register_forward_hook(record_restored)])
    try:
        prediction = model.predict(smiles)
    finally:
        for hook in hooks:
            hook.remove()
    if list(prediction.index) != smiles:
        raise RuntimeError("Prediction rows differ from selected controls")
    restored_members = []
    checks = []
    for member_number, trace in enumerate(traces):
        raw = np.concatenate(trace["raw"], axis=0)
        restored = np.concatenate(trace["restored"], axis=0)
        expected = raw * trace["scale"] + trace["mean"]
        restored_members.append(restored)
        checks.append({
            "member": member_number, "maximum_absolute_inverse_error": float(np.max(np.abs(expected - restored))),
            "inverse_matches": bool(np.allclose(expected, restored, atol=args.atol, rtol=args.rtol)),
            "target_observations": {target: {
                "mean": float(trace["mean"].ravel()[tasks.index(target)]),
                "scale": float(trace["scale"].ravel()[tasks.index(target)]),
                "raw": raw[:, tasks.index(target)].tolist(),
                "restored": restored[:, tasks.index(target)].tolist(),
            } for target in TARGETS},
        })
    reconstructed = np.mean(np.stack(restored_members), axis=0)
    observations = []
    for i, row in enumerate(selected):
        values = {}
        for target in TARGETS:
            value = float(prediction.iloc[i][target])
            original = row.get("ADMET_" + target)
            try:
                historical = float(original)
                matches = bool(np.isclose(value, historical, atol=args.atol, rtol=args.rtol))
            except (TypeError, ValueError):
                matches = None
            values[target] = {"historical_raw": original, "recomputed_cpu": value,
                              "reconstructed_ensemble": float(reconstructed[i, tasks.index(target)]),
                              "historical_matches": matches}
        observations.append({"source_record": args.rows[i], "endpoints": values})
    report = {
        "device": "cpu", "python": platform.python_version(), "platform": platform.platform(),
        "torch": torch.__version__, "chemprop": chemprop.__version__, "rdkit": rdBase.rdkitVersion,
        "admet_ai": getattr(admet_ai, "__version__", "unknown"), "repository": str(args.repo.resolve()),
        "admet_model_source_hash": sha256(args.repo / "admet_ai/admet_model.py"),
        "input_sha256": sha256(args.csv), "checkpoint_hashes": {str(p): sha256(p) for p in sorted(args.models.rglob("*.pt"))},
        "atol": args.atol, "rtol": args.rtol, "tasks": tasks, "inverse_checks": checks,
        "ensemble_matches": bool(np.allclose(prediction[tasks].to_numpy(), reconstructed, atol=args.atol, rtol=args.rtol)),
        "observations": observations,
    }
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
