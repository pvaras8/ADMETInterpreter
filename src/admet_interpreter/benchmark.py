"""Experimental-arm registry and population identity checks; no ranking."""
from itertools import combinations
from pathlib import Path

from .common import digest, fingerprint, read_csv
from .ingestion import smiles_column

ARMS = {
    "A": {"rules": True, "models": [], "consensus": False},
    "B": {"rules": False, "models": ["deepseek"], "consensus": False},
    "C": {"rules": False, "models": ["qwen3"], "consensus": False},
    "D": {"rules": True, "models": ["deepseek"], "consensus": False},
    "E": {"rules": True, "models": ["qwen3"], "consensus": False},
    "F": {"rules": True, "models": ["deepseek", "qwen3"], "consensus": True},
}


def identity_key(smiles, mode):
    if mode not in ("exact", "canonical", "parent", "scaffold"):
        raise ValueError(f"Unknown identity method: {mode}")
    if not smiles.strip():
        return None
    if mode == "exact":
        return smiles.strip()
    from rdkit import Chem, rdBase
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.Scaffolds import MurckoScaffold
    with rdBase.BlockLogs():
        try:
            molecule = Chem.MolFromSmiles(smiles)
            if molecule is None:
                return None
            if mode in ("parent", "scaffold"):
                molecule = rdMolStandardize.FragmentParent(molecule)
            if mode == "scaffold":
                molecule = MurckoScaffold.GetScaffoldForMol(molecule)
            if not molecule.GetNumAtoms():
                return None
            return Chem.MolToSmiles(molecule, isomericSmiles=True)
        except Exception:
            return None


def overlap_report(populations, mode="exact"):
    ids = [population["id"] for population in populations]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate population IDs")
    population_keys = {}
    metadata = {}
    for population in populations:
        path = Path(population["csv"])
        source_hash = digest(path)
        columns, rows = read_csv(path)
        if digest(path) != source_hash:
            raise ValueError(f"Population changed during reading: {path}")
        column = smiles_column(columns, population.get("smiles_column"))
        keys = [identity_key(row[column], mode) for row in rows]
        unique = {key for key in keys if key is not None}
        population_keys[population["id"]] = unique
        metadata[population["id"]] = {"path": str(path), "sha256": source_hash, "n_rows": len(rows),
                                     "unique_keys": len(unique), "unresolved": keys.count(None)}
    pairs = []
    for first, second in combinations(population_keys, 2):
        one, two = population_keys[first], population_keys[second]
        shared = one & two
        pairs.append({"first": first, "second": second, "shared_keys": len(shared),
                      "shared_key_hashes": sorted(fingerprint(key) for key in shared),
                      "first_fraction": len(one & two) / len(one) if one else None,
                      "second_fraction": len(one & two) / len(two) if two else None})
    return {"identity_method": mode, "populations": metadata, "comparisons": pairs,
            "independence": "not_established", "arms": ARMS}


def benchmark_plan(manifest):
    """Describe common inputs and required method artifacts for future ablations."""
    common = {
        "input_sha256": manifest["provenance"]["input_sha256"],
        "catalog_hash": manifest["provenance"]["catalog_hash"],
        "profile": manifest["config"].get("profile"),
        "reference_hashes": {item["id"]: item["sha256"] for item in manifest["references"]},
        "column_mapping": manifest["column_mapping"],
        "expected_endpoints": manifest["expected_endpoints"],
        "row_count": manifest["rows"],
    }
    common_hash = fingerprint(common)
    arms = []
    for arm_id, settings in ARMS.items():
        required = ["common_case_packet"]
        if settings["rules"]:
            required.append("versioned_rules_and_baseline")
        if settings["consensus"]:
            required.extend(["independent_D_output", "independent_E_output"])
        for model in settings["models"]:
            required.append(f"{model}_model_revision_and_prompt")
        arms.append({"id": arm_id, **settings, "common_input_hash": common_hash,
                     "required_artifacts": required, "status": "not_executed"})
    return {"schema_version": 1, "common_inputs": common, "common_input_hash": common_hash,
            "arms": arms, "independence": manifest["population_overlap"]["independence"],
            "case_selection": "pending", "reference_labels": "pending", "ranking": "pending"}
