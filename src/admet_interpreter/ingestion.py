"""Resolve a flexible CSV contract without silently choosing ambiguous data."""
from .common import read_csv

SMILES_ALIASES = ("SMILES", "smiles", "Canonical_SMILES")
PERCENTILE_SUFFIX = "_drugbank_approved_percentile"


def smiles_column(columns, requested=None):
    if requested is not None:
        if requested not in columns:
            raise ValueError(f"Missing specified SMILES column: {requested}")
        return requested
    found = [name for name in SMILES_ALIASES if name in columns]
    if len(found) != 1:
        raise ValueError("Specify smiles_column when no unique conventional SMILES header exists")
    return found[0]


def resolve_columns(columns, endpoints, overrides=None):
    overrides = overrides or {}
    ids = {item["id"] for item in endpoints}
    if set(overrides) - ids:
        raise ValueError(f"Unknown endpoint overrides: {sorted(set(overrides) - ids)}")
    mapping = {}
    selected = {}
    for endpoint in endpoints:
        key = endpoint["id"]
        override = overrides.get(key, {})
        pair = {}
        for role, suffix in (("value", ""), ("percentile", PERCENTILE_SUFFIX)):
            if role in override:
                column = override[role]
                if column is not None and column not in columns:
                    raise ValueError(f"Missing mapped column: {column}")
            else:
                matches = []
                for column_name in columns:
                    candidate = column_name
                    while candidate.startswith("ADMET_"):
                        candidate = candidate.removeprefix("ADMET_")
                    if candidate == key + suffix:
                        matches.append(column_name)
                if role == "percentile" and not matches:
                    matches = [column_name for column_name in columns
                               if column_name.removeprefix("ADMET_").startswith(key + "_drugbank_approved_")
                               and column_name.endswith("_percentile")]
                if len(matches) > 1:
                    raise ValueError(f"Ambiguous {role} columns for {key}: {matches}; use column_map")
                column = matches[0] if matches else None
            if column is not None:
                if column in selected:
                    raise ValueError(f"Column reused: {column} ({selected[column]}, {key}/{role})")
                selected[column] = f"{key}/{role}"
            pair[role] = column
        pair["declared_units"] = override.get("units")
        mapping[key] = pair
    return mapping


def load_candidates(path, endpoints, config):
    columns, rows = read_csv(path)
    structure = smiles_column(columns, config.get("smiles_column"))
    identity = config.get("id_column")
    if identity is not None and identity not in columns:
        raise ValueError(f"Missing ID column: {identity}")
    if identity is None:
        identity = next((name for name in ("molecule_id", "ID") if name in columns), None)
    mapping = resolve_columns(columns, endpoints, config.get("column_map"))
    if any(structure in (pair["value"], pair["percentile"]) or (identity is not None and identity in (pair["value"], pair["percentile"])) for pair in mapping.values()):
        raise ValueError("SMILES or ID column selected as an endpoint")
    return columns, rows, structure, identity, mapping
