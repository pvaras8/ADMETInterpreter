"""Read validated YAML and resolve paths relative to their declaring file."""
from pathlib import Path
import copy
import yaml

from .catalog import validate_schema


class UniqueLoader(yaml.SafeLoader):
    pass


def _unique_mapping(loader, node):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node)
        if key in result:
            raise ValueError(f"Duplicate YAML key: {key}")
        result[key] = loader.construct_object(value_node)
    return result


UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping)


def load_yaml(path):
    with Path(path).open(encoding="utf-8") as handle:
        data = yaml.load(handle, Loader=UniqueLoader)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping: {path}")
    return data


def load_config(path):
    path = Path(path).resolve()
    data = load_yaml(path)
    validate_schema("config.schema.json", data)
    cfg = copy.deepcopy(data)
    for section, key in (("input", "csv"), ("output", "root"), ("input", "provenance_file")):
        if cfg.get(section, {}).get(key):
            cfg[section][key] = str((path.parent / cfg[section][key]).resolve())
    if cfg.get("catalog"):
        cfg["catalog"] = str((path.parent / cfg["catalog"]).resolve())
    if isinstance(cfg.get("profile"), str):
        cfg["profile"] = load_yaml(path.parent / cfg["profile"])
    if cfg.get("profile") is not None:
        validate_schema("profile.schema.json", cfg["profile"])
    for reference in cfg.get("references", []):
        reference["csv"] = str((path.parent / reference["csv"]).resolve())
    for population in cfg.get("populations", []):
        population["csv"] = str((path.parent / population["csv"]).resolve())
    llm = cfg.get("llm", {})
    if llm.get("enabled"):
        if not cfg.get("profile"):
            raise ValueError("LLM interpretation requires a profile")
        if not cfg["profile"]["target"].get("name"):
            raise ValueError("LLM interpretation requires an explicitly named molecular target")
        if not all(cfg["profile"].get(key) for key in ("id", "indication", "site_of_action", "route", "regimen", "bbb_requirement", "compartment")):
            raise ValueError("LLM interpretation requires explicit therapeutic context")
        if cfg["profile"]["bbb_requirement"] == "unknown" or cfg["profile"]["compartment"] == "unknown":
            raise ValueError("LLM interpretation requires resolved BBB requirement and compartment")
        if not llm.get("max_molecules"):
            raise ValueError("Explicit positive max_molecules required for an LLM pilot")
    return cfg
