"""Versioned definitions of the prediction stream."""
import json
from importlib.resources import files
from pathlib import Path

from jsonschema import Draft202012Validator

from .common import fingerprint


def resource(name):
    return json.loads(files("admet_interpreter").joinpath("resources", name).read_text(encoding="utf-8"))


def validate_schema(name, instance):
    Draft202012Validator(resource(name)).validate(instance)


def load_catalog(path: Path | None = None):
    data = json.loads(path.read_text(encoding="utf-8")) if path else resource("endpoints.json")
    validate_schema("catalog.schema.json", data)
    ids = [item["id"] for item in data["endpoints"]]
    if len(ids) != 52 or len(set(ids)) != 52:
        raise ValueError("Expected 52 unique endpoint IDs")
    for item in data["endpoints"]:
        bounds = item["physical_bounds"]
        if bounds["minimum"] is not None and bounds["maximum"] is not None and bounds["minimum"] > bounds["maximum"]:
            raise ValueError(f"Reversed physical bounds: {item['id']}")
        observed = item["training_observed_range"]
        if observed and observed[0] > observed[1]:
            raise ValueError(f"Reversed observed range: {item['id']}")
    return data, fingerprint(data)
