"""Empirical reference distributions with explicit inclusion policy."""
from bisect import bisect_left, bisect_right
from pathlib import Path

from .common import digest, read_csv
from .ingestion import resolve_columns
from .quality import assess_endpoint


def rank_percentile(sorted_values, value):
    n = len(sorted_values)
    if n == 0:
        return None
    left = bisect_left(sorted_values, value)
    right = bisect_right(sorted_values, value)
    return 100 * (left + right + int(right > left)) / (2 * n)


class Reference:
    def __init__(self, specification, endpoints):
        path = Path(specification["csv"])
        source_hash = digest(path)
        columns, rows = read_csv(path)
        if digest(path) != source_hash:
            raise ValueError(f"Reference changed during reading: {path}")
        filters = specification.get("filters", {})
        if set(filters) - set(columns):
            raise ValueError(f"Unknown reference filter columns: {set(filters) - set(columns)}")
        selected = [
            row for row in rows
            if all(set(row[key].split(";")) & set(values) for key, values in filters.items())
        ]
        if not selected:
            raise ValueError(f"Empty reference cohort: {specification['id']}")
        mapping = resolve_columns(columns, endpoints, specification.get("column_map"))
        self.id = specification["id"]
        self.distributions = {}
        stats = {}
        for endpoint in endpoints:
            key = endpoint["id"]
            items = [assess_endpoint(row, endpoint, mapping[key]) for row in selected]
            values = [
                item["value"] for item in items
                if item["value"] is not None and item["unit_status"] != "declared_mismatch"
                and (not specification["exclude_invalid"] or item["status"] == "valid")
            ]
            self.distributions[key] = sorted(values)
            stats[key] = {"n": len(values), "invalid_or_missing": sum(item["status"] != "valid" for item in items),
                          "minimum": min(values) if values else None, "maximum": max(values) if values else None}
        self.provenance = {
            "id": self.id, "path": str(path), "sha256": source_hash,
            "filters": filters, "exclude_invalid": specification["exclude_invalid"],
            "population_size": len(rows), "selected_size": len(selected),
            "method": "scipy_rank", "endpoints": stats,
        }

    def apply(self, assessment):
        values = self.distributions[assessment["endpoint_id"]]
        value = assessment["value"]
        percentile = rank_percentile(values, value) if assessment["status"] == "valid" else None
        assessment["alternative_percentiles"][self.id] = {
            "value": percentile, "reference_n": len(values),
            "status": "available" if percentile is not None else "unavailable",
        }
        if percentile is not None and (value < values[0] or value > values[-1]):
            assessment["flags"].append(f"outside_reference_range:{self.id}")
