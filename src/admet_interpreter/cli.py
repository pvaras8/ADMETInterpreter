"""Command line interface for preflight and quality runs."""
import argparse
import json
import sys

from .pipeline import run


def main():
    parser = argparse.ArgumentParser(description="ADMETInterpreter quality-control infrastructure")
    parser.add_argument("--config", required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--preflight", action="store_true")
    modes.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        result = run(args.config, resume=args.resume, preflight=args.preflight)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, ensure_ascii=False) if isinstance(result, dict) else result)
    if not isinstance(result, dict):
        summary = json.loads((result / "summary.json").read_text())
        if summary["llm_statuses"].get("failed"):
            return 2
    return 0
