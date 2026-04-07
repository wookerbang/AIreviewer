from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from posttrain import build_benchmark_table

from train.datasets import load_bundle, summarize_bundle


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate audit item generation bundle.")
    parser.add_argument("--bundle", required=True, help="Path to bundle.json")
    parser.add_argument("--dry-run", action="store_true", help="Print bundle summary only")
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    bundle = load_bundle(args.bundle)
    if args.dry_run:
        print(json.dumps({"stage": "EVAL", "bundle": summarize_bundle(bundle)}, ensure_ascii=False, indent=2))
        return
    rows = build_benchmark_table(bundle.model_dump())
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
