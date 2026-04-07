from __future__ import annotations

import argparse
from pathlib import Path
import sys

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from posttrain import build_synthetic_bundle, write_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a synthetic multi-project bundle for text post-training smoke tests.")
    parser.add_argument("--output-dir", default="outputs/synthetic_bundle", help="Directory used to store bundle.json and JSONL files.")
    parser.add_argument("--num-projects", type=int, default=64, help="Number of synthetic projects to generate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed used for synthetic project generation.")
    args = parser.parse_args()

    bundle = build_synthetic_bundle(num_projects=args.num_projects, seed=args.seed)
    write_bundle(bundle, Path(args.output_dir))
    print(f"Synthetic bundle exported to {args.output_dir}")


if __name__ == "__main__":
    main()
