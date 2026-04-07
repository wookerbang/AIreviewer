import argparse
from pathlib import Path
import sys

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from posttrain import build_demo_bundle, write_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the built-in demo bundle for the unified audit-item workbench.")
    parser.add_argument("--output-dir", default="outputs/demo_bundle", help="Directory used to store bundle.json and JSONL files.")
    args = parser.parse_args()

    bundle = build_demo_bundle()
    write_bundle(bundle, Path(args.output_dir))
    print(f"Bundle exported to {args.output_dir}")


if __name__ == "__main__":
    main()
