import argparse
import json
from pathlib import Path
import sys

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from posttrain import build_training_bundle, load_demo_artifacts, write_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an audit-item-centered training bundle.")
    parser.add_argument("--output-dir", default="outputs/project_bundle", help="Directory used to store bundle.json and JSONL files.")
    parser.add_argument("--project-context", help="Optional JSON file containing project_context.")
    parser.add_argument("--standards-file", help="Optional text/markdown file containing standards clauses.")
    args = parser.parse_args()

    if args.project_context:
        project_context = json.loads(Path(args.project_context).read_text(encoding="utf-8"))
        standards = Path(args.standards_file).read_text(encoding="utf-8") if args.standards_file else ""
        bundle = build_training_bundle(
            project_title="自定义审查项训练包",
            project_context=project_context,
            standards=standards,
            checklist=[],
            verified_evidence_list=[],
            final_results=[],
            pid_page_id=1,
        )
    else:
        demo = load_demo_artifacts()
        bundle = build_training_bundle(
            project_title=demo["project_title"],
            project_context=demo["project_context"],
            standards=demo["standards"],
            checklist=demo["checklist"],
            verified_evidence_list=demo["verified_evidence"],
            final_results=demo["final_results"],
            pid_page_id=demo["pid_page_id"],
        )
    write_bundle(bundle, Path(args.output_dir))
    print(f"Audit item bundle exported to {args.output_dir}")


if __name__ == "__main__":
    main()
