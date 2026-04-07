from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
import sys

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from train.datasets import get_sft_audit_item_records, load_bundle, summarize_bundle
from train.runtime import (
    add_common_training_args,
    build_config_from_args,
    build_sft_args,
    build_trainer_processing_kwargs,
    load_model_for_training,
    load_tokenizer,
    prepare_tracking_env,
    resolve_model_name_or_path,
)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run SFT on audit item generation data.")
    parser.add_argument("--bundle", required=True, help="Path to bundle.json")
    parser.add_argument("--output-dir", default="outputs/sft_audit_item", help="Model output directory")
    parser.add_argument("--dry-run", action="store_true", help="Validate config and dataset without importing training libraries")
    add_common_training_args(parser)
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    config = build_config_from_args(args, output_dir=args.output_dir)
    model_name_or_path = resolve_model_name_or_path(args, config)
    bundle = load_bundle(args.bundle)
    records = get_sft_audit_item_records(bundle)

    if args.dry_run:
        print(
            json.dumps(
                {
                    "stage": "SFT",
                    "model_name_or_path": model_name_or_path,
                    "config": config.to_dict(),
                    "dataset_size": len(records),
                    "bundle": summarize_bundle(bundle),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    try:
        from datasets import Dataset
        from trl import SFTTrainer
    except ImportError as exc:
        raise SystemExit(f"SFT training dependencies are missing: {exc}") from exc

    train_dataset = Dataset.from_list(records)
    prepare_tracking_env(config)
    tokenizer = load_tokenizer(model_name_or_path, fallback_model=config.base_model)
    model, peft_config = load_model_for_training(model_name_or_path, config)
    training_args = build_sft_args(config)

    trainer_kwargs = {
        "model": model,
        "train_dataset": train_dataset,
        "args": training_args,
        "peft_config": peft_config,
    }
    trainer_kwargs.update(build_trainer_processing_kwargs(SFTTrainer, tokenizer))
    trainer_params = inspect.signature(SFTTrainer.__init__).parameters
    if "dataset_text_field" in trainer_params:
        trainer_kwargs["dataset_text_field"] = "text"
    if "max_seq_length" in trainer_params:
        trainer_kwargs["max_seq_length"] = config.max_seq_len

    trainer = SFTTrainer(**trainer_kwargs)
    trainer.train()
    Path(config.output_dir).mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(config.output_dir)
    tokenizer.save_pretrained(config.output_dir)


if __name__ == "__main__":
    main()
