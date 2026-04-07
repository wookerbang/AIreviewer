from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence
import sys

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from posttrain import score_audit_item_prediction

from train.datasets import get_grpo_audit_item_records, load_bundle, summarize_bundle
from train.logging_utils import RewardLogger
from train.runtime import (
    add_common_training_args,
    build_config_from_args,
    build_grpo_args,
    build_trainer_processing_kwargs,
    load_model_for_training,
    load_tokenizer,
    prepare_tracking_env,
    resolve_model_name_or_path,
)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run GRPO on audit item generation reward data.")
    parser.add_argument("--bundle", required=True, help="Path to bundle.json")
    parser.add_argument("--output-dir", default="outputs/grpo_audit_item", help="Model output directory")
    parser.add_argument("--dry-run", action="store_true", help="Validate config and dataset without importing training libraries")
    add_common_training_args(parser, include_generation_args=True)
    return parser


def _extract_completion_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, Sequence) and completion:
        first = completion[0]
        if isinstance(first, str):
            return first
        if isinstance(first, dict):
            return str(first.get("content", ""))
    if isinstance(completion, dict):
        return str(completion.get("content", ""))
    return ""


def main() -> None:
    args = _build_arg_parser().parse_args()
    config = build_config_from_args(args, output_dir=args.output_dir)
    model_name_or_path = resolve_model_name_or_path(args, config)
    bundle = load_bundle(args.bundle)
    records = get_grpo_audit_item_records(bundle)

    if args.dry_run:
        print(
            json.dumps(
                {
                    "stage": "GRPO",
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
        from trl import GRPOTrainer
    except ImportError as exc:
        raise SystemExit(f"GRPO training dependencies are missing: {exc}") from exc

    dataset = Dataset.from_list(records)
    prepare_tracking_env(config)
    tokenizer = load_tokenizer(model_name_or_path, fallback_model=config.base_model)
    model, peft_config = load_model_for_training(model_name_or_path, config)
    training_args = build_grpo_args(config)
    reward_logger = RewardLogger(config)

    def reward_fn(completions, gold_output, project_context, rag_output, downstream_hits, sample_id=None, **_kwargs):
        rewards = []
        results = []
        completion_texts = []
        sample_ids = list(sample_id) if sample_id is not None else []
        for completion, gold_text, context_text, rag_text, downstream_text in zip(
            completions, gold_output, project_context, rag_output, downstream_hits
        ):
            completion_text = _extract_completion_text(completion)
            completion_texts.append(completion_text)
            try:
                prediction = json.loads(completion_text)
            except Exception:
                prediction = {"audit_items": []}
            result = score_audit_item_prediction(
                sample_id="grpo-sample",
                prediction=prediction,
                gold_output=json.loads(gold_text),
                project_context=json.loads(context_text),
                rag_output=json.loads(rag_text),
                downstream_hits=json.loads(downstream_text),
            )
            rewards.append(result.breakdown.total_reward)
            results.append(result)
        reward_logger.log_batch(results, completions=completion_texts, sample_ids=sample_ids)
        return rewards

    trainer_kwargs = {
        "model": model,
        "reward_funcs": [reward_fn],
        "train_dataset": dataset,
        "args": training_args,
    }
    if peft_config is not None:
        trainer_kwargs["peft_config"] = peft_config
    trainer_kwargs.update(build_trainer_processing_kwargs(GRPOTrainer, tokenizer))

    trainer = GRPOTrainer(**trainer_kwargs)
    try:
        trainer.train()
        Path(config.output_dir).mkdir(parents=True, exist_ok=True)
        trainer.model.save_pretrained(config.output_dir)
        tokenizer.save_pretrained(config.output_dir)
    finally:
        reward_logger.close()


if __name__ == "__main__":
    main()
