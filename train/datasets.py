from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from posttrain import TrainingBundle

from .formatters import format_dpo_record, format_grpo_record, format_sft_record


def load_bundle(bundle_path: str | Path) -> TrainingBundle:
    payload = json.loads(Path(bundle_path).read_text(encoding="utf-8"))
    return TrainingBundle.model_validate(payload)


def get_sft_audit_item_records(bundle: TrainingBundle) -> List[Dict]:
    return [format_sft_record(record) for record in bundle.task_datasets["sft_audit_item"]]


def get_dpo_audit_item_records(bundle: TrainingBundle) -> List[Dict]:
    return [format_dpo_record(record) for record in bundle.task_datasets["dpo_audit_item"]]


def get_grpo_audit_item_records(bundle: TrainingBundle) -> List[Dict]:
    return [format_grpo_record(record) for record in bundle.task_datasets["grpo_audit_item"]]


def summarize_bundle(bundle: TrainingBundle) -> Dict[str, int]:
    return {name: len(records) for name, records in bundle.task_datasets.items()}
