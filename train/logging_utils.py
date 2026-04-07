from __future__ import annotations

import json
import os
import time
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Sequence

from posttrain import AuditItemVerificationResult

from .config import TrainingConfig
from .runtime import normalize_report_to, resolve_logging_dir, resolve_run_name


def _world_rank() -> int:
    for name in ("RANK", "LOCAL_RANK"):
        value = os.environ.get(name)
        if value is not None:
            try:
                return int(value)
            except ValueError:
                continue
    return 0


class RewardLogger:
    def __init__(self, config: TrainingConfig) -> None:
        self.config = config
        self.rank = _world_rank()
        self.is_main_process = self.rank in (-1, 0)
        self.report_to = set(normalize_report_to(config.report_to))
        self.logging_dir = Path(resolve_logging_dir(config))
        self.logging_dir.mkdir(parents=True, exist_ok=True)
        default_path = Path(config.output_dir) / f"reward_metrics.rank{max(self.rank, 0)}.jsonl"
        self.log_path = Path(config.reward_log_path) if config.reward_log_path else default_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = self.log_path.open("a", encoding="utf-8")
        self._step = 0
        self._tb_writer = None
        self._wandb = None

        if self.is_main_process and "tensorboard" in self.report_to:
            try:
                from torch.utils.tensorboard import SummaryWriter
            except ImportError as exc:  # pragma: no cover - depends on optional install
                raise RuntimeError("TensorBoard logging requested but tensorboard is not installed.") from exc
            self._tb_writer = SummaryWriter(log_dir=str(self.logging_dir))

        if self.is_main_process and "wandb" in self.report_to:
            try:
                import wandb
            except ImportError as exc:  # pragma: no cover - depends on optional install
                raise RuntimeError("W&B logging requested but wandb is not installed.") from exc
            if wandb.run is None:
                wandb.init(
                    project=config.wandb_project or "ai-reviewer-posttrain",
                    entity=config.wandb_entity,
                    name=resolve_run_name(config),
                    dir=config.output_dir,
                    config=config.to_dict(),
                    reinit=False,
                )
            self._wandb = wandb

    def _write_jsonl(self, payload: dict[str, Any]) -> None:
        self._stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._stream.flush()

    @staticmethod
    def _mean(values: Iterable[float]) -> float:
        values = list(values)
        return round(mean(values), 6) if values else 0.0

    def _build_aggregate_metrics(self, results: Sequence[AuditItemVerificationResult]) -> dict[str, float]:
        metrics: dict[str, float] = {
            "reward/total_mean": self._mean(result.breakdown.total_reward for result in results),
            "reward/total_min": round(min(result.breakdown.total_reward for result in results), 6),
            "reward/total_max": round(max(result.breakdown.total_reward for result in results), 6),
            "reward/format_validity_mean": self._mean(result.breakdown.format_validity for result in results),
            "reward/clause_grounding_mean": self._mean(result.breakdown.clause_grounding for result in results),
            "reward/object_grounding_mean": self._mean(result.breakdown.object_grounding for result in results),
            "reward/evidence_actionability_mean": self._mean(result.breakdown.evidence_actionability for result in results),
            "reward/coverage_gain_mean": self._mean(result.breakdown.coverage_gain for result in results),
            "reward/risk_priority_mean": self._mean(result.breakdown.risk_priority for result in results),
            "reward/downstream_evidence_hit_mean": self._mean(result.breakdown.downstream_evidence_hit for result in results),
            "reward/predicted_item_count_mean": self._mean(len(result.prediction.audit_items) for result in results),
        }

        violations = [
            "schema_invalid",
            "empty_output",
            "hallucinated_clause",
            "nonexistent_object",
            "duplicate_item",
            "non_actionable_question",
            "unsupported_priority",
            "downstream_no_evidence",
        ]
        total = max(1, len(results))
        for violation in violations:
            metrics[f"violations/{violation}_rate"] = round(
                sum(1 for result in results if violation in result.violations) / total,
                6,
            )
        return metrics

    def log_batch(
        self,
        results: Sequence[AuditItemVerificationResult],
        *,
        completions: Sequence[str] | None = None,
        sample_ids: Sequence[str] | None = None,
    ) -> None:
        if not results:
            return

        now = time.time()
        for index, result in enumerate(results):
            completion_text = ""
            if completions and index < len(completions):
                completion_text = completions[index]
            explicit_sample_id = ""
            if sample_ids and index < len(sample_ids):
                explicit_sample_id = sample_ids[index]
            self._write_jsonl(
                {
                    "event": "reward_sample",
                    "timestamp": now,
                    "step": self._step,
                    "rank": self.rank,
                    "sample_id": explicit_sample_id or result.sample_id,
                    "reward": result.breakdown.model_dump(),
                    "violations": result.violations,
                    "predicted_item_count": len(result.prediction.audit_items),
                    "completion_chars": len(completion_text),
                    "completion_preview": completion_text[:240],
                }
            )

        aggregate = self._build_aggregate_metrics(results)
        self._write_jsonl(
            {
                "event": "reward_batch",
                "timestamp": now,
                "step": self._step,
                "rank": self.rank,
                "metrics": aggregate,
                "sample_count": len(results),
            }
        )

        if self.is_main_process and self._tb_writer is not None:
            for key, value in aggregate.items():
                self._tb_writer.add_scalar(key, value, self._step)
            self._tb_writer.flush()

        if self.is_main_process and self._wandb is not None:
            self._wandb.log(dict(aggregate), step=self._step)

        self._step += 1

    def close(self) -> None:
        if self._tb_writer is not None:
            self._tb_writer.close()
        if self._stream and not self._stream.closed:
            self._stream.close()

