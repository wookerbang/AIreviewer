import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from posttrain.examples import build_benchmark_table, build_demo_bundle
from posttrain.synthetic import build_synthetic_bundle
from posttrain.verifier import score_audit_item_prediction
from train.config import TrainingConfig
from train.formatters import format_dpo_record
from train.logging_utils import RewardLogger
from train.runtime import normalize_report_to


class PosttrainTestCase(unittest.TestCase):
    def setUp(self):
        self.bundle = build_demo_bundle()
        self.bundle_dict = self.bundle.model_dump()
        self.project_context = self.bundle.source_artifacts["project_context"]
        self.rag_output = self.bundle.source_artifacts["rag_artifacts"]

    def test_demo_bundle_contains_expected_datasets(self):
        self.assertEqual(len(self.bundle.task_datasets["sft_parse"]), 3)
        self.assertEqual(len(self.bundle.task_datasets["sft_ground"]), 3)
        self.assertEqual(len(self.bundle.task_datasets["sft_decision"]), 3)
        self.assertEqual(len(self.bundle.task_datasets["sft_audit_item"]), 1)
        self.assertEqual(len(self.bundle.task_datasets["dpo_audit_item"]), 1)
        self.assertEqual(len(self.bundle.task_datasets["grpo_audit_item"]), 1)
        self.assertIn("rag_artifacts", self.bundle.source_artifacts)
        self.assertIn("audit_items", self.bundle.source_artifacts)

    def test_rag_output_has_queries_and_traces(self):
        self.assertGreater(len(self.rag_output["queries"]), 0)
        self.assertGreater(len(self.rag_output["retrieval_traces"]), 0)
        self.assertGreater(len(self.rag_output["grouped_clauses"]), 0)

    def test_rejected_audit_item_reward_is_lower(self):
        record = self.bundle.task_datasets["dpo_audit_item"][0]
        self.assertGreater(record["chosen"]["reward"]["total_reward"], record["rejected"]["reward"]["total_reward"])

    def test_dpo_prompt_contains_full_context(self):
        record = self.bundle.task_datasets["dpo_audit_item"][0]
        self.assertIn("inputs", record)
        formatted = format_dpo_record(record)
        self.assertIn("<project_context>", formatted["prompt"])
        self.assertIn("<topology_summary>", formatted["prompt"])
        self.assertIn("<retrieved_clauses>", formatted["prompt"])

    def test_invalid_audit_item_is_penalized(self):
        sample = self.bundle.task_datasets["sft_audit_item"][0]
        invalid_prediction = {
            "audit_items": [
                {
                    "item_id": "AI-X01",
                    "audit_object": "FAKE-OBJECT-001",
                    "clause_id": "GB99999-2099 9.9.9",
                    "audit_question": "请综合判断是否合理。",
                    "required_evidence": "parameter_label",
                    "priority": 5,
                    "risk_level": "critical",
                    "retrieval_trace": [],
                    "topology_targets": ["FAKE-OBJECT-001"],
                    "rationale_short": "bad sample",
                },
                {
                    "item_id": "AI-X02",
                    "audit_object": "FAKE-OBJECT-001",
                    "clause_id": "GB99999-2099 9.9.9",
                    "audit_question": "请综合判断是否合理。",
                    "required_evidence": "parameter_label",
                    "priority": 5,
                    "risk_level": "critical",
                    "retrieval_trace": [],
                    "topology_targets": ["FAKE-OBJECT-001"],
                    "rationale_short": "bad sample",
                },
            ]
        }
        result = score_audit_item_prediction(
            sample_id=sample["sample_id"],
            prediction=invalid_prediction,
            gold_output=sample["gold_output"],
            project_context=self.project_context,
            rag_output=self.rag_output,
            downstream_hits=self.bundle.source_artifacts["verified_evidence"],
        )
        self.assertIn("hallucinated_clause", result.violations)
        self.assertIn("nonexistent_object", result.violations)
        self.assertIn("duplicate_item", result.violations)
        self.assertLess(result.breakdown.total_reward, 0.5)

    def test_empty_audit_item_output_gets_no_positive_reward(self):
        sample = self.bundle.task_datasets["sft_audit_item"][0]
        result = score_audit_item_prediction(
            sample_id=sample["sample_id"],
            prediction={"audit_items": []},
            gold_output=sample["gold_output"],
            project_context=self.project_context,
            rag_output=self.rag_output,
            downstream_hits=self.bundle.source_artifacts["verified_evidence"],
        )
        self.assertIn("empty_output", result.violations)
        self.assertEqual(result.breakdown.total_reward, 0.0)

    def test_benchmark_improves_against_baseline(self):
        rows = build_benchmark_table(self.bundle_dict)
        by_name = {row["baseline"]: row for row in rows}
        self.assertGreaterEqual(
            by_name["SFT + DPO + GRPO"]["audit_item_clause_accuracy"],
            by_name["base LLM"]["audit_item_clause_accuracy"],
        )
        self.assertGreaterEqual(
            by_name["SFT + DPO + GRPO"]["coverage_rate"],
            by_name["base LLM"]["coverage_rate"],
        )
        self.assertLessEqual(
            by_name["SFT + DPO + GRPO"]["unsupported_claim_rate"],
            by_name["base LLM"]["unsupported_claim_rate"],
        )

    def test_report_to_normalization(self):
        self.assertEqual(normalize_report_to("none"), [])
        self.assertEqual(normalize_report_to("tensorboard"), ["tensorboard"])
        self.assertEqual(normalize_report_to("tensorboard,wandb"), ["tensorboard", "wandb"])
        self.assertEqual(normalize_report_to("all"), ["tensorboard", "wandb"])

    def test_reward_logger_writes_detailed_jsonl(self):
        sample = self.bundle.task_datasets["sft_audit_item"][0]
        result = score_audit_item_prediction(
            sample_id=sample["sample_id"],
            prediction=sample["gold_output"],
            gold_output=sample["gold_output"],
            project_context=self.project_context,
            rag_output=self.rag_output,
            downstream_hits=self.bundle.source_artifacts["verified_evidence"],
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "reward_metrics.jsonl"
            logger = RewardLogger(
                TrainingConfig(
                    output_dir=tmpdir,
                    report_to="none",
                    reward_log_path=str(log_path),
                )
            )
            logger.log_batch([result], completions=[json.dumps(sample["gold_output"], ensure_ascii=False)], sample_ids=[sample["sample_id"]])
            logger.close()
            lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(lines), 2)
            self.assertEqual(lines[0]["event"], "reward_sample")
            self.assertEqual(lines[1]["event"], "reward_batch")
            self.assertIn("reward", lines[0])
            self.assertIn("metrics", lines[1])
            self.assertEqual(lines[0]["sample_id"], sample["sample_id"])

    def test_training_scripts_support_dry_run(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bundle_path = Path(tmpdir) / "bundle.json"
            bundle_path.write_text(self.bundle.model_dump_json(indent=2), encoding="utf-8")
            commands = [
                ["python", "train/sft_train.py", "--bundle", str(bundle_path), "--dry-run"],
                ["python", "train/dpo_train.py", "--bundle", str(bundle_path), "--dry-run"],
                ["python", "train/grpo_train.py", "--bundle", str(bundle_path), "--dry-run"],
                ["python", "train/eval.py", "--bundle", str(bundle_path), "--dry-run"],
            ]
            for command in commands:
                completed = subprocess.run(command, check=True, capture_output=True, text=True)
                payload = json.loads(completed.stdout)
                self.assertIn("bundle", payload)

    def test_bundle_scripts_run_after_reorganization(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            demo_dir = Path(tmpdir) / "demo_bundle"
            project_dir = Path(tmpdir) / "project_bundle"
            synthetic_dir = Path(tmpdir) / "synthetic_bundle"
            commands = [
                ["python", "scripts/build_demo_bundle.py", "--output-dir", str(demo_dir)],
                ["python", "scripts/build_project_bundle.py", "--output-dir", str(project_dir)],
                ["python", "scripts/build_synthetic_bundle.py", "--output-dir", str(synthetic_dir), "--num-projects", "6", "--seed", "7"],
            ]
            for command in commands:
                subprocess.run(command, check=True, capture_output=True, text=True)
            self.assertTrue((demo_dir / "bundle.json").exists())
            self.assertTrue((project_dir / "bundle.json").exists())
            self.assertTrue((synthetic_dir / "bundle.json").exists())

    def test_synthetic_bundle_contains_multiple_training_records(self):
        bundle = build_synthetic_bundle(num_projects=8, seed=7)
        self.assertEqual(len(bundle.task_datasets["sft_audit_item"]), 8)
        self.assertEqual(len(bundle.task_datasets["dpo_audit_item"]), 8)
        self.assertEqual(len(bundle.task_datasets["grpo_audit_item"]), 8)
        self.assertIn("projects", bundle.source_artifacts)
        self.assertEqual(bundle.source_artifacts["synthetic_meta"]["num_projects"], 8)

    def test_text_posttrain_pipeline_supports_dry_run(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output_root = Path(tmpdir) / "text_posttrain"
            command = [
                "python",
                "scripts/run_text_posttrain.py",
                "--output-root",
                str(output_root),
                "--num-projects",
                "8",
                "--dry-run",
            ]
            subprocess.run(command, check=True, capture_output=True, text=True)
            self.assertTrue((output_root / "bundle" / "bundle.json").exists())


if __name__ == "__main__":
    unittest.main()
