from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the text post-training pipeline: bundle -> SFT -> DPO -> GRPO.")
    parser.add_argument("--bundle", help="Path to an existing bundle.json. If omitted, a demo bundle is generated first.")
    parser.add_argument("--bundle-type", choices=["synthetic", "demo"], default="synthetic", help="Bundle generator used when --bundle is omitted.")
    parser.add_argument("--num-projects", type=int, default=64, help="Number of synthetic projects when --bundle-type=synthetic.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for synthetic bundle generation.")
    parser.add_argument("--output-root", default="outputs/text_posttrain", help="Root directory for stage outputs.")
    parser.add_argument("--model-name-or-path", default="Qwen/Qwen2.5-14B-Instruct", help="Starting model for SFT.")
    parser.add_argument("--peft", choices=["lora", "qlora"], default="qlora", help="Adapter strategy.")
    parser.add_argument("--batch-size", type=int, default=1, help="Per-device batch size.")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8, help="Gradient accumulation steps.")
    parser.add_argument("--learning-rate", type=float, default=2e-4, help="Learning rate.")
    parser.add_argument("--num-epochs", type=int, default=1, help="Number of epochs.")
    parser.add_argument("--max-steps", type=int, default=20, help="Maximum steps for each stage.")
    parser.add_argument("--max-seq-len", type=int, default=2048, help="Maximum sequence length.")
    parser.add_argument("--max-prompt-length", type=int, default=1536, help="Maximum prompt length for DPO/GRPO.")
    parser.add_argument("--max-completion-length", type=int, default=512, help="Maximum completion length for GRPO.")
    parser.add_argument("--num-generations", type=int, default=4, help="Number of GRPO generations per prompt.")
    parser.add_argument("--temperature", type=float, default=0.8, help="GRPO temperature.")
    parser.add_argument("--top-p", type=float, default=0.95, help="GRPO top-p.")
    parser.add_argument("--report-to", default="none", help="Tracking backends: none, tensorboard, wandb, or comma-separated values.")
    parser.add_argument("--run-name", help="Optional base run name. Stage suffixes are appended automatically.")
    parser.add_argument("--logging-dir", help="Optional root directory for stage log files.")
    parser.add_argument("--wandb-project", help="Weights & Biases project name.")
    parser.add_argument("--wandb-entity", help="Weights & Biases entity/team.")
    parser.add_argument("--launcher", choices=["python", "accelerate"], default="python", help="How to launch each stage.")
    parser.add_argument("--num-processes", type=int, default=1, help="Number of processes when using accelerate.")
    parser.add_argument("--dry-run", action="store_true", help="Validate the full pipeline without importing trainer dependencies.")
    return parser


def _run_command(command: list[str]) -> None:
    print("$ " + " ".join(shlex.quote(part) for part in command))
    subprocess.run(command, check=True, cwd=ROOT)


def _stage_prefix(args) -> list[str]:
    if args.launcher == "accelerate":
        return ["accelerate", "launch", "--num_processes", str(args.num_processes)]
    return [sys.executable]


def _stage_entry(module_name: str) -> list[str]:
    return ["-m", module_name]


def _stage_logging_dir(args, stage_name: str) -> str | None:
    if not args.logging_dir:
        return None
    return str(Path(args.logging_dir) / stage_name)


def _stage_run_name(args, stage_name: str) -> str | None:
    if not args.run_name:
        return None
    return f"{args.run_name}-{stage_name}"


def main() -> None:
    args = _build_arg_parser().parse_args()
    output_root = Path(args.output_root)
    bundle_path = Path(args.bundle) if args.bundle else output_root / "bundle" / "bundle.json"

    if args.bundle is None:
        build_script = "build_synthetic_bundle.py" if args.bundle_type == "synthetic" else "build_demo_bundle.py"
        build_command = [
            sys.executable,
            str(ROOT / "scripts" / build_script),
            "--output-dir",
            str(bundle_path.parent),
        ]
        if args.bundle_type == "synthetic":
            build_command.extend(["--num-projects", str(args.num_projects), "--seed", str(args.seed)])
        _run_command(build_command)

    common_args = [
        "--bundle",
        str(bundle_path),
        "--model-name-or-path",
        args.model_name_or_path,
        "--peft",
        args.peft,
        "--batch-size",
        str(args.batch_size),
        "--gradient-accumulation-steps",
        str(args.gradient_accumulation_steps),
        "--learning-rate",
        str(args.learning_rate),
        "--num-epochs",
        str(args.num_epochs),
        "--max-steps",
        str(args.max_steps),
        "--max-seq-len",
        str(args.max_seq_len),
        "--report-to",
        args.report_to,
    ]
    if args.wandb_project:
        common_args.extend(["--wandb-project", args.wandb_project])
    if args.wandb_entity:
        common_args.extend(["--wandb-entity", args.wandb_entity])
    if args.dry_run:
        common_args.append("--dry-run")

    sft_output = output_root / "sft"
    dpo_output = output_root / "dpo"
    grpo_output = output_root / "grpo"
    stage_prefix = _stage_prefix(args)

    sft_command = [
        *stage_prefix,
        *_stage_entry("train.sft_train"),
        "--output-dir",
        str(sft_output),
        *common_args,
    ]
    sft_run_name = _stage_run_name(args, "sft")
    if sft_run_name:
        sft_command.extend(["--run-name", sft_run_name])
    sft_logging_dir = _stage_logging_dir(args, "sft")
    if sft_logging_dir:
        sft_command.extend(["--logging-dir", sft_logging_dir])
    _run_command(sft_command)

    dpo_command = [
        *stage_prefix,
        *_stage_entry("train.dpo_train"),
        "--output-dir",
        str(dpo_output),
        "--bundle",
        str(bundle_path),
        "--model-name-or-path",
        str(sft_output),
        "--peft",
        args.peft,
        "--batch-size",
        str(args.batch_size),
        "--gradient-accumulation-steps",
        str(args.gradient_accumulation_steps),
        "--learning-rate",
        str(args.learning_rate),
        "--num-epochs",
        str(args.num_epochs),
        "--max-steps",
        str(args.max_steps),
        "--max-seq-len",
        str(args.max_seq_len),
        "--max-prompt-length",
        str(args.max_prompt_length),
        "--report-to",
        args.report_to,
    ]
    if args.wandb_project:
        dpo_command.extend(["--wandb-project", args.wandb_project])
    if args.wandb_entity:
        dpo_command.extend(["--wandb-entity", args.wandb_entity])
    dpo_run_name = _stage_run_name(args, "dpo")
    if dpo_run_name:
        dpo_command.extend(["--run-name", dpo_run_name])
    dpo_logging_dir = _stage_logging_dir(args, "dpo")
    if dpo_logging_dir:
        dpo_command.extend(["--logging-dir", dpo_logging_dir])
    if args.dry_run:
        dpo_command.append("--dry-run")
    _run_command(dpo_command)

    grpo_command = [
        *stage_prefix,
        *_stage_entry("train.grpo_train"),
        "--output-dir",
        str(grpo_output),
        "--bundle",
        str(bundle_path),
        "--model-name-or-path",
        str(dpo_output),
        "--peft",
        args.peft,
        "--batch-size",
        str(args.batch_size),
        "--gradient-accumulation-steps",
        str(args.gradient_accumulation_steps),
        "--learning-rate",
        str(args.learning_rate),
        "--num-epochs",
        str(args.num_epochs),
        "--max-steps",
        str(args.max_steps),
        "--max-seq-len",
        str(args.max_seq_len),
        "--max-prompt-length",
        str(args.max_prompt_length),
        "--max-completion-length",
        str(args.max_completion_length),
        "--num-generations",
        str(args.num_generations),
        "--temperature",
        str(args.temperature),
        "--top-p",
        str(args.top_p),
        "--report-to",
        args.report_to,
    ]
    if args.wandb_project:
        grpo_command.extend(["--wandb-project", args.wandb_project])
    if args.wandb_entity:
        grpo_command.extend(["--wandb-entity", args.wandb_entity])
    grpo_run_name = _stage_run_name(args, "grpo")
    if grpo_run_name:
        grpo_command.extend(["--run-name", grpo_run_name])
    grpo_logging_dir = _stage_logging_dir(args, "grpo")
    if grpo_logging_dir:
        grpo_command.extend(["--logging-dir", grpo_logging_dir])
    if args.dry_run:
        grpo_command.append("--dry-run")
    _run_command(grpo_command)

    print(f"Text post-training pipeline completed. Outputs are under {output_root}.")


if __name__ == "__main__":
    main()
