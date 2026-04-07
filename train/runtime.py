from __future__ import annotations

import inspect
import os
from pathlib import Path
from typing import Any

from .config import TrainingConfig


def add_common_training_args(parser, *, include_generation_args: bool = False, include_dpo_args: bool = False) -> None:
    parser.add_argument("--model-name-or-path", help="Base model or previous stage checkpoint. Defaults to config.base_model.")
    parser.add_argument("--peft", choices=["lora", "qlora"], help="Adapter strategy override.")
    parser.add_argument("--batch-size", type=int, help="Per-device batch size.")
    parser.add_argument("--gradient-accumulation-steps", type=int, help="Gradient accumulation steps.")
    parser.add_argument("--learning-rate", type=float, help="Learning rate.")
    parser.add_argument("--num-epochs", type=int, help="Number of epochs.")
    parser.add_argument("--max-steps", type=int, help="Maximum optimizer steps.")
    parser.add_argument("--max-seq-len", type=int, help="Maximum sequence length.")
    parser.add_argument("--logging-steps", type=int, help="Logging frequency.")
    parser.add_argument("--save-steps", type=int, help="Checkpoint save frequency.")
    parser.add_argument("--report-to", help="Tracking backends: none, tensorboard, wandb, or comma-separated values.")
    parser.add_argument("--run-name", help="Optional training run name.")
    parser.add_argument("--logging-dir", help="Directory for TensorBoard logs.")
    parser.add_argument("--wandb-project", help="Weights & Biases project name.")
    parser.add_argument("--wandb-entity", help="Weights & Biases entity/team.")
    parser.add_argument("--bf16", dest="bf16", action="store_true", help="Enable bf16 training.")
    parser.add_argument("--no-bf16", dest="bf16", action="store_false", help="Disable bf16 training.")
    parser.add_argument("--fp16", dest="fp16", action="store_true", help="Enable fp16 training.")
    parser.add_argument("--no-gradient-checkpointing", dest="gradient_checkpointing", action="store_false", help="Disable gradient checkpointing.")
    parser.set_defaults(bf16=None, fp16=None, gradient_checkpointing=None)

    if include_dpo_args:
        parser.add_argument("--dpo-beta", type=float, help="DPO beta.")
        parser.add_argument("--max-prompt-length", type=int, help="Maximum prompt length.")

    if include_generation_args:
        parser.add_argument("--max-prompt-length", type=int, help="Maximum prompt length.")
        parser.add_argument("--max-completion-length", type=int, help="Maximum completion length.")
        parser.add_argument("--num-generations", type=int, help="Number of sampled completions per prompt.")
        parser.add_argument("--temperature", type=float, help="Sampling temperature.")
        parser.add_argument("--top-p", type=float, help="Nucleus sampling top-p.")
        parser.add_argument("--reward-log-path", help="Optional JSONL path for detailed GRPO reward logs.")


def build_config_from_args(args, *, output_dir: str) -> TrainingConfig:
    config = TrainingConfig(output_dir=output_dir)
    for field in [
        "peft",
        "batch_size",
        "gradient_accumulation_steps",
        "learning_rate",
        "num_epochs",
        "max_steps",
        "max_seq_len",
        "logging_steps",
        "save_steps",
        "report_to",
        "run_name",
        "logging_dir",
        "wandb_project",
        "wandb_entity",
        "bf16",
        "fp16",
        "gradient_checkpointing",
        "dpo_beta",
        "max_prompt_length",
        "max_completion_length",
        "num_generations",
        "temperature",
        "top_p",
        "reward_log_path",
    ]:
        value = getattr(args, field, None)
        if value is not None:
            setattr(config, field, value)
    return config


def resolve_model_name_or_path(args, config: TrainingConfig) -> str:
    return args.model_name_or_path or config.base_model


def is_adapter_checkpoint(model_name_or_path: str | Path) -> bool:
    path = Path(model_name_or_path)
    return path.exists() and (path / "adapter_config.json").exists()


def _resolve_torch_dtype(config: TrainingConfig):
    import torch

    if torch.cuda.is_available() and config.bf16 and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if torch.cuda.is_available() and config.fp16:
        return torch.float16
    return torch.float32


def load_tokenizer(model_name_or_path: str, fallback_model: str | None = None):
    from transformers import AutoTokenizer

    candidates = [model_name_or_path]
    if fallback_model and fallback_model not in candidates:
        candidates.append(fallback_model)
    last_error = None
    for candidate in candidates:
        try:
            tokenizer = AutoTokenizer.from_pretrained(candidate, trust_remote_code=True)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            return tokenizer
        except Exception as exc:  # pragma: no cover - exercised only with missing/invalid checkpoints
            last_error = exc
    raise RuntimeError(f"Failed to load tokenizer from {candidates}: {last_error}") from last_error


def create_lora_config(config: TrainingConfig):
    from peft import LoraConfig

    target_modules: Any = config.lora_target_modules
    if target_modules != "all-linear":
        target_modules = [item.strip() for item in str(target_modules).split(",") if item.strip()]
    return LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=target_modules,
        task_type="CAUSAL_LM",
        bias="none",
    )


def load_model_for_training(model_name_or_path: str, config: TrainingConfig):
    import torch
    from peft import AutoPeftModelForCausalLM, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    dtype = _resolve_torch_dtype(config)
    common_kwargs: dict[str, Any] = {"trust_remote_code": True}
    if torch.cuda.is_available():
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
        if world_size > 1 and local_rank >= 0:
            common_kwargs["device_map"] = {"": local_rank}
        else:
            common_kwargs["device_map"] = "auto"
        common_kwargs["low_cpu_mem_usage"] = True
    if dtype != torch.float32:
        common_kwargs["torch_dtype"] = dtype

    if is_adapter_checkpoint(model_name_or_path):
        model = AutoPeftModelForCausalLM.from_pretrained(
            model_name_or_path,
            is_trainable=True,
            **common_kwargs,
        )
        if config.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False
        return model, None

    if config.peft == "qlora":
        compute_dtype = dtype if dtype != torch.float32 else torch.float16
        common_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **common_kwargs)
    if config.peft == "qlora":
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=config.gradient_checkpointing)
    elif config.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    return model, create_lora_config(config)


def build_trainer_processing_kwargs(trainer_cls, tokenizer) -> dict[str, Any]:
    params = inspect.signature(trainer_cls.__init__).parameters
    if "processing_class" in params:
        return {"processing_class": tokenizer}
    if "tokenizer" in params:
        return {"tokenizer": tokenizer}
    return {}


def normalize_report_to(report_to: str | None) -> list[str]:
    if not report_to:
        return []
    raw_values = [item.strip().lower() for item in str(report_to).split(",") if item.strip()]
    if not raw_values or "none" in raw_values:
        return []
    if "all" in raw_values:
        raw_values = ["tensorboard", "wandb"]
    normalized: list[str] = []
    for value in raw_values:
        if value not in {"tensorboard", "wandb"}:
            continue
        if value not in normalized:
            normalized.append(value)
    return normalized


def resolve_logging_dir(config: TrainingConfig) -> str:
    return config.logging_dir or str(Path(config.output_dir) / "logs")


def resolve_run_name(config: TrainingConfig) -> str:
    return config.run_name or Path(config.output_dir).name


def prepare_tracking_env(config: TrainingConfig) -> None:
    report_to = normalize_report_to(config.report_to)
    if "wandb" not in report_to:
        return
    if config.wandb_project:
        os.environ.setdefault("WANDB_PROJECT", config.wandb_project)
    if config.wandb_entity:
        os.environ.setdefault("WANDB_ENTITY", config.wandb_entity)
    os.environ.setdefault("WANDB_DIR", config.output_dir)


def build_sft_args(config: TrainingConfig):
    from transformers import TrainingArguments

    bf16 = bool(config.bf16)
    fp16 = bool(config.fp16 and not bf16)
    report_to = normalize_report_to(config.report_to)
    common_kwargs = dict(
        output_dir=config.output_dir,
        per_device_train_batch_size=config.batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        num_train_epochs=config.num_epochs,
        logging_steps=config.logging_steps,
        max_steps=config.max_steps,
        save_strategy="steps",
        save_steps=config.save_steps,
        save_total_limit=config.save_total_limit,
        warmup_ratio=config.warmup_ratio,
        lr_scheduler_type=config.lr_scheduler_type,
        report_to=report_to,
        run_name=resolve_run_name(config),
        logging_dir=resolve_logging_dir(config),
        bf16=bf16,
        fp16=fp16,
        gradient_checkpointing=config.gradient_checkpointing,
        remove_unused_columns=False,
    )
    try:
        from trl import SFTConfig

        return SFTConfig(
            **common_kwargs,
            max_length=config.max_seq_len,
        )
    except Exception:  # pragma: no cover - fallback only used for incompatible TRL versions
        return TrainingArguments(**common_kwargs)


def build_dpo_args(config: TrainingConfig):
    from transformers import TrainingArguments

    bf16 = bool(config.bf16)
    fp16 = bool(config.fp16 and not bf16)
    report_to = normalize_report_to(config.report_to)
    common_kwargs = dict(
        output_dir=config.output_dir,
        per_device_train_batch_size=config.batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        num_train_epochs=config.num_epochs,
        logging_steps=config.logging_steps,
        max_steps=config.max_steps,
        save_strategy="steps",
        save_steps=config.save_steps,
        save_total_limit=config.save_total_limit,
        warmup_ratio=config.warmup_ratio,
        lr_scheduler_type=config.lr_scheduler_type,
        report_to=report_to,
        run_name=resolve_run_name(config),
        logging_dir=resolve_logging_dir(config),
        bf16=bf16,
        fp16=fp16,
        gradient_checkpointing=config.gradient_checkpointing,
        remove_unused_columns=False,
    )
    try:
        from trl import DPOConfig

        return DPOConfig(
            **common_kwargs,
            beta=config.dpo_beta,
            max_prompt_length=config.max_prompt_length,
            max_length=config.max_seq_len,
        )
    except Exception:  # pragma: no cover
        return TrainingArguments(**common_kwargs)


def build_grpo_args(config: TrainingConfig):
    from transformers import TrainingArguments

    bf16 = bool(config.bf16)
    fp16 = bool(config.fp16 and not bf16)
    report_to = normalize_report_to(config.report_to)
    common_kwargs = dict(
        output_dir=config.output_dir,
        per_device_train_batch_size=config.batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        num_train_epochs=config.num_epochs,
        logging_steps=config.logging_steps,
        max_steps=config.max_steps,
        save_strategy="steps",
        save_steps=config.save_steps,
        save_total_limit=config.save_total_limit,
        warmup_ratio=config.warmup_ratio,
        lr_scheduler_type=config.lr_scheduler_type,
        report_to=report_to,
        run_name=resolve_run_name(config),
        logging_dir=resolve_logging_dir(config),
        bf16=bf16,
        fp16=fp16,
        gradient_checkpointing=config.gradient_checkpointing,
        remove_unused_columns=False,
    )
    try:
        from trl import GRPOConfig

        return GRPOConfig(
            **common_kwargs,
            max_prompt_length=config.max_prompt_length,
            max_completion_length=config.max_completion_length,
            num_generations=config.num_generations,
            temperature=config.temperature,
            top_p=config.top_p,
            use_vllm=False,
        )
    except Exception:  # pragma: no cover
        return TrainingArguments(**common_kwargs)
