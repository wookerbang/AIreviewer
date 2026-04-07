from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional


@dataclass
class TrainingConfig:
    base_model: str = "Qwen/Qwen2.5-14B-Instruct"
    peft: str = "qlora"
    max_seq_len: int = 2048
    max_prompt_length: int = 1536
    max_completion_length: int = 512
    batch_size: int = 1
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-4
    num_epochs: int = 1
    output_dir: str = "outputs"
    max_steps: int = 20
    logging_steps: int = 1
    save_steps: int = 20
    save_total_limit: int = 2
    warmup_ratio: float = 0.03
    lr_scheduler_type: str = "cosine"
    report_to: str = "none"
    run_name: Optional[str] = None
    logging_dir: Optional[str] = None
    wandb_project: Optional[str] = None
    wandb_entity: Optional[str] = None
    gradient_checkpointing: bool = True
    bf16: bool = True
    fp16: bool = False
    dpo_beta: float = 0.1
    num_generations: int = 4
    temperature: float = 0.8
    top_p: float = 0.95
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: str = "all-linear"
    reward_log_path: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)
