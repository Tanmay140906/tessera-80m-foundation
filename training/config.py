
from dataclasses import dataclass, field

from model.config import ModelConfig


@dataclass(frozen=True)
class TrainingConfig:

    model_config: ModelConfig = field(
        default_factory=ModelConfig
    )

    # Dataset and batching
    seq_len: int | None = None
    micro_batch_size: int = 2
    gradient_accumulation_steps: int = 16

    total_train_tokens: int = 1_616_790_448

    # Optimizer
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5

    beta1: float = 0.9
    beta2: float = 0.95
    adam_eps: float = 1e-8
    weight_decay: float = 0.1

    max_grad_norm: float = 1.0
    warmup_ratio: float = 0.02

    # Model optimizations
    activation_checkpointing: bool = False
    compile_model: bool = False

    memory_efficient_loss: bool = True
    loss_chunk_size: int = 256

    gqa_mode: str = "auto"

    # Logging
    log_interval: int = 10
    eval_interval: int = 250
    checkpoint_interval: int = 250

    eval_batches: int = 32

    # Diagnostics
    diagnostics_enabled: bool = True
    diagnostics_interval: int = 250

    monitor_activations: bool = True
    monitor_gradients: bool = True

    monitor_parameter_stats: bool = False
    monitor_parameter_updates: bool = False

    # Checkpoints
    checkpoint_dir: str = "checkpoints"
    keep_last_checkpoints: int = 3

    # Logging directory
    log_dir: str = "logs"

    # Runtime
    seed: int = 42
    pin_memory: bool = True

    max_consecutive_skipped_steps: int = 10

    @property
    def tokens_per_microbatch(self):
        return (
            self.micro_batch_size
            * self.seq_len
        )

    @property
    def tokens_per_step(self):
        return (
            self.tokens_per_microbatch
            * self.gradient_accumulation_steps
        )

    @property
    def total_steps(self):
        return (
            self.total_train_tokens
            // self.tokens_per_step
        )

    @property
    def warmup_steps(self):
        return max(
            1,
            int(self.total_steps * self.warmup_ratio),
        )

    @property
    def scheduled_tokens(self):
        return (
            self.total_steps
            * self.tokens_per_step
        )

    def __post_init__(self):

        if self.seq_len is None:
            object.__setattr__(
                self,
                "seq_len",
                self.model_config.max_seq_len,
            )

        if not (
            0 < self.seq_len
            <= self.model_config.max_seq_len
        ):
            raise ValueError(
                "Invalid training sequence length"
            )

        positive_fields = (
            "micro_batch_size",
            "gradient_accumulation_steps",
            "total_train_tokens",
            "loss_chunk_size",
            "log_interval",
            "eval_interval",
            "checkpoint_interval",
            "eval_batches",
            "diagnostics_interval",
            "keep_last_checkpoints",
            "max_consecutive_skipped_steps",
        )

        for name in positive_fields:
            if getattr(self, name) <= 0:
                raise ValueError(
                    f"{name} must be positive"
                )

        if not 0 <= self.warmup_ratio < 1:
            raise ValueError("Invalid warmup ratio")

        if not (
            0 <= self.min_learning_rate
            <= self.learning_rate
        ) or self.learning_rate <= 0:
            raise ValueError("Invalid learning rates")

        if not (
            0 <= self.beta1 < 1
            and 0 <= self.beta2 < 1
        ):
            raise ValueError("Invalid AdamW betas")

        if self.adam_eps <= 0:
            raise ValueError("Invalid AdamW epsilon")

        if self.weight_decay < 0:
            raise ValueError("Invalid weight decay")

        if self.max_grad_norm <= 0:
            raise ValueError("Invalid gradient norm")

        if self.total_steps <= self.warmup_steps:
            raise ValueError(
                "Training budget is too small"
            )

        if self.gqa_mode not in (
            "auto", "native", "expanded"
        ):
            raise ValueError("Invalid GQA mode")
