from dataclasses import dataclass,field
from model.config import ModelConfig

@dataclass(frozen=True)
class TrainingConfig:

    # Batch configuration
    model_config: ModelConfig = field(
        default_factory=ModelConfig
    )

    seq_len: int | None = None
    
    micro_batch_size: int = 2
    gradient_accumulation_steps: int = 16

    # AdamW
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5

    beta1: float = 0.9
    beta2: float = 0.95
    adam_eps: float = 1e-8
    weight_decay: float = 0.1

    # Training schedule
    total_train_tokens: int = 1_616_790_448
    warmup_ratio: float = 0.02

    # Stability
    max_grad_norm: float = 1.0

    # Logging and checkpointing
    log_interval: int = 10
    eval_interval: int = 250
    checkpoint_interval: int = 250
    eval_batches: int = 32

    # Reproducibility
    seed: int = 42

    # Performance
    activation_checkpointing: bool = False
    compile_model: bool = False

    @property
    def tokens_per_step(self):

        return (
            self.micro_batch_size
            * self.seq_len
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
            int(self.total_steps * self.warmup_ratio)
        )

    def __post_init__(self):

        # Derive sequence length from model configuration
        if self.seq_len is None:
            object.__setattr__(
                self,
                "seq_len",
                self.model_config.max_seq_len
            )

        # Validate sequence length
        if not 0 < self.seq_len <= self.model_config.max_seq_len:
            raise ValueError("Invalid training sequence length")

        # Validate batch configuration
        if min(
            self.seq_len,
            self.micro_batch_size,
            self.gradient_accumulation_steps
        ) <= 0:
            raise ValueError("Invalid batch configuration")

        if not 0 <= self.warmup_ratio < 1:
            raise ValueError("Invalid warmup ratio")

        if not 0 < self.min_learning_rate <= self.learning_rate:
            raise ValueError("Invalid learning rates")

        if self.total_steps <= self.warmup_steps:
            raise ValueError("Insufficient training steps")