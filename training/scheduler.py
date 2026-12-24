import math

from .config import TrainingConfig


class CosineLRScheduler:

    def __init__(
        self,
        optimizer,
        config: TrainingConfig
    ):

        self.optimizer = optimizer

        self.max_lr = config.learning_rate
        self.min_lr = config.min_learning_rate

        self.warmup_steps = config.warmup_steps
        self.total_steps = config.total_steps

        if self.total_steps <= self.warmup_steps:
            raise ValueError("Invalid schedule length")

    def get_lr(self, step: int) -> float:

        if step < 0:
            raise ValueError("Step cannot be negative")

        # Linear warmup
        if step < self.warmup_steps:

            return self.max_lr * (
                (step + 1) / self.warmup_steps
            )

        # Clamp at minimum learning rate
        if step >= self.total_steps - 1:

            return self.min_lr

        # Cosine decay
        progress = (
            step - self.warmup_steps + 1
        ) / (
            self.total_steps - self.warmup_steps
        )

        cosine = 0.5 * (
            1.0 + math.cos(math.pi * progress)
        )

        return (
            self.min_lr
            + cosine * (
                self.max_lr - self.min_lr
            )
        )

    def step(self, global_step: int) -> float:

        lr = self.get_lr(global_step)

        for group in self.optimizer.param_groups:
            group["lr"] = lr

        return lr