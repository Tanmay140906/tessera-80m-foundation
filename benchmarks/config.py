from dataclasses import dataclass, field

from model.config import ModelConfig


@dataclass(frozen=True)
class BenchmarkConfig:

    model_config: ModelConfig = field(
        default_factory=ModelConfig
    )

    batch_sizes: tuple[int, ...] = (1,)

    sequence_lengths: tuple[int, ...] = (
        128,
    )

    warmup_iterations: int = 3
    benchmark_iterations: int = 7

    seed: int = 42

    # None uses PyTorch's current thread count
    num_threads: int | None = 10

    results_dir: str = "benchmarks/results"

    def __post_init__(self):

        if self.warmup_iterations < 0:
            raise ValueError("Invalid warmup iterations")

        if self.benchmark_iterations <= 0:
            raise ValueError("Invalid benchmark iterations")

        if not self.batch_sizes or not self.sequence_lengths:
            raise ValueError("Empty benchmark workloads")

        if any(b <= 0 for b in self.batch_sizes):
            raise ValueError("Invalid batch size")

        if any(
            not 0 < t <= self.model_config.max_seq_len
            for t in self.sequence_lengths
        ):
            raise ValueError("Invalid sequence length")

        if self.num_threads is not None:
            if self.num_threads <= 0:
                raise ValueError("Invalid thread count")