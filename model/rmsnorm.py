import torch
import torch.nn as nn

from .config import ModelConfig


class RMSNorm(nn.Module):

    def __init__(self, config: ModelConfig):
        super().__init__()

        self.eps = config.rms_norm_eps

        self.weight = nn.Parameter(
            torch.ones(config.d_model)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        input_dtype = x.dtype

        # FP32 for numerical stability
        x = x.float()

        # Mean of squared activations
        mean_square = x.square().mean(
            dim=-1,
            keepdim=True
        )

        # Reciprocal root mean square
        inv_rms = torch.rsqrt(
            mean_square + self.eps
        )

        # Normalize and apply learnable scaling
        x = x * inv_rms
        x = x * self.weight.float()

        # Restore original precision
        return x.to(input_dtype)