import torch.nn as nn
import torch.nn.functional as F

from ..config import ModelConfig


class ReferenceSwiGLU(nn.Module):

    def __init__(self, config: ModelConfig):
        super().__init__()

        self.gate_proj = nn.Linear(
            config.d_model,
            config.d_ff,
            bias=config.bias
        )

        self.up_proj = nn.Linear(
            config.d_model,
            config.d_ff,
            bias=config.bias
        )

        self.down_proj = nn.Linear(
            config.d_ff,
            config.d_model,
            bias=config.bias
        )

        for projection in (
            self.gate_proj,
            self.up_proj,
            self.down_proj
        ):
            nn.init.normal_(
                projection.weight,
                mean=0.0,
                std=config.init_std
            )

            if projection.bias is not None:
                nn.init.zeros_(projection.bias)

    def forward(self, x):

        gate = self.gate_proj(x)
        up = self.up_proj(x)

        activated_gate = F.silu(gate)

        hidden = activated_gate * up

        return self.down_proj(hidden)