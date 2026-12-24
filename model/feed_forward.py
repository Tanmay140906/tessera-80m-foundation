import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class SwiGLU(nn.Module):

    def __init__(self, config: ModelConfig):
        super().__init__()

        # Combined gate and up projection
        self.gate_up_proj = nn.Linear(
            config.d_model,
            2 * config.d_ff,
            bias=config.bias
        )

        # Down projection
        self.down_proj = nn.Linear(
            config.d_ff,
            config.d_model,
            bias=config.bias
        )

        self._init_weights(config)

    def _init_weights(self, config):

        for layer in (
            self.gate_up_proj,
            self.down_proj
        ):

            nn.init.normal_(
                layer.weight,
                mean=0.0,
                std=config.init_std
            )

            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(
        self,
        x: torch.Tensor
    ) -> torch.Tensor:

        gate, up = self.gate_up_proj(x).chunk(
            2,
            dim=-1
        )

        # SwiGLU gating mechanism
        hidden = F.silu(gate) * up

        return self.down_proj(hidden)