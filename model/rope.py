import torch
import torch.nn as nn

from .config import ModelConfig


class RotaryEmbedding(nn.Module):

    def __init__(self, config: ModelConfig):
        super().__init__()

        self.head_dim = config.head_dim
        self.max_seq_len = config.max_seq_len

        # Inverse frequencies in FP32
        inv_freq = 1.0 / (
            config.rope_theta ** (
                torch.arange(
                    0,
                    self.head_dim,
                    2,
                    dtype=torch.float32
                ) / self.head_dim
            )
        )

        positions = torch.arange(
            self.max_seq_len,
            dtype=torch.float32
        )

        # Shape: [max_seq_len, head_dim / 2]
        frequencies = torch.outer(
            positions,
            inv_freq
        )

        self.register_buffer(
            "cos_cached",
            frequencies.cos(),
            persistent=False
        )

        self.register_buffer(
            "sin_cached",
            frequencies.sin(),
            persistent=False
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        position_offset: int = 0
    ):

        seq_len = q.size(-2)
        end = position_offset + seq_len

        if position_offset < 0 or end > self.max_seq_len:
            raise ValueError(
                "RoPE position exceeds context limits"
            )

        cos = self.cos_cached[
            position_offset:end
        ][None, None, :, :]

        sin = self.sin_cached[
            position_offset:end
        ][None, None, :, :]

        q = self._rotate(q, cos, sin)
        k = self._rotate(k, cos, sin)

        return q, k

    @staticmethod
    def _rotate(x, cos, sin):

        input_dtype = x.dtype

        x = x.float()

        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]

        rotated_even = (
            x_even * cos - x_odd * sin
        )

        rotated_odd = (
            x_even * sin + x_odd * cos
        )

        rotated = torch.stack(
            (rotated_even, rotated_odd),
            dim=-1
        ).flatten(-2)

        return rotated.to(input_dtype)