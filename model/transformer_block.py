import torch
import torch.nn as nn

from inference.kv_cache import KVCache
from .config import ModelConfig
from .rmsnorm import RMSNorm
from .rope import RotaryEmbedding
from .attention import GroupedQueryAttention
from .feed_forward import SwiGLU


class TransformerBlock(nn.Module):

    def __init__(self, config: ModelConfig):
        super().__init__()

        self.attention_norm = RMSNorm(config)
        self.ffn_norm = RMSNorm(config)

        self.attention = GroupedQueryAttention(config)
        self.ffn = SwiGLU(config)

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        position_offset: int = 0,
        kv_cache: KVCache | None = None,
        layer_idx: int = 0
    ) -> torch.Tensor:

        # Pre-normalization + attention + residual
        x = x + self.attention(
            self.attention_norm(x),
            rope,
            position_offset,
            kv_cache=kv_cache,
            layer_idx=layer_idx
        )

        # Pre-normalization + SwiGLU + residual
        x = x + self.ffn(
            self.ffn_norm(x)
        )

        return x