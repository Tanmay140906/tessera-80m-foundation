import torch.nn as nn

from ..config import ModelConfig
from ..rmsnorm import RMSNorm

from .attention import ReferenceAttention
from .feed_forward import ReferenceSwiGLU


class ReferenceTransformerBlock(nn.Module):

    def __init__(self, config: ModelConfig):
        super().__init__()

        self.attention_norm = RMSNorm(config)
        self.ffn_norm = RMSNorm(config)

        self.attention = ReferenceAttention(config)
        self.ffn = ReferenceSwiGLU(config)

    def forward(self, x, rope):

        attention_output = self.attention(
            self.attention_norm(x),
            rope
        )

        x = x + attention_output

        ffn_output = self.ffn(
            self.ffn_norm(x)
        )

        x = x + ffn_output

        return x