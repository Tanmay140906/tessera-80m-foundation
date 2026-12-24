import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention_backend import scaled_dot_product_attention 
from inference.kv_cache import KVCache

from .config import ModelConfig
from .rope import RotaryEmbedding


class GroupedQueryAttention(nn.Module):

    def __init__(self, config: ModelConfig):
        super().__init__()

        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim

        self.gqa_mode = "native"

        self.kv_dim = config.kv_dim
        self.dropout = config.dropout

        # Combined Q, K and V projection
        self.qkv_proj = nn.Linear(
            self.d_model,
            self.d_model + 2 * self.kv_dim,
            bias=config.bias
        )

        # Attention output projection
        self.o_proj = nn.Linear(
            self.d_model,
            self.d_model,
            bias=config.bias
        )

        self._init_weights(config)

    def _init_weights(self, config):

        for layer in (self.qkv_proj, self.o_proj):

            nn.init.normal_(
                layer.weight,
                mean=0.0,
                std=config.init_std
            )

            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        position_offset: int = 0,
        kv_cache: KVCache | None = None,
        layer_idx: int = 0
    ) -> torch.Tensor:

        batch_size, seq_len, _ = x.shape

        qkv = self.qkv_proj(x)

        q, k, v = qkv.split(
            [
                self.d_model,
                self.kv_dim,
                self.kv_dim
            ],
            dim=-1
        )

        q = q.reshape(
            batch_size,
            seq_len,
            self.n_heads,
            self.head_dim
        ).transpose(1, 2)

        k = k.reshape(
            batch_size,
            seq_len,
            self.n_kv_heads,
            self.head_dim
        ).transpose(1, 2)

        v = v.reshape(
            batch_size,
            seq_len,
            self.n_kv_heads,
            self.head_dim
        ).transpose(1, 2)

        # Rotate only newly computed queries and keys
        q, k = rope(q, k, position_offset)

        attn_mask = None
        is_causal = True

        if kv_cache is not None:

            k, v = kv_cache.update(
                layer_idx,
                k,
                v,
                position_offset
            )

            if position_offset == 0:

                # Initial prompt processing
                is_causal = True

            elif seq_len == 1:

                # All cached positions are visible
                is_causal = False

            else:

                # Chunked decoding with an existing cache
                query_positions = torch.arange(
                    position_offset,
                    position_offset + seq_len,
                    device=x.device
                )

                key_positions = torch.arange(
                    k.size(-2),
                    device=x.device
                )

                attn_mask = (
                    key_positions[None, :]
                    <= query_positions[:, None]
                )

                is_causal = False

        output = scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=(
                self.dropout if self.training else 0.0
            ),
            is_causal=is_causal,
            gqa_mode=self.gqa_mode
        )

        output = output.transpose(
            1, 2
        ).reshape(
            batch_size,
            seq_len,
            self.d_model
        )

        return self.o_proj(output)