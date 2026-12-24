import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ModelConfig


class ReferenceAttention(nn.Module):

    def __init__(self, config: ModelConfig):
        super().__init__()

        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.n_rep = config.n_rep
        self.d_model = config.d_model
        self.dropout = config.dropout

        self.scale = self.head_dim ** -0.5

        # Separate Q, K and V projections
        self.q_proj = nn.Linear(
            config.d_model,
            config.d_model,
            bias=config.bias
        )

        self.k_proj = nn.Linear(
            config.d_model,
            config.kv_dim,
            bias=config.bias
        )

        self.v_proj = nn.Linear(
            config.d_model,
            config.kv_dim,
            bias=config.bias
        )

        self.o_proj = nn.Linear(
            config.d_model,
            config.d_model,
            bias=config.bias
        )

        for projection in (
            self.q_proj,
            self.k_proj,
            self.v_proj,
            self.o_proj
        ):
            nn.init.normal_(
                projection.weight,
                mean=0.0,
                std=config.init_std
            )

            if projection.bias is not None:
                nn.init.zeros_(projection.bias)

    def forward(self, x, rope):

        batch_size, seq_len, _ = x.shape

        # Independent linear projections
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # Convert to multi-head representation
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

        # Rotary positional embeddings
        q, k = rope(q, k)

        # Explicit GQA expansion
        if self.n_rep > 1:

            k = k.repeat_interleave(
                self.n_rep,
                dim=1
            )

            v = v.repeat_interleave(
                self.n_rep,
                dim=1
            )

        # Scaled dot-product attention
        scores = torch.matmul(
            q,
            k.transpose(-2, -1)
        ) * self.scale

        # Explicit causal mask
        causal_mask = torch.ones(
            seq_len,
            seq_len,
            device=x.device,
            dtype=torch.bool
        ).triu(diagonal=1)

        scores = scores.masked_fill(
            causal_mask,
            float("-inf")
        )

        # Attention probabilities
        attention_weights = F.softmax(
            scores,
            dim=-1,
            dtype=torch.float32
        ).to(q.dtype)

        attention_weights = F.dropout(
            attention_weights,
            p=self.dropout,
            training=self.training
        )

        # Weighted sum of values
        output = torch.matmul(
            attention_weights,
            v
        )

        output = output.transpose(
            1, 2
        ).reshape(
            batch_size,
            seq_len,
            self.d_model
        )

        return self.o_proj(output)