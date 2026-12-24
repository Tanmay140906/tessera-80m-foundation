import math

import torch.nn as nn
import torch.nn.functional as F

from ..config import ModelConfig
from ..embeddings import TokenEmbedding
from ..rope import RotaryEmbedding
from ..rmsnorm import RMSNorm

from .transformer_block import ReferenceTransformerBlock


class ReferenceTesseraLM(nn.Module):

    def __init__(self, config: ModelConfig):
        super().__init__()

        self.config = config

        self.embedding = TokenEmbedding(config)
        self.rope = RotaryEmbedding(config)

        self.blocks = nn.ModuleList([
            ReferenceTransformerBlock(config)
            for _ in range(config.n_layers)
        ])

        self.final_norm = RMSNorm(config)

        self.lm_head = nn.Linear(
            config.d_model,
            config.vocab_size,
            bias=False
        )

        # Same weight tying as V1
        if config.tie_embeddings:

            self.lm_head.weight = self.embedding.weight

        else:

            nn.init.normal_(
                self.lm_head.weight,
                mean=0.0,
                std=config.init_std
            )

        self._init_residual_projections()

    def _init_residual_projections(self):

        residual_std = (
            self.config.init_std
            / math.sqrt(2 * self.config.n_layers)
        )

        for block in self.blocks:

            nn.init.normal_(
                block.attention.o_proj.weight,
                mean=0.0,
                std=residual_std
            )

            nn.init.normal_(
                block.ffn.down_proj.weight,
                mean=0.0,
                std=residual_std
            )

    def forward(
        self,
        input_ids,
        targets=None,
        last_token_only=False
    ):

        if input_ids.ndim != 2:
            raise ValueError(
                "Input IDs must have shape (B, T)"
            )

        seq_len = input_ids.size(1)

        if not 0 < seq_len <= self.config.max_seq_len:
            raise ValueError("Invalid sequence length")

        if targets is not None:

            if targets.shape != input_ids.shape:
                raise ValueError("Target shape mismatch")

            if last_token_only:
                raise ValueError(
                    "last_token_only is incompatible with targets"
                )

        # Token embeddings
        x = self.embedding(input_ids)

        # Transformer stack
        for block in self.blocks:
            x = block(x, self.rope)

        # Final normalization
        x = self.final_norm(x)

        if last_token_only:
            x = x[:, -1:, :]

        # Vocabulary projection
        logits = self.lm_head(x)

        loss = None

        if targets is not None:

            loss = F.cross_entropy(
                logits.reshape(
                    -1,
                    self.config.vocab_size
                ).float(),
                targets.reshape(-1),
                ignore_index=-100
            )

        return logits, loss

    def count_parameters(self):

        return sum(
            param.numel()
            for param in self.parameters()
            if param.requires_grad
        )