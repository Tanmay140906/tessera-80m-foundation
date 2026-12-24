import torch
import torch.nn as nn

from .config import ModelConfig


class TokenEmbedding(nn.Embedding):

    def __init__(self, config: ModelConfig):

        super().__init__(
            num_embeddings=config.vocab_size,
            embedding_dim=config.d_model
        )

        nn.init.normal_(
            self.weight,
            mean=0.0,
            std=config.init_std
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:

        return super().forward(input_ids) 