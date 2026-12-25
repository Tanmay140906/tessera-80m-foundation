import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .loss import chunked_linear_cross_entropy
from inference.kv_cache import KVCache
from .config import ModelConfig
from .embeddings import TokenEmbedding
from .rmsnorm import RMSNorm
from .rope import RotaryEmbedding
from .transformer_block import TransformerBlock

from torch.utils.checkpoint import checkpoint

class TesseraLM(nn.Module):

    def __init__(self, config: ModelConfig):
        super().__init__()

        self.config = config

        # Token embeddings
        self.embedding = TokenEmbedding(config)

        # One shared RoPE cache
        self.rope = RotaryEmbedding(config)

        # Transformer stack
        self.blocks = nn.ModuleList([
            TransformerBlock(config)
            for _ in range(config.n_layers)
        ])

        # Final normalization
        self.final_norm = RMSNorm(config)

        # Language modeling head
        self.lm_head = nn.Linear(
            config.d_model,
            config.vocab_size,
            bias=False
        )

        self.activation_checkpointing = False

        # Weight tying
        if config.tie_embeddings:

            self.lm_head.weight = self.embedding.weight

        else:

            nn.init.normal_(
                self.lm_head.weight,
                mean=0.0,
                std=config.init_std
            )

        # Depth-scaled residual initialization
        self._init_residual_projections()

    def _init_residual_projections(self):

        std = self.config.init_std / math.sqrt(
            2 * self.config.n_layers
        )

        for block in self.blocks:

            nn.init.normal_(
                block.attention.o_proj.weight,
                mean=0.0,
                std=std
            )

            nn.init.normal_(
                block.ffn.down_proj.weight,
                mean=0.0,
                std=std
            )

    def set_gqa_mode(self, mode: str):

        if mode not in ("native", "expanded"):
            raise ValueError("Invalid GQA execution mode")

        for block in self.blocks:
            block.attention.gqa_mode = mode

    def set_activation_checkpointing(
        self,
        enabled: bool = True
    ):

        self.activation_checkpointing = enabled 


    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        last_token_only: bool = False,
        kv_cache: KVCache | None = None,
        return_logits=True,
        loss_chunk_size=256,
    ):

        if input_ids.ndim != 2:
            raise ValueError(
                "Expected input_ids with shape [B, T]"
            )

        batch_size, seq_len = input_ids.shape

        if not 0 < seq_len <= self.config.max_seq_len:
            raise ValueError("Invalid sequence length")

        position_offset = 0

        if not return_logits and targets is None:
            raise ValueError(
                "Targets are required when return_logits=False"
            )
        
        if kv_cache is not None:

            if self.training or torch.is_grad_enabled():
                raise RuntimeError(
                    "KV cache requires inference mode"
                )

            if targets is not None:
                raise ValueError(
                    "KV cache is inference-only"
                )

            if batch_size != kv_cache.batch_size:
                raise ValueError("Cache batch size mismatch")

            if len(self.blocks) != kv_cache.n_layers:
                raise ValueError("Cache layer count mismatch")

            position_offset = kv_cache.seq_len

            if position_offset + seq_len > kv_cache.max_seq_len:
                raise ValueError("Cache capacity exceeded")

        if position_offset + seq_len > self.config.max_seq_len:
            raise ValueError("Context length exceeded")

        if targets is not None:

            if targets.shape != input_ids.shape:
                raise ValueError("Targets must match input shape")

            if last_token_only:
                raise ValueError(
                    "last_token_only is for inference"
                )

        x = self.embedding(input_ids)

        use_checkpointing = (
            self.activation_checkpointing
            and self.training
            and torch.is_grad_enabled()
            and kv_cache is None
        )

        for layer_idx, block in enumerate(self.blocks):

            if use_checkpointing:

                x = checkpoint(
                    block,
                    x,
                    self.rope,
                    position_offset=position_offset,
                    use_reentrant=False,
                    preserve_rng_state=(
                        self.config.dropout > 0.0
                    )
                )

            else:

                x = block(
                    x,
                    self.rope,
                    position_offset=position_offset,
                    kv_cache=kv_cache,
                    layer_idx=layer_idx
                )

        
        x = self.final_norm(x)

        if last_token_only:
            x = x[:, -1:, :]

        # V2: Memory-efficient loss-only path
        if not return_logits:
            loss = chunked_linear_cross_entropy(
                hidden_states=x,
                weight=self.lm_head.weight,
                targets=targets,
                chunk_size=loss_chunk_size,
                ignore_index=-100,
            )

            return None, loss

        # V1: Standard full vocabulary projection
        logits = self.lm_head(x)

        loss = None

        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(
                    -1, self.config.vocab_size
                ).float(),
                targets.reshape(-1),
                ignore_index=-100,
            )

        return logits, loss


    def count_parameters(self):

        return sum(
            p.numel()
            for p in self.parameters()
            if p.requires_grad
        )