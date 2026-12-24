import torch

from model.config import ModelConfig


class KVCache:

    def __init__(
        self,
        config: ModelConfig,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        max_seq_len: int | None = None
    ):

        self.max_seq_len = (
            config.max_seq_len
            if max_seq_len is None
            else max_seq_len
        )

        if not 0 < self.max_seq_len <= config.max_seq_len:
            raise ValueError("Invalid cache capacity")

        if batch_size <= 0:
            raise ValueError("Invalid batch size")

        self.batch_size = batch_size
        self.n_layers = config.n_layers

        shape = (
            config.n_layers,
            batch_size,
            config.n_kv_heads,
            self.max_seq_len,
            config.head_dim
        )

        self.keys = torch.empty(
            shape,
            device=device,
            dtype=dtype
        )

        self.values = torch.empty(
            shape,
            device=device,
            dtype=dtype
        )

        self.lengths = [0] * config.n_layers

    @property
    def seq_len(self):

        if len(set(self.lengths)) != 1:
            raise RuntimeError(
                "Cache layers have inconsistent lengths"
            )

        return self.lengths[0]

    @torch.no_grad()
    def update(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        position: int
    ):

        if not 0 <= layer_idx < self.n_layers:
            raise IndexError("Invalid layer index")

        if k.ndim != 4 or k.shape != v.shape:
            raise ValueError("Invalid K/V dimensions")

        expected = self.keys[layer_idx]

        if (
            k.shape[:2] != expected.shape[:2]
            or k.shape[-1] != expected.shape[-1]
        ):
            raise ValueError("Cache shape mismatch")

        if k.dtype != expected.dtype or v.dtype != expected.dtype:
            raise ValueError("Cache dtype mismatch")

        if k.device != expected.device or v.device != expected.device:
            raise ValueError("Cache device mismatch")

        if position != self.lengths[layer_idx]:
            raise ValueError("Non-contiguous cache update")

        end = position + k.size(-2)

        if end > self.max_seq_len:
            raise ValueError("KV cache capacity exceeded")

        # In-place writes; no concatenation
        self.keys[
            layer_idx, :, :, position:end, :
        ].copy_(k)

        self.values[
            layer_idx, :, :, position:end, :
        ].copy_(v)

        self.lengths[layer_idx] = end

        return (
            self.keys[layer_idx, :, :, :end, :],
            self.values[layer_idx, :, :, :end, :]
        )

    def reset(self):

        # Existing memory can be reused
        self.lengths = [0] * self.n_layers

    def memory_bytes(self):

        return (
            self.keys.numel() * self.keys.element_size()
            + self.values.numel() * self.values.element_size()
        )