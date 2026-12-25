
import torch
import torch.nn.functional as F

from torch import Tensor
from torch.utils.checkpoint import checkpoint


def _linear_cross_entropy_sum(
    hidden_states: Tensor,
    weight: Tensor,
    targets: Tensor,
    ignore_index: int,
) -> Tensor:
    logits = F.linear(hidden_states, weight)

    return F.cross_entropy(
        logits.float(),
        targets,
        reduction="sum",
        ignore_index=ignore_index,
    )


def chunked_linear_cross_entropy(
    hidden_states: Tensor,
    weight: Tensor,
    targets: Tensor,
    chunk_size: int = 256,
    ignore_index: int = -100,
) -> Tensor:
    """
    Memory-efficient linear projection and cross-entropy.

    hidden_states: [..., hidden_dim]
    weight:        [vocab_size, hidden_dim]
    targets:       [...]

    Returns mean cross-entropy over valid target tokens.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if hidden_states.shape[:-1] != targets.shape:
        raise ValueError("Hidden states and targets shape mismatch")

    if weight.ndim != 2:
        raise ValueError("Weight must be two-dimensional")

    if hidden_states.shape[-1] != weight.shape[-1]:
        raise ValueError("Hidden dimension mismatch")

    hidden_dim = hidden_states.shape[-1]

    hidden_states = hidden_states.reshape(-1, hidden_dim)
    targets = targets.reshape(-1)

    total_loss = torch.zeros(
        (),
        device=hidden_states.device,
        dtype=torch.float32,
    )

    valid_tokens = (targets != ignore_index).sum()

    use_checkpointing = (
        torch.is_grad_enabled()
        and (
            hidden_states.requires_grad
            or weight.requires_grad
        )
    )

    for start in range(0, targets.numel(), chunk_size):
        end = start + chunk_size

        hidden_chunk = hidden_states[start:end]
        target_chunk = targets[start:end]

        if use_checkpointing:
            chunk_loss = checkpoint(
                _linear_cross_entropy_sum,
                hidden_chunk,
                weight,
                target_chunk,
                ignore_index,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        else:
            chunk_loss = _linear_cross_entropy_sum(
                hidden_chunk,
                weight,
                target_chunk,
                ignore_index,
            )

        total_loss = total_loss + chunk_loss

    return total_loss / valid_tokens
