import torch
import torch.nn as nn

from .config import TrainingConfig


def create_optimizer(
    model: nn.Module,
    config: TrainingConfig,
    device: torch.device
) -> torch.optim.AdamW:

    decay_params = []
    no_decay_params = []

    for name, param in model.named_parameters():

        if not param.requires_grad:
            continue

        if param.ndim >= 2:
            decay_params.append(param)

        else:
            no_decay_params.append(param)

    param_groups = [
        {
            "params": decay_params,
            "weight_decay": config.weight_decay
        },
        {
            "params": no_decay_params,
            "weight_decay": 0.0
        }
    ]

    use_fused = device.type == "cuda"

    optimizer = torch.optim.AdamW(
        param_groups,
        lr=config.learning_rate,
        betas=(
            config.beta1,
            config.beta2
        ),
        eps=config.adam_eps,
        fused=use_fused
    )

    decay_count = sum(
        p.numel() for p in decay_params
    )

    no_decay_count = sum(
        p.numel() for p in no_decay_params
    )

    print(f"Decay parameters: {decay_count:,}")
    print(f"No-decay parameters: {no_decay_count:,}")
    print(f"Fused AdamW: {use_fused}")

    return optimizer