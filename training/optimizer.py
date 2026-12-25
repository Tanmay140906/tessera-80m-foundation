
import torch


def create_optimizer(model, config, device):

    decay = []
    no_decay = []

    for name, parameter in model.named_parameters():

        if not parameter.requires_grad:
            continue

        if parameter.ndim >= 2:
            decay.append(parameter)
        else:
            no_decay.append(parameter)

    groups = [
        {
            "params": decay,
            "weight_decay": config.weight_decay,
        },
        {
            "params": no_decay,
            "weight_decay": 0.0,
        },
    ]

    kwargs = {
        "lr": config.learning_rate,
        "betas": (config.beta1, config.beta2),
        "eps": config.adam_eps,
    }

    use_fused = device.type == "cuda"

    try:

        optimizer = torch.optim.AdamW(
            groups,
            fused=use_fused,
            **kwargs,
        )

    except (RuntimeError, TypeError, ValueError):

        use_fused = False

        optimizer = torch.optim.AdamW(
            groups,
            fused=False,
            **kwargs,
        )

    print(
        "Decay parameters: "
        f"{sum(p.numel() for p in decay):,}"
    )

    print(
        "No-decay parameters: "
        f"{sum(p.numel() for p in no_decay):,}"
    )

    print(f"Fused AdamW: {use_fused}")

    return optimizer
