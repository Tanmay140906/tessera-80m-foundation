import math

import torch
import torch.nn as nn

from training.config import TrainingConfig
from training.device import detect_device, print_device_info
from training.optimizer import create_optimizer
from training.scheduler import CosineLRScheduler


def test_training_components():

    torch.manual_seed(42)

    config = TrainingConfig()
    hardware = detect_device()
    device = hardware.device

    print_device_info(hardware)

    print("\n--- Training Configuration ---")
    print(f"Sequence length: {config.seq_len}")
    print(f"Tokens per step: {config.tokens_per_step:,}")
    print(f"Total steps: {config.total_steps:,}")
    print(f"Warmup steps: {config.warmup_steps:,}")

    model = nn.Sequential(
        nn.Linear(32, 64, bias=False),
        nn.LayerNorm(64),
        nn.Linear(64, 32, bias=False)
    ).to(device)

    optimizer = create_optimizer(
        model,
        config,
        device
    )

    scheduler = CosineLRScheduler(
        optimizer,
        config
    )

    print("\n--- Running Tests ---")

    # 1. Parameter grouping

    grouped = [
        p
        for group in optimizer.param_groups
        for p in group["params"]
    ]

    assert len(grouped) == len(
        set(id(p) for p in grouped)
    )

    assert sum(p.numel() for p in grouped) == sum(
        p.numel() for p in model.parameters()
    )

    for group in optimizer.param_groups:

        for param in group["params"]:

            expected_decay = (
                config.weight_decay
                if param.ndim >= 2
                else 0.0
            )

            assert group["weight_decay"] == expected_decay

    print("[PASS] Optimizer parameter grouping")

    # 2. Initial learning rate

    assert math.isclose(
        scheduler.get_lr(0),
        config.learning_rate / config.warmup_steps
    )

    print("[PASS] Initial learning rate")

    # 3. Warmup endpoint

    assert math.isclose(
        scheduler.get_lr(config.warmup_steps - 1),
        config.learning_rate
    )

    print("[PASS] Warmup endpoint")

    # 4. Final learning rate

    assert math.isclose(
        scheduler.get_lr(config.total_steps - 1),
        config.min_learning_rate
    )

    print("[PASS] Final learning rate")

    # 5. Monotonic cosine decay

    rates = [
        scheduler.get_lr(step)
        for step in range(
            config.warmup_steps - 1,
            config.total_steps
        )
    ]

    assert all(
        a >= b
        for a, b in zip(rates, rates[1:])
    )

    print("[PASS] Cosine decay")

    # 6. Learning rate clamp

    assert scheduler.get_lr(
        config.total_steps + 100
    ) == config.min_learning_rate

    print("[PASS] Learning rate clamp")

    # 7. Optimizer learning rate update

    lr = scheduler.step(0)

    assert all(
        group["lr"] == lr
        for group in optimizer.param_groups
    )

    print("[PASS] Optimizer LR update")

    # 8. Actual optimizer update

    x = torch.randn(4, 32, device=device)

    before = model[0].weight.detach().clone()

    optimizer.zero_grad(set_to_none=True)

    loss = model(x).square().mean()

    assert torch.isfinite(loss)

    loss.backward()

    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        config.max_grad_norm
    )

    assert torch.isfinite(grad_norm)

    optimizer.step()

    assert not torch.equal(
        before,
        model[0].weight
    )

    print("[PASS] AdamW parameter update")

    # 9. Hardware configuration

    if device.type == "cpu":

        assert hardware.dtype == torch.float32
        assert not hardware.use_amp
        assert not hardware.use_grad_scaler

    else:

        assert hardware.use_amp

        assert hardware.dtype in (
            torch.float16,
            torch.bfloat16
        )

        assert hardware.use_grad_scaler == (
            hardware.dtype == torch.float16
        )

    print("[PASS] Hardware detection")

    print("\n--- Training Components Test Summary ---")
    print(f"Initial LR: {scheduler.get_lr(0):.8e}")
    print(f"Peak LR: {config.learning_rate:.8e}")
    print(f"Final LR: {config.min_learning_rate:.8e}")
    print(f"Gradient norm: {grad_norm.item():.6f}")
    print("Tests passed: 9/9")


if __name__ == "__main__":
    test_training_components()