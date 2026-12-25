
from dataclasses import replace

import torch

from model.config import ModelConfig
from model.transformer import TesseraLM

from training.device import (
    detect_device,
    select_gqa_mode,
)


def main():

    if not torch.cuda.is_available():

        print("[SKIP] CUDA unavailable")

        return

    device = detect_device()

    config = replace(
        ModelConfig(),
        vocab_size=512,
        max_seq_len=64,
        d_model=128,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=256,
        pad_token_id=509,
        bos_token_id=510,
        eos_token_id=511,
    )

    model = TesseraLM(config).to(
        device.device
    )

    model.set_gqa_mode(
        select_gqa_mode(config, device)
    )

    inputs = torch.randint(
        0,
        config.vocab_size,
        (2, 32),
        device=device.device,
    )

    targets = torch.randint_like(
        inputs,
        high=config.vocab_size,
    )

    gradients = []

    losses = []

    for optimized in (False, True):

        model.zero_grad(set_to_none=True)

        with device.autocast_context():

            _, loss = model(
                inputs,
                targets=targets,
                return_logits=not optimized,
                loss_chunk_size=16,
            )

        loss.backward()

        losses.append(loss.detach())

        gradients.append({
            name: parameter.grad.detach().clone()
            for name, parameter
            in model.named_parameters()
        })

        assert torch.isfinite(loss)

        for parameter in model.parameters():

            assert torch.isfinite(
                parameter.grad
            ).all()

    torch.testing.assert_close(
        losses[0],
        losses[1],
        atol=0.02,
        rtol=0.01,
    )

    print("[PASS] Mixed precision loss")

    for name in gradients[0]:

        torch.testing.assert_close(
            gradients[0][name],
            gradients[1][name],
            atol=0.005,
            rtol=0.05,
        )

    print("[PASS] Mixed precision gradients")

    model.set_activation_checkpointing(True)

    model.zero_grad(set_to_none=True)

    with device.autocast_context():

        _, loss = model(
            inputs,
            targets=targets,
            return_logits=False,
            loss_chunk_size=16,
        )

    loss.backward()

    assert torch.isfinite(loss)

    for parameter in model.parameters():

        assert torch.isfinite(
            parameter.grad
        ).all()

    print("[PASS] GPU activation checkpointing")

    print("GPU tests passed: 3/3")


if __name__ == "__main__":
    main()
