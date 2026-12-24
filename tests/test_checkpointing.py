from dataclasses import replace

import torch

from model.config import ModelConfig
from model.transformer import TesseraLM


def test_checkpointing():

    torch.manual_seed(42)

    config = replace(
        ModelConfig(),
        n_layers=2,
        d_model=128,
        n_heads=4,
        n_kv_heads=2,
        d_ff=256
    )

    model = TesseraLM(config)
    model.train()

    tokens = torch.randint(
        0,
        config.vocab_size,
        (1, 17)
    )

    inputs = tokens[:, :-1]
    targets = tokens[:, 1:]

    # 1. Standard forward and backward

    model.set_activation_checkpointing(False)

    model.zero_grad(set_to_none=True)

    logits, loss = model(inputs, targets)

    loss.backward()

    reference_logits = logits.detach().clone()
    reference_loss = loss.detach().clone()

    reference_grads = {
        name: param.grad.detach().clone()
        for name, param in model.named_parameters()
        if param.grad is not None
    }

    del logits, loss

    print("[PASS] Standard forward/backward")

    # 2. Checkpointed forward and backward

    model.set_activation_checkpointing(True)

    model.zero_grad(set_to_none=True)

    logits, loss = model(inputs, targets)

    loss.backward()

    assert torch.isfinite(loss)

    print("[PASS] Checkpointed forward/backward")

    # 3. Forward equivalence

    torch.testing.assert_close(
        logits.detach(),
        reference_logits,
        atol=1e-6,
        rtol=1e-5
    )

    print("[PASS] Forward equivalence")

    # 4. Loss equivalence

    torch.testing.assert_close(
        loss.detach(),
        reference_loss,
        atol=1e-6,
        rtol=1e-5
    )

    print("[PASS] Loss equivalence")

    # 5. Gradient equivalence

    max_grad_difference = 0.0

    for name, param in model.named_parameters():

        assert param.grad is not None
        assert torch.isfinite(param.grad).all()

        torch.testing.assert_close(
            param.grad,
            reference_grads[name],
            atol=1e-6,
            rtol=1e-4
        )

        difference = (
            param.grad - reference_grads[name]
        ).abs().max().item()

        max_grad_difference = max(
            max_grad_difference,
            difference
        )

    print("[PASS] Gradient equivalence")

    # 6. Evaluation compatibility

    model.eval()

    with torch.inference_mode():

        model.set_activation_checkpointing(True)
        enabled_logits, _ = model(inputs)

        model.set_activation_checkpointing(False)
        disabled_logits, _ = model(inputs)

        torch.testing.assert_close(
            enabled_logits,
            disabled_logits,
            atol=1e-6,
            rtol=1e-5
        )

    print("[PASS] Evaluation compatibility")

    print("\n--- Activation Checkpointing Summary ---")

    print(f"Reference loss: {reference_loss.item():.8f}")
    print(f"Checkpointed loss: {loss.item():.8f}")

    print(
        f"Maximum gradient difference: "
        f"{max_grad_difference:.8e}"
    )

    print("Tests passed: 6/6")


if __name__ == "__main__":
    test_checkpointing()