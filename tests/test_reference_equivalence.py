from dataclasses import replace

import torch

from model.config import ModelConfig
from model.transformer import TesseraLM

from model.reference.transformer import ReferenceTesseraLM

from model.reference.weight_transfer import (
    optimized_to_reference,
    reference_to_optimized
)


def test_reference_equivalence():

    torch.manual_seed(42)

    base_config = ModelConfig()

    # Smaller model for CPU correctness tests
    config = replace(
        base_config,
        d_model=128,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=256
    )

    optimized = TesseraLM(config)
    reference = ReferenceTesseraLM(config)

    optimized_to_reference(
        optimized,
        reference
    )

    # 1. Parameter count equivalence

    assert (
        optimized.count_parameters()
        == reference.count_parameters()
        == config.num_parameters
    )

    print("[PASS] Parameter count equivalence")

    # 2. Weight tying

    assert (
        reference.embedding.weight
        is reference.lm_head.weight
    )

    print("[PASS] Reference weight tying")

    # 3. Exact projection weight transfer

    for opt_block, ref_block in zip(
        optimized.blocks,
        reference.blocks
    ):

        qkv = torch.cat([
            ref_block.attention.q_proj.weight,
            ref_block.attention.k_proj.weight,
            ref_block.attention.v_proj.weight
        ], dim=0)

        assert torch.equal(
            qkv,
            opt_block.attention.qkv_proj.weight
        )

        gate_up = torch.cat([
            ref_block.ffn.gate_proj.weight,
            ref_block.ffn.up_proj.weight
        ], dim=0)

        assert torch.equal(
            gate_up,
            opt_block.ffn.gate_up_proj.weight
        )

    print("[PASS] Exact projection weight transfer")

    # Shared inputs and targets

    tokens = torch.randint(
        0,
        config.vocab_size,
        (2, 33)
    )

    inputs = tokens[:, :-1]
    targets = tokens[:, 1:]

    optimized.train()
    reference.train()

    opt_logits, opt_loss = optimized(
        inputs,
        targets
    )

    ref_logits, ref_loss = reference(
        inputs,
        targets
    )

    # 4. Forward equivalence

    torch.testing.assert_close(
        opt_logits,
        ref_logits,
        atol=1e-5,
        rtol=1e-4
    )

    max_logit_difference = (
        opt_logits - ref_logits
    ).detach().abs().max().item()

    print("[PASS] Forward equivalence")

    # 5. Loss equivalence

    torch.testing.assert_close(
        opt_loss,
        ref_loss,
        atol=1e-6,
        rtol=1e-5
    )

    print("[PASS] Loss equivalence")

    # 6. Backward equivalence

    optimized.zero_grad(set_to_none=True)
    reference.zero_grad(set_to_none=True)

    opt_loss.backward()
    ref_loss.backward()

    opt_params = dict(
        optimized.named_parameters()
    )

    ref_params = dict(
        reference.named_parameters()
    )

    max_grad_difference = 0.0

    for name, opt_param in opt_params.items():

        assert opt_param.grad is not None

        if ".qkv_proj." in name:

            ref_grad = torch.cat([
                ref_params[
                    name.replace(
                        "qkv_proj", projection
                    )
                ].grad

                for projection in (
                    "q_proj",
                    "k_proj",
                    "v_proj"
                )
            ], dim=0)

        elif ".gate_up_proj." in name:

            ref_grad = torch.cat([
                ref_params[
                    name.replace(
                        "gate_up_proj", projection
                    )
                ].grad

                for projection in (
                    "gate_proj",
                    "up_proj"
                )
            ], dim=0)

        else:

            ref_grad = ref_params[name].grad

        assert torch.isfinite(
            opt_param.grad
        ).all()

        assert torch.isfinite(
            ref_grad
        ).all()

        torch.testing.assert_close(
            opt_param.grad,
            ref_grad,
            atol=1e-6,
            rtol=1e-4,
            msg=f"Gradient mismatch: {name}"
        )

        difference = (
            opt_param.grad - ref_grad
        ).abs().max().item()

        max_grad_difference = max(
            max_grad_difference,
            difference
        )

    print("[PASS] Backward equivalence")

    # 7. Reference causal masking

    reference.eval()
    optimized.eval()

    modified_inputs = inputs.clone()

    modified_inputs[:, 16:] = (
        modified_inputs[:, 16:] + 1
    ) % config.vocab_size

    with torch.inference_mode():

        original, _ = reference(inputs)

        modified, _ = reference(
            modified_inputs
        )

        torch.testing.assert_close(
            original[:, :16],
            modified[:, :16],
            atol=1e-5,
            rtol=1e-4
        )

    print("[PASS] Reference causal masking")

    # 8. Last-token inference equivalence

    with torch.inference_mode():

        opt_last, _ = optimized(
            inputs,
            last_token_only=True
        )

        ref_last, _ = reference(
            inputs,
            last_token_only=True
        )

        torch.testing.assert_close(
            opt_last,
            ref_last,
            atol=1e-5,
            rtol=1e-4
        )

    print("[PASS] Inference equivalence")

    # 9. Round-trip weight transfer

    restored = TesseraLM(config)

    reference_to_optimized(
        reference,
        restored
    )

    restored_state = restored.state_dict()

    for name, value in optimized.state_dict().items():

        assert torch.equal(
            value,
            restored_state[name]
        ), f"Round-trip mismatch: {name}"

    print("[PASS] Round-trip weight transfer")

    # 10. Full-scale parameter count
    # Meta device avoids allocating real model storage

    with torch.device("meta"):

        full_reference = ReferenceTesseraLM(
            base_config
        )

        full_optimized = TesseraLM(
            base_config
        )

    assert (
        full_reference.count_parameters()
        == full_optimized.count_parameters()
        == base_config.num_parameters
    )

    print("[PASS] Full-scale parameter count")

    print("\n--- Reference Equivalence Summary ---")

    print(
        f"Full model parameters: "
        f"{base_config.num_parameters:,}"
    )

    print(
        f"Reference loss: "
        f"{ref_loss.item():.8f}"
    )

    print(
        f"Optimized loss: "
        f"{opt_loss.item():.8f}"
    )

    print(
        f"Maximum logit difference: "
        f"{max_logit_difference:.8e}"
    )

    print(
        f"Maximum gradient difference: "
        f"{max_grad_difference:.8e}"
    )

    print("Tests passed: 10/10")


if __name__ == "__main__":
    test_reference_equivalence()