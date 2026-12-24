import torch
import torch.nn.functional as F

from model.config import ModelConfig
from model.transformer import TesseraLM


def test_transformer():

    torch.manual_seed(42)

    config = ModelConfig()

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    model = TesseraLM(config).to(device)

    print(f"Device: {device}")
    print(f"PyTorch: {torch.__version__}")
    print()

    # 1. Exact parameter count
    actual = model.count_parameters()
    expected = config.num_parameters

    assert actual == expected, (
        f"Expected {expected:,}, got {actual:,}"
    )

    print(f"[PASS] Parameters: {actual:,}")

    # 2. Transformer depth
    assert len(model.blocks) == config.n_layers
    print("[PASS] Transformer depth")

    # 3. Weight tying
    assert (
        model.embedding.weight
        is model.lm_head.weight
    )

    print("[PASS] Weight tying")

    # Prepare synthetic token sequence
    tokens = torch.randint(
        0,
        config.vocab_size,
        (1, 17),
        device=device
    )

    input_ids = tokens[:, :-1]
    targets = tokens[:, 1:]

    # 4. Forward pass
    model.train()

    logits, loss = model(
        input_ids,
        targets
    )

    assert logits.shape == (
        1, 16, config.vocab_size
    )

    assert torch.isfinite(logits).all()

    print("[PASS] Forward pass")
    print(f"       Logits: {tuple(logits.shape)}")

    # 5. Cross-entropy loss
    assert loss is not None
    assert torch.isfinite(loss)
    assert loss.item() > 0

    reference_loss = F.cross_entropy(
        logits.reshape(-1, config.vocab_size),
        targets.reshape(-1)
    )

    torch.testing.assert_close(
        loss,
        reference_loss
    )

    print(f"[PASS] Loss: {loss.item():.6f}")

    # 6. Full backward pass
    loss.backward()

    for name, param in model.named_parameters():

        assert param.grad is not None, (
            f"Missing gradient: {name}"
        )

        assert torch.isfinite(param.grad).all(), (
            f"Invalid gradient: {name}"
        )

    print("[PASS] Full backward propagation")

    model.zero_grad(set_to_none=True)

    del logits, loss, reference_loss

    # 7. End-to-end causal masking
    model.eval()

    with torch.no_grad():

        original, _ = model(input_ids)

        modified = input_ids.clone()

        modified[:, 8:] = torch.randint(
            0,
            config.vocab_size,
            modified[:, 8:].shape,
            device=device
        )

        changed, _ = model(modified)

        torch.testing.assert_close(
            original[:, :8],
            changed[:, :8],
            atol=1e-5,
            rtol=1e-4
        )

        print("[PASS] End-to-end causal masking")

        # 8. Last-token-only inference
        last_logits, _ = model(
            input_ids,
            last_token_only=True
        )

        assert last_logits.shape == (
            1, 1, config.vocab_size
        )

        torch.testing.assert_close(
            last_logits,
            original[:, -1:, :],
            atol=1e-5,
            rtol=1e-4
        )

        print("[PASS] Last-token inference")

    # 9. Context length validation
    invalid_input = torch.zeros(
        1,
        config.max_seq_len + 1,
        dtype=torch.long,
        device=device
    )

    try:

        model(invalid_input)

    except ValueError:

        print("[PASS] Context length validation")

    else:

        raise AssertionError(
            "Context limit was not enforced"
        )

    print("\n--- Tessera-LM Test Summary ---")
    print(f"Parameters: {actual:,}")
    print(f"Transformer blocks: {len(model.blocks)}")
    print(f"Hidden dimension: {config.d_model}")
    print(f"Vocabulary: {config.vocab_size:,}")
    print("Tests passed: 9/9")


if __name__ == "__main__":
    test_transformer()