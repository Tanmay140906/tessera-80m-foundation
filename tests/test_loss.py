
import torch
import torch.nn.functional as F

from dataclasses import replace

from model.config import ModelConfig
from model.loss import chunked_linear_cross_entropy
from model.transformer import TesseraLM


ATOL = 1e-6
RTOL = 1e-5


def assert_close(actual, expected):
    torch.testing.assert_close(
        actual,
        expected,
        atol=ATOL,
        rtol=RTOL,
    )


def compare_loss_and_gradients(
    chunk_size,
    ignored_targets=False,
):
    torch.manual_seed(42)

    hidden = torch.randn(2, 13, 64)
    weight = torch.randn(257, 64) * 0.02

    targets = torch.randint(0, 257, (2, 13))

    if ignored_targets:
        targets[0, :4] = -100
        targets[1, -3:] = -100

    hidden_v1 = hidden.clone().requires_grad_(True)
    weight_v1 = weight.clone().requires_grad_(True)

    hidden_v2 = hidden.clone().requires_grad_(True)
    weight_v2 = weight.clone().requires_grad_(True)

    # V1: Full vocabulary projection
    logits = F.linear(hidden_v1, weight_v1)

    loss_v1 = F.cross_entropy(
        logits.reshape(-1, 257).float(),
        targets.reshape(-1),
        ignore_index=-100,
    )

    loss_v1.backward()

    # V2: Chunked vocabulary projection
    loss_v2 = chunked_linear_cross_entropy(
        hidden_v2,
        weight_v2,
        targets,
        chunk_size=chunk_size,
    )

    loss_v2.backward()

    assert_close(loss_v2, loss_v1)

    assert_close(
        hidden_v2.grad,
        hidden_v1.grad,
    )

    assert_close(
        weight_v2.grad,
        weight_v1.grad,
    )

    return {
        "loss_difference": abs(
            loss_v1.item() - loss_v2.item()
        ),
        "hidden_gradient_difference": (
            hidden_v1.grad - hidden_v2.grad
        ).abs().max().item(),
        "weight_gradient_difference": (
            weight_v1.grad - weight_v2.grad
        ).abs().max().item(),
    }


def test_standard_chunks():
    compare_loss_and_gradients(chunk_size=13)


def test_uneven_chunks():
    compare_loss_and_gradients(chunk_size=7)


def test_single_token_chunks():
    compare_loss_and_gradients(chunk_size=1)


def test_oversized_chunk():
    compare_loss_and_gradients(chunk_size=128)


def test_ignored_targets():
    compare_loss_and_gradients(
        chunk_size=7,
        ignored_targets=True,
    )


def test_fully_ignored_chunk():
    torch.manual_seed(42)

    hidden = torch.randn(
        8, 64, requires_grad=True
    )

    weight = torch.randn(
        257, 64, requires_grad=True
    )

    targets = torch.randint(0, 257, (8,))
    targets[:4] = -100

    expected = F.cross_entropy(
        F.linear(hidden, weight).float(),
        targets,
        ignore_index=-100,
    )

    actual = chunked_linear_cross_entropy(
        hidden,
        weight,
        targets,
        chunk_size=4,
    )

    assert_close(actual, expected)

    actual.backward()

    assert torch.isfinite(hidden.grad).all()
    assert torch.isfinite(weight.grad).all()

    assert torch.count_nonzero(
        hidden.grad[:4]
    ).item() == 0


def test_all_ignored_targets():
    hidden = torch.randn(8, 64)
    weight = torch.randn(257, 64)

    targets = torch.full(
        (8,), -100, dtype=torch.long
    )

    expected = F.cross_entropy(
        F.linear(hidden, weight),
        targets,
        ignore_index=-100,
    )

    actual = chunked_linear_cross_entropy(
        hidden,
        weight,
        targets,
        chunk_size=4,
    )

    assert torch.isnan(expected)
    assert torch.isnan(actual)


def test_no_grad_evaluation():
    torch.manual_seed(42)

    hidden = torch.randn(2, 13, 64)
    weight = torch.randn(257, 64)
    targets = torch.randint(0, 257, (2, 13))

    with torch.inference_mode():
        expected = F.cross_entropy(
            F.linear(hidden, weight).reshape(-1, 257),
            targets.reshape(-1),
        )

        actual = chunked_linear_cross_entropy(
            hidden,
            weight,
            targets,
            chunk_size=7,
        )

    assert_close(actual, expected)
    assert not actual.requires_grad


def test_invalid_chunk_size():
    hidden = torch.randn(8, 64)
    weight = torch.randn(257, 64)
    targets = torch.randint(0, 257, (8,))

    try:
        chunked_linear_cross_entropy(
            hidden,
            weight,
            targets,
            chunk_size=0,
        )
    except ValueError:
        return

    raise AssertionError(
        "Invalid chunk size was accepted"
    )


def test_invalid_target_shape():
    hidden = torch.randn(2, 8, 64)
    weight = torch.randn(257, 64)
    targets = torch.randint(0, 257, (2, 7))

    try:
        chunked_linear_cross_entropy(
            hidden,
            weight,
            targets,
        )
    except ValueError:
        return

    raise AssertionError(
        "Invalid target shape was accepted"
    )


def compare_full_model(tie_embeddings=True):
    torch.manual_seed(42)

    # Smaller model for fast CPU equivalence testing
    config = replace(
        ModelConfig(),
        vocab_size=512,
        max_seq_len=64,
        d_model=128,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=256,
        tie_embeddings=tie_embeddings,
        pad_token_id=509,
        bos_token_id=510,
        eos_token_id=511,
    )

    model_v1 = TesseraLM(config)
    model_v2 = TesseraLM(config)

    model_v2.load_state_dict(
        model_v1.state_dict()
    )

    model_v1.train()
    model_v2.train()

    input_ids = torch.randint(
        0, config.vocab_size, (2, 16)
    )

    targets = torch.randint(
        0, config.vocab_size, (2, 16)
    )

    targets[0, -2:] = -100

    # V1
    logits_v1, loss_v1 = model_v1(
        input_ids,
        targets=targets,
    )

    loss_v1.backward()

    # V2
    logits_v2, loss_v2 = model_v2(
        input_ids,
        targets=targets,
        return_logits=False,
        loss_chunk_size=7,
    )

    loss_v2.backward()

    assert logits_v1 is not None
    assert logits_v2 is None

    assert_close(loss_v2, loss_v1)

    params_v1 = dict(model_v1.named_parameters())
    params_v2 = dict(model_v2.named_parameters())

    assert params_v1.keys() == params_v2.keys()

    max_gradient_difference = 0.0

    for name, param_v1 in params_v1.items():
        param_v2 = params_v2[name]

        assert param_v1.grad is not None, name
        assert param_v2.grad is not None, name

        assert torch.isfinite(param_v2.grad).all(), name

        torch.testing.assert_close(
            param_v2.grad,
            param_v1.grad,
            atol=ATOL,
            rtol=RTOL,
            msg=f"Gradient mismatch: {name}",
        )

        difference = (
            param_v1.grad - param_v2.grad
        ).abs().max().item()

        max_gradient_difference = max(
            max_gradient_difference,
            difference,
        )

    if tie_embeddings:
        assert (
            model_v2.embedding.weight
            is model_v2.lm_head.weight
        )

    print(f"       V1 loss: {loss_v1.item():.8f}")
    print(f"       V2 loss: {loss_v2.item():.8f}")

    print(
        "       Maximum gradient difference: "
        f"{max_gradient_difference:.8e}"
    )


def test_full_model_tied():
    compare_full_model(tie_embeddings=True)


def test_full_model_untied():
    compare_full_model(tie_embeddings=False)


def test_full_scale_model():
    torch.manual_seed(42)

    config = ModelConfig()
    model = TesseraLM(config)

    input_ids = torch.randint(
        0, config.vocab_size, (1, 16)
    )

    targets = torch.randint(
        0, config.vocab_size, (1, 16)
    )

    # V1
    _, loss_v1 = model(
        input_ids,
        targets=targets,
    )

    loss_v1.backward()

    reference_gradients = {
        name: param.grad.detach().clone()
        for name, param in model.named_parameters()
    }

    reference_loss = loss_v1.detach().clone()

    del loss_v1, _

    model.zero_grad(set_to_none=True)

    # V2
    logits, loss_v2 = model(
        input_ids,
        targets=targets,
        return_logits=False,
        loss_chunk_size=7,
    )

    loss_v2.backward()

    assert logits is None
    assert_close(loss_v2, reference_loss)

    max_gradient_difference = 0.0

    for name, param in model.named_parameters():
        expected = reference_gradients[name]

        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name

        torch.testing.assert_close(
            param.grad,
            expected,
            atol=ATOL,
            rtol=RTOL,
            msg=f"Gradient mismatch: {name}",
        )

        difference = (
            param.grad - expected
        ).abs().max().item()

        max_gradient_difference = max(
            max_gradient_difference,
            difference,
        )

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    assert parameters == config.num_parameters

    print(f"       Parameters: {parameters:,}")
    print(f"       V1 loss: {reference_loss.item():.8f}")
    print(f"       V2 loss: {loss_v2.item():.8f}")

    print(
        "       Maximum gradient difference: "
        f"{max_gradient_difference:.8e}"
    )


def main():
    tests = [
        ("Standard chunks", test_standard_chunks),
        ("Uneven chunks", test_uneven_chunks),
        ("Single-token chunks", test_single_token_chunks),
        ("Oversized chunk", test_oversized_chunk),
        ("Ignored targets", test_ignored_targets),
        ("Fully ignored chunk", test_fully_ignored_chunk),
        ("All targets ignored", test_all_ignored_targets),
        ("No-grad evaluation", test_no_grad_evaluation),
        ("Invalid chunk size", test_invalid_chunk_size),
        ("Invalid target shape", test_invalid_target_shape),
        ("Tied model equivalence", test_full_model_tied),
        ("Untied model equivalence", test_full_model_untied),
        ("Full-scale model equivalence", test_full_scale_model),
    ]

    passed = 0

    print("--- V2 Loss Equivalence Tests ---")
    print(f"PyTorch: {torch.__version__}")
    print(f"CPU threads: {torch.get_num_threads()}")
    print(f"Absolute tolerance: {ATOL}")
    print(f"Relative tolerance: {RTOL}\n")

    for name, test in tests:
        test()
        passed += 1
        print(f"[PASS] {name}")

    print("\n--- V2 Loss Test Summary ---")
    print(f"Tests passed: {passed}/{len(tests)}")


if __name__ == "__main__":
    main()
