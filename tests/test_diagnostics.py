
import math

import torch

from dataclasses import replace

from model.config import ModelConfig
from model.transformer import TesseraLM

from training.diagnostics import (
    TrainingDiagnostics,
    tensor_statistics,
)


def create_model():

    torch.manual_seed(42)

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

    return TesseraLM(config)


def create_batch(model):

    input_ids = torch.randint(
        0,
        model.config.vocab_size,
        (2, 16),
    )

    targets = torch.randint(
        0,
        model.config.vocab_size,
        (2, 16),
    )

    return input_ids, targets


def run_backward(model):

    input_ids, targets = create_batch(model)

    _, loss = model(
        input_ids,
        targets=targets,
        return_logits=False,
        loss_chunk_size=7,
    )

    loss.backward()

    return loss


def test_tensor_statistics():

    tensor = torch.tensor([
        3.0, 4.0, 0.0, 0.0
    ])

    stats = tensor_statistics(tensor)

    expected = torch.tensor([
        2.5, 5.0, 4.0, 0.5, 0.0
    ])

    torch.testing.assert_close(
        stats, expected
    )


def test_nonfinite_detection():

    tensor = torch.tensor([
        1.0,
        float("nan"),
        float("inf"),
        float("-inf"),
    ])

    stats = tensor_statistics(tensor)

    assert stats[4].item() == 3


def test_activation_collection():

    model = create_model()

    with TrainingDiagnostics(model) as diagnostics:

        diagnostics.start_activation_collection()

        run_backward(model)

        diagnostics.stop_activation_collection()

        stats = diagnostics.get_activation_statistics()

        expected_count = (
            2 + 3 * model.config.n_layers
        )

        assert len(stats) == expected_count

        for name, values in stats.items():

            assert math.isfinite(
                values["rms"]
            ), name

            assert values[
                "nonfinite_count"
            ] == 0, name

            assert values["rms"] > 0, name


def test_disabled_activation_collection():

    model = create_model()

    with TrainingDiagnostics(model) as diagnostics:

        run_backward(model)

        assert (
            diagnostics.get_activation_statistics()
            == {}
        )


def test_gradient_collection():

    model = create_model()

    with TrainingDiagnostics(model) as diagnostics:

        run_backward(model)

        stats = diagnostics.get_gradient_statistics()

        expected = {
            name
            for name, parameter
            in model.named_parameters()
            if parameter.grad is not None
        }

        assert set(stats.keys()) == expected

        for name, values in stats.items():

            assert values[
                "nonfinite_count"
            ] == 0, name

            assert math.isfinite(
                values["rms"]
            ), name


def test_layer_gradient_collection():

    model = create_model()

    with TrainingDiagnostics(model) as diagnostics:

        run_backward(model)

        stats = (
            diagnostics.get_layer_gradient_statistics()
        )

        for index in range(
            model.config.n_layers
        ):
            name = f"blocks.{index}"

            assert name in stats
            assert stats[name]["rms"] > 0

            assert (
                stats[name]["nonfinite_count"] == 0
            )

            print(
                f"       {name}: "
                f"gradient RMS="
                f"{stats[name]['rms']:.8e}"
            )


def test_layer_gradient_aggregation():

    model = create_model()

    with TrainingDiagnostics(model) as diagnostics:

        run_backward(model)

        stats = (
            diagnostics.get_layer_gradient_statistics()
        )

        for index in range(
            model.config.n_layers
        ):
            gradients = [
                parameter.grad.reshape(-1)
                for parameter
                in model.blocks[index].parameters()
                if parameter.grad is not None
            ]

            flattened = torch.cat(gradients)

            expected = tensor_statistics(
                flattened
            )

            actual = stats[f"blocks.{index}"]

            assert math.isclose(
                actual["rms"],
                expected[0].item(),
                rel_tol=1e-5,
                abs_tol=1e-8,
            )

            assert math.isclose(
                actual["l2_norm"],
                expected[1].item(),
                rel_tol=1e-5,
                abs_tol=1e-8,
            )


def test_parameter_statistics():

    model = create_model()

    with TrainingDiagnostics(model) as diagnostics:

        stats = (
            diagnostics.get_parameter_statistics()
        )

        expected = {
            name
            for name, parameter
            in model.named_parameters()
            if parameter.requires_grad
        }

        assert set(stats.keys()) == expected

        for name, values in stats.items():

            assert values[
                "nonfinite_count"
            ] == 0, name


def test_tied_parameter_deduplication():

    model = create_model()

    assert (
        model.embedding.weight
        is model.lm_head.weight
    )

    with TrainingDiagnostics(model) as diagnostics:

        stats = (
            diagnostics.get_parameter_statistics()
        )

        assert "embedding.weight" in stats

        assert "lm_head.weight" not in stats


def test_parameter_update_statistics():

    model = create_model()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-4,
    )

    with TrainingDiagnostics(model) as diagnostics:

        run_backward(model)

        diagnostics.snapshot_parameters()

        optimizer.step()

        stats = (
            diagnostics.get_update_statistics()
        )

        assert len(stats) > 0

        assert any(
            values["update_ratio"] > 0
            for values in stats.values()
        )

        for name, values in stats.items():

            assert math.isfinite(
                values["update_ratio"]
            ), name

        assert (
            diagnostics.parameter_snapshots == {}
        )


def test_no_parameter_update():

    model = create_model()

    with TrainingDiagnostics(model) as diagnostics:

        diagnostics.snapshot_parameters()

        stats = (
            diagnostics.get_update_statistics()
        )

        for values in stats.values():

            assert values["update_norm"] == 0
            assert values["update_ratio"] == 0


def test_checkpointing_compatibility():

    model = create_model()

    model.set_activation_checkpointing(True)

    with TrainingDiagnostics(model) as diagnostics:

        diagnostics.start_activation_collection()

        run_backward(model)

        diagnostics.stop_activation_collection()

        stats = (
            diagnostics.get_activation_statistics()
        )

        expected_count = (
            2 + 3 * model.config.n_layers
        )

        assert len(stats) == expected_count

        for values in stats.values():

            assert values["nonfinite_count"] == 0


def test_hook_cleanup():

    model = create_model()

    diagnostics = TrainingDiagnostics(model)

    assert len(diagnostics.hook_handles) > 0

    diagnostics.close()

    assert len(diagnostics.hook_handles) == 0

    diagnostics.start_activation_collection()

    run_backward(model)

    assert diagnostics.activation_stats == {}


def test_diagnostics_gradient_equivalence():

    model = create_model()

    input_ids, targets = create_batch(model)

    _, loss = model(
        input_ids,
        targets=targets,
        return_logits=False,
        loss_chunk_size=7,
    )

    loss.backward()

    expected = {
        name: parameter.grad.clone()
        for name, parameter
        in model.named_parameters()
    }

    model.zero_grad(set_to_none=True)

    with TrainingDiagnostics(model) as diagnostics:

        diagnostics.start_activation_collection()

        _, loss = model(
            input_ids,
            targets=targets,
            return_logits=False,
            loss_chunk_size=7,
        )

        diagnostics.stop_activation_collection()

        loss.backward()

        diagnostics.get_gradient_statistics()

        for name, parameter in (
            model.named_parameters()
        ):
            torch.testing.assert_close(
                parameter.grad,
                expected[name],
                atol=1e-6,
                rtol=1e-5,
            )


def main():

    tests = [
        (
            "Tensor statistics",
            test_tensor_statistics,
        ),
        (
            "Non-finite detection",
            test_nonfinite_detection,
        ),
        (
            "Activation collection",
            test_activation_collection,
        ),
        (
            "Disabled activation collection",
            test_disabled_activation_collection,
        ),
        (
            "Gradient collection",
            test_gradient_collection,
        ),
        (
            "Layer gradient collection",
            test_layer_gradient_collection,
        ),
        (
            "Layer gradient aggregation",
            test_layer_gradient_aggregation,
        ),
        (
            "Parameter statistics",
            test_parameter_statistics,
        ),
        (
            "Tied parameter deduplication",
            test_tied_parameter_deduplication,
        ),
        (
            "Parameter update statistics",
            test_parameter_update_statistics,
        ),
        (
            "No parameter update",
            test_no_parameter_update,
        ),
        (
            "Checkpointing compatibility",
            test_checkpointing_compatibility,
        ),
        (
            "Hook cleanup",
            test_hook_cleanup,
        ),
        (
            "Diagnostics gradient equivalence",
            test_diagnostics_gradient_equivalence,
        ),
    ]

    print("--- Training Diagnostics Tests ---")
    print(f"PyTorch: {torch.__version__}\n")

    passed = 0

    for name, test in tests:

        test()
        passed += 1

        print(f"[PASS] {name}")

    print("\n--- Diagnostics Test Summary ---")

    print(
        f"Tests passed: {passed}/{len(tests)}"
    )


if __name__ == "__main__":
    main()
