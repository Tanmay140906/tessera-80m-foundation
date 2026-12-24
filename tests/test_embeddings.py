import torch

from model.config import ModelConfig
from model.embeddings import TokenEmbedding
from model.possible_configs import POSSIBLE_CONFIGS


def test_embeddings():

    torch.manual_seed(42)

    config = ModelConfig()
    embedding = TokenEmbedding(config)

    input_ids = torch.tensor([
        [31998, 142, 856, 2301],
        [31998, 512, 1024, 31999]
    ], dtype=torch.long)

    output = embedding(input_ids)

    # 1. Output dimensions
    assert output.shape == (
        2, 4, config.d_model
    )
    print("[PASS] Output dimensions")

    # 2. Parameter count
    expected_params = (
        config.vocab_size * config.d_model
    )

    actual_params = sum(
        p.numel() for p in embedding.parameters()
    )

    assert actual_params == expected_params
    print("[PASS] Parameter count")

    # 3. Identical token IDs produce identical vectors
    assert torch.equal(
        output[0, 0],
        output[1, 0]
    )
    print("[PASS] Identical token consistency")

    # 4. Different tokens produce different vectors
    assert not torch.equal(
        output[0, 1],
        output[0, 2]
    )
    print("[PASS] Different token representations")

    # 5. Initialization statistics
    mean = embedding.weight.mean().item()
    std = embedding.weight.std().item()

    assert abs(mean) < 0.001
    assert abs(std - config.init_std) < 0.001

    print("[PASS] Initialization statistics")

    # 6. Gradient flow
    loss = output.sum()
    loss.backward()

    assert embedding.weight.grad is not None

    assert torch.all(
        embedding.weight.grad[31998] == 2
    )

    print("[PASS] Gradient flow")

    # 7. Unused tokens receive zero gradient
    assert torch.all(
        embedding.weight.grad[0] == 0
    )

    print("[PASS] Unused token gradients")

    # 8. Compatibility with all configurations
    for name, cfg in POSSIBLE_CONFIGS.items():

        with torch.no_grad():

            variant = TokenEmbedding(cfg)

            result = variant(input_ids)

            assert result.shape == (
                2, 4, cfg.d_model
            )

            del variant, result

    print("[PASS] All architecture configurations")

    # Summary
    print("\n--- Embedding Test Summary ---")

    print(f"Input shape: {tuple(input_ids.shape)}")
    print(f"Output shape: {tuple(output.shape)}")
    print(f"Parameters: {actual_params:,}")
    print(f"Weight mean: {mean:.6f}")
    print(f"Weight std: {std:.6f}")
    print("Tests passed: 8/8")


if __name__ == "__main__":
    test_embeddings()