import torch

from model.config import ModelConfig
from model.transformer import TesseraLM
from inference.kv_cache import KVCache


@torch.inference_mode()
def test_kv_cache():

    torch.manual_seed(42)

    config = ModelConfig()
    device = torch.device("cpu")

    model = TesseraLM(config).to(device).eval()

    cache = KVCache(
        config=config,
        batch_size=1,
        device=device,
        dtype=torch.float32
    )

    tokens = torch.randint(
        0,
        config.vocab_size,
        (1, 12),
        device=device
    )

    # Reference: normal full-sequence inference
    reference, _ = model(tokens)

    # 1. Prompt prefill
    prefill, _ = model(
        tokens[:, :8],
        kv_cache=cache
    )

    assert cache.seq_len == 8

    torch.testing.assert_close(
        prefill,
        reference[:, :8],
        atol=1e-5,
        rtol=1e-4
    )

    print("[PASS] Prompt prefill")

    # 2. Incremental decoding
    for position in range(8, 12):

        logits, _ = model(
            tokens[:, position:position + 1],
            kv_cache=cache
        )

        torch.testing.assert_close(
            logits,
            reference[:, position:position + 1],
            atol=1e-5,
            rtol=1e-4
        )

    print("[PASS] Incremental decoding equivalence")

    # 3. Cache length
    assert cache.seq_len == 12
    print("[PASS] Cache length tracking")

    # 4. Reset
    cache.reset()

    assert cache.seq_len == 0
    print("[PASS] Cache reset")

    # 5. Chunked decoding
    model(
        tokens[:, :4],
        kv_cache=cache
    )

    chunk, _ = model(
        tokens[:, 4:],
        kv_cache=cache
    )

    torch.testing.assert_close(
        chunk,
        reference[:, 4:],
        atol=1e-5,
        rtol=1e-4
    )

    print("[PASS] Chunked decoding")

    # 6. Memory accounting
    expected_bytes = (
        2
        * config.n_layers
        * config.n_kv_heads
        * config.max_seq_len
        * config.head_dim
        * 4
    )

    assert cache.memory_bytes() == expected_bytes

    print("[PASS] Cache memory accounting")

    print(
        f"Cache memory: "
        f"{cache.memory_bytes() / 1024**2:.2f} MiB"
    )

    # 7. Capacity enforcement
    small_cache = KVCache(
        config,
        batch_size=1,
        device=device,
        dtype=torch.float32,
        max_seq_len=4
    )

    try:
        model(tokens[:, :5], kv_cache=small_cache)

    except ValueError:
        print("[PASS] Cache capacity enforcement")

    else:
        raise AssertionError("Cache overflow allowed")

    print("\nTests passed: 7/7")


if __name__ == "__main__":
    test_kv_cache()