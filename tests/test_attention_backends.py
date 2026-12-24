import torch

from model.config import ModelConfig
from model.attention_backend import scaled_dot_product_attention


def test_attention_backends():

    torch.manual_seed(42)

    config = ModelConfig()

    batch_size = 2
    seq_len = 32

    q = torch.randn(
        batch_size,
        config.n_heads,
        seq_len,
        config.head_dim,
        requires_grad=True
    )

    k = torch.randn(
        batch_size,
        config.n_kv_heads,
        seq_len,
        config.head_dim,
        requires_grad=True
    )

    v = torch.randn_like(
        k,
        requires_grad=True
    )

    # 1. Native GQA

    native = scaled_dot_product_attention(
        q, k, v,
        gqa_mode="native"
    )

    assert native.shape == q.shape
    assert torch.isfinite(native).all()

    print("[PASS] Native GQA")

    # 2. Expanded GQA

    expanded = scaled_dot_product_attention(
        q, k, v,
        gqa_mode="expanded"
    )

    assert expanded.shape == q.shape
    assert torch.isfinite(expanded).all()

    print("[PASS] Expanded GQA")

    # 3. Forward equivalence

    torch.testing.assert_close(
        native,
        expanded,
        atol=1e-5,
        rtol=1e-4
    )

    print("[PASS] Forward equivalence")

    # 4. Backward equivalence

    native_grads = torch.autograd.grad(
        native.square().mean(),
        (q, k, v)
    )

    expanded_grads = torch.autograd.grad(
        expanded.square().mean(),
        (q, k, v)
    )

    for grad_native, grad_expanded in zip(
        native_grads,
        expanded_grads
    ):

        torch.testing.assert_close(
            grad_native,
            grad_expanded,
            atol=1e-6,
            rtol=1e-4
        )

    print("[PASS] Backward equivalence")

    # 5. Causal masking

    with torch.no_grad():

        modified_k = k.clone()
        modified_v = v.clone()

        modified_k[:, :, 16:] += 100
        modified_v[:, :, 16:] += 100

        for mode in ("native", "expanded"):

            original = scaled_dot_product_attention(
                q, k, v,
                gqa_mode=mode
            )

            modified = scaled_dot_product_attention(
                q,
                modified_k,
                modified_v,
                gqa_mode=mode
            )

            torch.testing.assert_close(
                original[:, :, :16],
                modified[:, :, :16],
                atol=1e-5,
                rtol=1e-4
            )

    print("[PASS] Causal masking")

    # 6. Cached single-token decoding

    with torch.no_grad():

        native_cached = scaled_dot_product_attention(
            q[:, :, -1:],
            k,
            v,
            is_causal=False,
            gqa_mode="native"
        )

        expanded_cached = scaled_dot_product_attention(
            q[:, :, -1:],
            k,
            v,
            is_causal=False,
            gqa_mode="expanded"
        )

        torch.testing.assert_close(
            native_cached,
            expanded_cached,
            atol=1e-5,
            rtol=1e-4
        )

        torch.testing.assert_close(
            native_cached,
            native[:, :, -1:],
            atol=1e-5,
            rtol=1e-4
        )

    print("[PASS] Cached decoding equivalence")

    print("\n--- Attention Backend Summary ---")

    print(
        f"Maximum forward difference: "
        f"{(native - expanded).abs().max().item():.8e}"
    )

    print("Tests passed: 6/6")


if __name__ == "__main__":
    test_attention_backends()