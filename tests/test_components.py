import torch
import torch.nn.functional as F

from model.config import ModelConfig
from model.possible_configs import POSSIBLE_CONFIGS

from model.rmsnorm import RMSNorm
from model.rope import RotaryEmbedding
from model.attention import GroupedQueryAttention
from model.feed_forward import SwiGLU


def count_params(module):

    return sum(
        p.numel() for p in module.parameters()
        if p.requires_grad
    )


def test_rmsnorm(config, device):

    norm = RMSNorm(config).to(device)

    x = torch.randn(
        2, 16, config.d_model,
        device=device,
        requires_grad=True
    )

    output = norm(x)

    reference = F.rms_norm(
        x,
        (config.d_model,),
        norm.weight,
        config.rms_norm_eps
    )

    torch.testing.assert_close(
        output,
        reference,
        atol=1e-6,
        rtol=1e-5
    )

    assert output.shape == x.shape
    assert count_params(norm) == config.d_model

    output.square().mean().backward()

    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(norm.weight.grad).all()

    # BF16 input test
    x_bf16 = x.detach().to(torch.bfloat16)
    y_bf16 = norm(x_bf16)

    assert y_bf16.dtype == torch.bfloat16
    assert torch.isfinite(y_bf16).all()

    print("[PASS] RMSNorm")


def test_rope(config, device):

    rope = RotaryEmbedding(config).to(device)

    q = torch.randn(
        2, config.n_heads, 16,
        config.head_dim,
        device=device
    )

    k = torch.randn(
        2, config.n_kv_heads, 16,
        config.head_dim,
        device=device
    )

    q_rot, k_rot = rope(q, k)

    assert q_rot.shape == q.shape
    assert k_rot.shape == k.shape

    # Position zero must remain unchanged
    torch.testing.assert_close(
        q_rot[:, :, 0],
        q[:, :, 0]
    )

    torch.testing.assert_close(
        k_rot[:, :, 0],
        k[:, :, 0]
    )

    # Rotation preserves vector magnitude
    torch.testing.assert_close(
        q_rot.norm(dim=-1),
        q.norm(dim=-1),
        atol=1e-5,
        rtol=1e-5
    )

    # Position offset correctness
    q_offset, k_offset = rope(
        q[:, :, 5:],
        k[:, :, 5:],
        position_offset=5
    )

    torch.testing.assert_close(
        q_offset,
        q_rot[:, :, 5:]
    )

    torch.testing.assert_close(
        k_offset,
        k_rot[:, :, 5:]
    )

    assert count_params(rope) == 0

    print("[PASS] RoPE")


def test_attention(config, device):

    rope = RotaryEmbedding(config).to(device)

    attention = GroupedQueryAttention(
        config
    ).to(device)

    x = torch.randn(
        2, 16, config.d_model,
        device=device,
        requires_grad=True
    )

    output = attention(x, rope)

    assert output.shape == x.shape
    assert torch.isfinite(output).all()

    expected = (
        2 * config.d_model ** 2
        + 2 * config.d_model * config.kv_dim
    )

    if config.bias:
        expected += (
            2 * config.d_model
            + 2 * config.kv_dim
        )

    assert count_params(attention) == expected

    # Verify causal attention
    attention.eval()

    with torch.no_grad():

        original = attention(x, rope)

        modified = x.detach().clone()
        modified[:, 8:] = torch.randn_like(
            modified[:, 8:]
        )

        changed = attention(modified, rope)

        # Future tokens cannot affect earlier outputs
        torch.testing.assert_close(
            original[:, :8],
            changed[:, :8],
            atol=1e-5,
            rtol=1e-4
        )

    output.square().mean().backward()

    assert torch.isfinite(x.grad).all()

    for p in attention.parameters():
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()

    print("[PASS] Grouped Query Attention")


def test_swiglu(config, device):

    ffn = SwiGLU(config).to(device)

    x = torch.randn(
        2, 16, config.d_model,
        device=device,
        requires_grad=True
    )

    output = ffn(x)

    assert output.shape == x.shape
    assert torch.isfinite(output).all()

    expected = (
        3 * config.d_model * config.d_ff
    )

    if config.bias:
        expected += (
            2 * config.d_ff + config.d_model
        )

    assert count_params(ffn) == expected

    output.square().mean().backward()

    assert torch.isfinite(x.grad).all()

    for p in ffn.parameters():
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()

    print("[PASS] SwiGLU")


def test_all_configs(device):

    for name, config in POSSIBLE_CONFIGS.items():

        with torch.no_grad():

            x = torch.randn(
                1, 8, config.d_model,
                device=device
            )

            norm = RMSNorm(config).to(device)
            rope = RotaryEmbedding(config).to(device)

            attention = GroupedQueryAttention(
                config
            ).to(device)

            ffn = SwiGLU(config).to(device)

            output = ffn(
                attention(norm(x), rope)
            )

            assert output.shape == x.shape
            assert torch.isfinite(output).all()

            del norm, rope, attention, ffn, output

        print(f"[PASS] Architecture: {name}")


def test_mixed_precision(config, device):

    if device.type != "cuda":
        print("[SKIP] CUDA BF16 test")
        return

    if not torch.cuda.is_bf16_supported():
        print("[SKIP] Native BF16 unsupported")
        return

    norm = RMSNorm(config).to(device)
    rope = RotaryEmbedding(config).to(device)

    attention = GroupedQueryAttention(
        config
    ).to(device)

    ffn = SwiGLU(config).to(device)

    x = torch.randn(
        2, 16, config.d_model,
        device=device,
        dtype=torch.bfloat16,
        requires_grad=True
    )

    with torch.autocast(
        device_type="cuda",
        dtype=torch.bfloat16
    ):

        output = ffn(
            attention(norm(x), rope)
        )

        loss = output.float().square().mean()

    loss.backward()

    assert output.dtype == torch.bfloat16
    assert torch.isfinite(output).all()
    assert torch.isfinite(x.grad).all()

    for module in (norm, attention, ffn):

        for p in module.parameters():

            assert p.grad is not None
            assert torch.isfinite(p.grad).all()

    print("[PASS] BF16 mixed precision training")


if __name__ == "__main__":

    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    config = ModelConfig()

    print(f"Device: {device}")
    print(f"PyTorch: {torch.__version__}")
    print(f"Model parameters: {config.num_parameters:,}")
    print()

    test_rmsnorm(config, device)
    test_rope(config, device)
    test_attention(config, device)
    test_swiglu(config, device)
    test_all_configs(device)
    test_mixed_precision(config, device)

    print("\nAll executed tests passed.")