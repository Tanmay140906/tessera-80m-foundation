import torch
import torch.nn.functional as F


def scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = True,
    gqa_mode: str = "native"
) -> torch.Tensor:

    if gqa_mode not in ("native", "expanded"):
        raise ValueError("Invalid GQA execution mode")

    n_heads = q.size(1)
    n_kv_heads = k.size(1)

    if n_kv_heads != v.size(1):
        raise ValueError("K/V head count mismatch")

    if n_heads % n_kv_heads != 0:
        raise ValueError("Invalid GQA head configuration")

    use_gqa = n_heads != n_kv_heads

    # Compatibility path
    if use_gqa and gqa_mode == "expanded":

        n_rep = n_heads // n_kv_heads

        k = k.repeat_interleave(n_rep, dim=1)
        v = v.repeat_interleave(n_rep, dim=1)

        use_gqa = False

    # Let PyTorch select the appropriate SDPA kernel
    return F.scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        is_causal=is_causal,
        enable_gqa=use_gqa
    )