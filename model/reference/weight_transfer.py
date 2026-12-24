import torch

from ..transformer import TesseraLM
from .transformer import ReferenceTesseraLM


def _validate_configs(source, target):

    if source.config != target.config:
        raise ValueError(
            "Source and target configurations must match"
        )


def _copy_common_weights(source, target):

    target.embedding.load_state_dict(
        source.embedding.state_dict()
    )

    target.final_norm.load_state_dict(
        source.final_norm.state_dict()
    )

    if not source.config.tie_embeddings:

        target.lm_head.load_state_dict(
            source.lm_head.state_dict()
        )


def _copy_common_block_weights(source, target):

    target.attention_norm.load_state_dict(
        source.attention_norm.state_dict()
    )

    target.ffn_norm.load_state_dict(
        source.ffn_norm.state_dict()
    )

    target.attention.o_proj.load_state_dict(
        source.attention.o_proj.state_dict()
    )

    target.ffn.down_proj.load_state_dict(
        source.ffn.down_proj.state_dict()
    )


def _split_projection(fused, projections):

    sizes = [
        projection.out_features
        for projection in projections
    ]

    weights = fused.weight.split(
        sizes,
        dim=0
    )

    for projection, weight in zip(
        projections,
        weights
    ):
        projection.weight.copy_(weight)

    if fused.bias is not None:

        biases = fused.bias.split(
            sizes,
            dim=0
        )

        for projection, bias in zip(
            projections,
            biases
        ):
            projection.bias.copy_(bias)


def _merge_projections(projections, fused):

    fused.weight.copy_(
        torch.cat(
            [p.weight for p in projections],
            dim=0
        )
    )

    if fused.bias is not None:

        fused.bias.copy_(
            torch.cat(
                [p.bias for p in projections],
                dim=0
            )
        )


@torch.no_grad()
def optimized_to_reference(
    source: TesseraLM,
    target: ReferenceTesseraLM
):

    _validate_configs(source, target)

    _copy_common_weights(source, target)

    for source_block, target_block in zip(
        source.blocks,
        target.blocks
    ):

        _copy_common_block_weights(
            source_block,
            target_block
        )

        # Split fused QKV
        _split_projection(
            source_block.attention.qkv_proj,
            [
                target_block.attention.q_proj,
                target_block.attention.k_proj,
                target_block.attention.v_proj
            ]
        )

        # Split fused SwiGLU gate/up
        _split_projection(
            source_block.ffn.gate_up_proj,
            [
                target_block.ffn.gate_proj,
                target_block.ffn.up_proj
            ]
        )

    return target


@torch.no_grad()
def reference_to_optimized(
    source: ReferenceTesseraLM,
    target: TesseraLM
):

    _validate_configs(source, target)

    _copy_common_weights(source, target)

    for source_block, target_block in zip(
        source.blocks,
        target.blocks
    ):

        _copy_common_block_weights(
            source_block,
            target_block
        )

        # Merge Q, K and V
        _merge_projections(
            [
                source_block.attention.q_proj,
                source_block.attention.k_proj,
                source_block.attention.v_proj
            ],
            target_block.attention.qkv_proj
        )

        # Merge SwiGLU gate and up
        _merge_projections(
            [
                source_block.ffn.gate_proj,
                source_block.ffn.up_proj
            ],
            target_block.ffn.gate_up_proj
        )

    return target