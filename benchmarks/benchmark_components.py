import gc

import argparse
from dataclasses import asdict,replace

import torch

from model.attention import GroupedQueryAttention
from model.feed_forward import SwiGLU
from model.rope import RotaryEmbedding

from model.reference.attention import ReferenceAttention
from model.reference.feed_forward import ReferenceSwiGLU

from .config import BenchmarkConfig

from .utils import (
    configure_benchmark,
    benchmark_function,
    get_hardware_info,
    save_results
)


@torch.no_grad()
def transfer_attention_weights(source, target):

    projections = [
        target.q_proj,
        target.k_proj,
        target.v_proj
    ]

    sizes = [
        p.out_features
        for p in projections
    ]

    weights = source.qkv_proj.weight.split(
        sizes,
        dim=0
    )

    for projection, weight in zip(
        projections,
        weights
    ):
        projection.weight.copy_(weight)

    if source.qkv_proj.bias is not None:

        biases = source.qkv_proj.bias.split(
            sizes,
            dim=0
        )

        for projection, bias in zip(
            projections,
            biases
        ):
            projection.bias.copy_(bias)

    target.o_proj.load_state_dict(
        source.o_proj.state_dict()
    )


@torch.no_grad()
def transfer_ffn_weights(source, target):

    gate, up = source.gate_up_proj.weight.chunk(
        2,
        dim=0
    )

    target.gate_proj.weight.copy_(gate)
    target.up_proj.weight.copy_(up)

    if source.gate_up_proj.bias is not None:

        gate_bias, up_bias = (
            source.gate_up_proj.bias.chunk(2)
        )

        target.gate_proj.bias.copy_(gate_bias)
        target.up_proj.bias.copy_(up_bias)

    target.down_proj.load_state_dict(
        source.down_proj.state_dict()
    )


def benchmark_component(
    module,
    forward_function,
    x,
    config,
    device
):

    tokens = x.size(0) * x.size(1)

    module.eval()

    @torch.inference_mode()
    def forward_only():

        forward_function()

    forward_result = benchmark_function(
        forward_only,
        device,
        config.warmup_iterations,
        config.benchmark_iterations,
        tokens
    )

    module.train()

    def setup():

        module.zero_grad(set_to_none=True)
        x.grad = None

    def forward_backward():

        output = forward_function()

        loss = output.float().square().mean()

        loss.backward()

    training_result = benchmark_function(
        forward_backward,
        device,
        config.warmup_iterations,
        config.benchmark_iterations,
        tokens,
        setup=setup
    )

    setup()

    return {
        "forward": forward_result,
        "forward_backward": training_result
    }


def print_comparison(name, reference, optimized):

    print(f"\n{name}")

    for operation in (
        "forward",
        "forward_backward"
    ):

        ref_ms = reference[operation]["median_ms"]

        opt_ms = optimized[operation]["median_ms"]

        speedup = ref_ms / opt_ms

        print(
            f"  {operation}: "
            f"V0={ref_ms:.3f} ms | "
            f"V1={opt_ms:.3f} ms | "
            f"Speedup={speedup:.3f}x"
        )


def run_benchmarks(config: BenchmarkConfig | None = None):

    if config is None:
        config = BenchmarkConfig()

    configure_benchmark(config)
    model_config = config.model_config

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print(f"Device: {device}")
    print(f"Threads: {torch.get_num_threads()}")

    rope = RotaryEmbedding(
        model_config
    ).to(device)

    optimized_attention = GroupedQueryAttention(
        model_config
    ).to(device)

    reference_attention = ReferenceAttention(
        model_config
    ).to(device)

    transfer_attention_weights(
        optimized_attention,
        reference_attention
    )

    optimized_ffn = SwiGLU(
        model_config
    ).to(device)

    reference_ffn = ReferenceSwiGLU(
        model_config
    ).to(device)

    transfer_ffn_weights(
        optimized_ffn,
        reference_ffn
    )

    results = {
        "hardware": get_hardware_info(device),
        "config": asdict(config),
        "workloads": []
    }

    for batch_size in config.batch_sizes:

        for seq_len in config.sequence_lengths:

            print(
                f"\n{'=' * 60}\n"
                f"Batch={batch_size}, "
                f"Sequence={seq_len}\n"
                f"{'=' * 60}"
            )

            x = torch.randn(
                batch_size,
                seq_len,
                model_config.d_model,
                device=device,
                requires_grad=True
            )

            ref_attention_result = benchmark_component(
                reference_attention,
                lambda: reference_attention(x, rope),
                x,
                config,
                device
            )

            attention_results = {
                "reference": ref_attention_result
            }

            for mode in ("native", "expanded"):

                optimized_attention.gqa_mode = mode

                opt_result = benchmark_component(
                    optimized_attention,
                    lambda: optimized_attention(x, rope),
                    x,
                    config,
                    device
                )

                attention_results[mode] = opt_result

                print_comparison(
                    f"Attention: {mode}",
                    ref_attention_result,
                    opt_result
                )

            ref_ffn_result = benchmark_component(
                reference_ffn,
                lambda: reference_ffn(x),
                x,
                config,
                device
            )

            opt_ffn_result = benchmark_component(
                optimized_ffn,
                lambda: optimized_ffn(x),
                x,
                config,
                device
            )

            print_comparison(
                "SwiGLU",
                ref_ffn_result,
                opt_ffn_result
            )

            results["workloads"].append({
                "batch_size": batch_size,
                "sequence_length": seq_len,
                "attention": attention_results,
                "swiglu": {
                    "reference": ref_ffn_result,
                    "optimized": opt_ffn_result
                }
            })

            del x

            gc.collect()

    save_results(
        results,
        config.results_dir,
        f"components_v0_vs_v1_threads_{torch.get_num_threads()}"
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--threads",
        type=int,
        default=None
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=5
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=20
    )

    parser.add_argument(
        "--seq-lengths",
        type=int,
        nargs="+",
        default=[128, 256, 512]
    )

    args = parser.parse_args()

    config = replace(
        BenchmarkConfig(),
        num_threads=args.threads,
        warmup_iterations=args.warmup,
        benchmark_iterations=args.iterations,
        sequence_lengths=tuple(args.seq_lengths)
    )

    run_benchmarks(config)