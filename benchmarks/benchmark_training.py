import gc
from dataclasses import asdict

import torch

from model.transformer import TesseraLM

from model.reference.transformer import ReferenceTesseraLM

from model.reference.weight_transfer import (
    optimized_to_reference
)

from training.config import TrainingConfig
from training.optimizer import create_optimizer

from .config import BenchmarkConfig

from .utils import (
    configure_benchmark,
    benchmark_function,
    get_hardware_info,
    save_results
)


def cleanup(device):

    gc.collect()

    if device.type == "cuda":
        torch.cuda.empty_cache()


def create_model(version, config, seed):

    # Identical initial V1 weights for every workload
    torch.manual_seed(seed)

    optimized = TesseraLM(config)

    optimized.set_gqa_mode("native")

    optimized.set_activation_checkpointing(False)

    if version == "v1":

        return optimized

    if version == "v0":

        reference = ReferenceTesseraLM(config)

        optimized_to_reference(
            optimized,
            reference
        )

        del optimized

        return reference

    raise ValueError(f"Unknown version: {version}")


def benchmark_model(
    model,
    inputs,
    targets,
    config,
    device
):

    tokens = inputs.numel()

    results = {}

    # -----------------------------------
    # 1. Inference forward
    # -----------------------------------

    model.eval()

    @torch.inference_mode()
    def inference_forward():

        model(inputs)

    results["inference_forward"] = benchmark_function(
        inference_forward,
        device,
        config.warmup_iterations,
        config.benchmark_iterations,
        tokens
    )

    # -----------------------------------
    # 2. Training forward
    # -----------------------------------

    model.train()

    def training_forward():

        model(inputs, targets)

    results["training_forward"] = benchmark_function(
        training_forward,
        device,
        config.warmup_iterations,
        config.benchmark_iterations,
        tokens
    )

    # -----------------------------------
    # 3. Forward + backward
    # -----------------------------------

    def clear_gradients():

        model.zero_grad(set_to_none=True)

    def forward_backward():

        _, loss = model(inputs, targets)

        loss.backward()

    results["forward_backward"] = benchmark_function(
        forward_backward,
        device,
        config.warmup_iterations,
        config.benchmark_iterations,
        tokens,
        setup=clear_gradients
    )

    clear_gradients()

    # Record initial loss outside timed regions
    with torch.no_grad():

        _, initial_loss = model(
            inputs,
            targets
        )

        results["initial_loss"] = initial_loss.item()

    # -----------------------------------
    # 4. Complete training update
    # -----------------------------------

    training_config = TrainingConfig(
        model_config=config.model_config
    )

    optimizer = create_optimizer(
        model,
        training_config,
        device
    )

    # Standard AdamW for fair FP32 comparison
    for group in optimizer.param_groups:

        group["fused"] = False
        group["foreach"] = False

    def optimizer_setup():

        optimizer.zero_grad(set_to_none=True)

    def training_update():

        _, loss = model(
            inputs,
            targets
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            training_config.max_grad_norm
        )

        optimizer.step()

    results["training_update"] = benchmark_function(
        training_update,
        device,
        config.warmup_iterations,
        config.benchmark_iterations,
        tokens,
        setup=optimizer_setup
    )

    with torch.no_grad():

        _, final_loss = model(
            inputs,
            targets
        )

        results["final_loss"] = final_loss.item()

    results["parameters"] = model.count_parameters()

    optimizer.zero_grad(set_to_none=True)

    del optimizer

    return results


def print_comparison(reference, optimized):

    operations = (
        "inference_forward",
        "training_forward",
        "forward_backward",
        "training_update"
    )

    print("\n--- Performance Comparison ---")

    for operation in operations:

        ref = reference[operation]
        opt = optimized[operation]

        speedup = (
            ref["median_ms"] / opt["median_ms"]
        )

        print(f"\n{operation}")

        print(
            f"  V0 latency: "
            f"{ref['median_ms']:.3f} ms"
        )

        print(
            f"  V1 latency: "
            f"{opt['median_ms']:.3f} ms"
        )

        print(
            f"  V0 throughput: "
            f"{ref['tokens_per_second']:,.2f} tokens/s"
        )

        print(
            f"  V1 throughput: "
            f"{opt['tokens_per_second']:,.2f} tokens/s"
        )

        print(f"  Speedup: {speedup:.3f}x")

        if ref["peak_allocated_mib"] is not None:

            ref_memory = ref["peak_allocated_mib"]
            opt_memory = opt["peak_allocated_mib"]

            reduction = (
                1 - opt_memory / ref_memory
            ) * 100

            print(
                f"  V0 peak VRAM: "
                f"{ref_memory:.2f} MiB"
            )

            print(
                f"  V1 peak VRAM: "
                f"{opt_memory:.2f} MiB"
            )

            print(
                f"  Memory reduction: "
                f"{reduction:.2f}%"
            )

    print(
        f"\nV0 initial loss: "
        f"{reference['initial_loss']:.8f}"
    )

    print(
        f"V1 initial loss: "
        f"{optimized['initial_loss']:.8f}"
    )

    print(
        f"V0 final loss: "
        f"{reference['final_loss']:.8f}"
    )

    print(
        f"V1 final loss: "
        f"{optimized['final_loss']:.8f}"
    )


def run_benchmarks():

    config = BenchmarkConfig()

    configure_benchmark(config)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print(f"Device: {device}")

    print(
        f"Parameters: "
        f"{config.model_config.num_parameters:,}"
    )

    results = {
        "hardware": get_hardware_info(device),
        "config": asdict(config),
        "workloads": []
    }

    generator = torch.Generator()

    generator.manual_seed(config.seed)

    for batch_size in config.batch_sizes:

        for seq_len in config.sequence_lengths:

            print(
                f"\n{'=' * 60}\n"
                f"Batch={batch_size}, "
                f"Sequence={seq_len}\n"
                f"{'=' * 60}"
            )

            # Identical synthetic inputs for V0 and V1
            tokens = torch.randint(
                0,
                config.model_config.vocab_size,
                (batch_size, seq_len + 1),
                generator=generator
            ).to(device)

            inputs = tokens[:, :-1].contiguous()
            targets = tokens[:, 1:].contiguous()

            workload = {
                "batch_size": batch_size,
                "sequence_length": seq_len
            }

            for version in ("v0", "v1"):

                print(f"\nBenchmarking {version}...")

                model = create_model(
                    version,
                    config.model_config,
                    config.seed
                ).to(device)

                workload[version] = benchmark_model(
                    model,
                    inputs,
                    targets,
                    config,
                    device
                )

                del model

                cleanup(device)

            print_comparison(
                workload["v0"],
                workload["v1"]
            )

            results["workloads"].append(workload)

            # Save partial progress after each workload
            save_results(
                results,
                config.results_dir,
                "training_v0_vs_v1"
            )

    print("\nBenchmarking completed.")


if __name__ == "__main__":
    run_benchmarks()