
import argparse
import gc
import json
import statistics
import time

from pathlib import Path

import torch

from model.config import ModelConfig
from model.transformer import TesseraLM

from model.reference.transformer import (
    ReferenceTesseraLM,
)

from model.reference.weight_transfer import (
    optimized_to_reference,
)

from training.device import (
    detect_device,
    select_gqa_mode,
)


def benchmark_model(
    model,
    inputs,
    targets,
    device,
    version,
    chunk_size,
    warmup,
    iterations,
):

    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-4,
        fused=False,
    )

    scaler = device.create_grad_scaler()

    times = []

    def run_step():

        optimizer.zero_grad(set_to_none=True)

        with device.autocast_context():

            if version == "V2":

                _, loss = model(
                    inputs,
                    targets=targets,
                    return_logits=False,
                    loss_chunk_size=chunk_size,
                )

            else:

                _, loss = model(
                    inputs,
                    targets=targets,
                )

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            1.0,
        )

        scaler.step(optimizer)
        scaler.update()

        return loss

    for _ in range(warmup):
        run_step()

    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()

    for _ in range(iterations):

        torch.cuda.synchronize()

        start = time.perf_counter()

        loss = run_step()

        torch.cuda.synchronize()

        times.append(
            time.perf_counter() - start
        )

    median = statistics.median(times)

    return {
        "version": version,
        "median_step_ms": median * 1000,
        "tokens_per_second": (
            inputs.numel() / median
        ),
        "peak_allocated_mib": (
            torch.cuda.max_memory_allocated()
            / 1024**2
        ),
        "peak_reserved_mib": (
            torch.cuda.max_memory_reserved()
            / 1024**2
        ),
        "final_loss": loss.item(),
        "raw_times_seconds": times,
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seq-len",
        type=int,
        default=512,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--versions",
        nargs="+",
        choices=["V0", "V1", "V2"],
        default=["V0", "V1", "V2"],
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for GPU benchmarking"
        )

    config = ModelConfig()
    device = detect_device()

    gqa_mode = select_gqa_mode(
        config,
        device,
    )

    torch.manual_seed(42)

    initial_model = TesseraLM(config)

    inputs = torch.randint(
        0,
        config.vocab_size,
        (args.batch_size, args.seq_len),
        device=device.device,
    )

    targets = torch.randint_like(
        inputs,
        high=config.vocab_size,
    )

    results = []

    for version in args.versions:

        if version == "V0":

            model = ReferenceTesseraLM(config)

            optimized_to_reference(
                initial_model,
                model,
            )

        else:

            model = TesseraLM(config)

            model.load_state_dict(
                initial_model.state_dict()
            )

            model.set_gqa_mode(gqa_mode)

        model = model.to(device.device)

        try:

            result = benchmark_model(
                model,
                inputs,
                targets,
                device,
                version,
                args.chunk_size,
                args.warmup,
                args.iterations,
            )

        except torch.cuda.OutOfMemoryError:

            result = {
                "version": version,
                "status": "out_of_memory",
            }

        results.append(result)

        print(result)

        del model

        gc.collect()
        torch.cuda.empty_cache()

    output = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "precision": str(device.dtype),
        "gqa_mode": gqa_mode,
        "parameters": config.num_parameters,
        "settings": vars(args),
        "results": results,
    }

    directory = Path("benchmarks/results")

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = directory / (
        f"gpu_benchmark_{time.time_ns()}.json"
    )

    path.write_text(
        json.dumps(output, indent=2),
        encoding="utf-8",
    )

    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
