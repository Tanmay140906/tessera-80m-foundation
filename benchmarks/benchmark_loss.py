
import argparse
import gc
import statistics
import time

import torch
import torch.nn.functional as F

from model.config import ModelConfig
from model.loss import chunked_linear_cross_entropy

from training.device import detect_device


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--tokens",
        type=int,
        default=4096,
    )

    parser.add_argument(
        "--chunks",
        nargs="+",
        type=int,
        default=[128, 256, 512, 1024],
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=10,
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")

    device = detect_device()
    config = ModelConfig()

    torch.manual_seed(42)

    hidden = torch.randn(
        args.tokens,
        config.d_model,
        device=device.device,
        dtype=device.dtype,
        requires_grad=True,
    )

    weight = (
        torch.randn(
            config.vocab_size,
            config.d_model,
            device=device.device,
        ) * config.init_std
    ).requires_grad_(True)

    targets = torch.randint(
        0,
        config.vocab_size,
        (args.tokens,),
        device=device.device,
    )

    for chunk in [None, *args.chunks]:

        def run():

            hidden.grad = None
            weight.grad = None

            with device.autocast_context():

                if chunk is None:

                    loss = F.cross_entropy(
                        F.linear(
                            hidden,
                            weight,
                        ).float(),
                        targets,
                    )

                else:

                    loss = chunked_linear_cross_entropy(
                        hidden,
                        weight,
                        targets,
                        chunk_size=chunk,
                    )

            loss.backward()

            return loss

        try:

            for _ in range(3):
                run()

            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

            times = []

            for _ in range(args.iterations):

                start = time.perf_counter()

                loss = run()

                torch.cuda.synchronize()

                times.append(
                    time.perf_counter() - start
                )

            print({
                "chunk": chunk,
                "loss": loss.item(),
                "median_ms": (
                    statistics.median(times) * 1000
                ),
                "peak_allocated_mib": (
                    torch.cuda.max_memory_allocated()
                    / 1024**2
                ),
            })

        except torch.cuda.OutOfMemoryError:

            print({
                "chunk": chunk,
                "status": "out_of_memory",
            })

        hidden.grad = None
        weight.grad = None

        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
