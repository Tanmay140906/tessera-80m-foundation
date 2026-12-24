import json
import time
import platform
import statistics
import subprocess

from datetime import datetime, timezone
from pathlib import Path

import torch


def synchronize(device):

    if device.type == "cuda":
        torch.cuda.synchronize(device)


def get_git_revision():

    try:

        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL
        ).strip()

    except (
        subprocess.CalledProcessError,
        FileNotFoundError
    ):

        return None


def get_git_dirty():

    try:

        output = subprocess.check_output(
            ["git", "status", "--porcelain"],
            text=True,
            stderr=subprocess.DEVNULL
        )

        return bool(output.strip())

    except (
        subprocess.CalledProcessError,
        FileNotFoundError
    ):

        return None


def get_hardware_info(device):

    info = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "pytorch_version": str(torch.__version__),
        "device": str(device),
        "precision": "float32",
        "cpu_threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "cuda_version": torch.version.cuda,
        "git_revision": get_git_revision(),
        "git_dirty": get_git_dirty()
    }

    if device.type == "cuda":

        props = torch.cuda.get_device_properties(
            device
        )

        info.update({
            "gpu_name": props.name,
            "gpu_memory_mib": (
                props.total_memory / 1024**2
            ),
            "compute_capability": (
                f"{props.major}.{props.minor}"
            ),
            "tf32_matmul": (
                torch.backends.cuda.matmul.allow_tf32
            )
        })

    return info


def configure_benchmark(config):

    torch.manual_seed(config.seed)

    if config.num_threads is not None:

        torch.set_num_threads(
            config.num_threads
        )

    # Strict FP32 comparison
    torch.set_float32_matmul_precision("highest")

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(
            config.seed
        )

        torch.backends.cuda.matmul.allow_tf32 = False


def summarize_timings(times, tokens_per_iteration):

    median_seconds = statistics.median(times)

    return {
        "iterations": len(times),

        "mean_ms": statistics.mean(times) * 1000,

        "median_ms": median_seconds * 1000,

        "min_ms": min(times) * 1000,

        "max_ms": max(times) * 1000,

        "std_ms": (
            statistics.pstdev(times) * 1000
        ),

        "tokens_per_second": (
            tokens_per_iteration / median_seconds
        ),

        "raw_times_ms": [
            t * 1000 for t in times
        ]
    }


def benchmark_function(
    function,
    device,
    warmup_iterations,
    benchmark_iterations,
    tokens_per_iteration,
    setup=None
):

    # Warmup
    for _ in range(warmup_iterations):

        if setup is not None:
            setup()

        function()

    synchronize(device)

    times = []

    peak_allocated = []
    peak_reserved = []
    peak_incremental = []

    for _ in range(benchmark_iterations):

        if setup is not None:
            setup()

        synchronize(device)

        if device.type == "cuda":

            baseline_memory = (
                torch.cuda.memory_allocated(device)
            )

            torch.cuda.reset_peak_memory_stats(
                device
            )

        start = time.perf_counter()

        function()

        synchronize(device)

        elapsed = time.perf_counter() - start

        times.append(elapsed)

        if device.type == "cuda":

            allocated = (
                torch.cuda.max_memory_allocated(device)
            )

            reserved = (
                torch.cuda.max_memory_reserved(device)
            )

            peak_allocated.append(
                allocated / 1024**2
            )

            peak_reserved.append(
                reserved / 1024**2
            )

            peak_incremental.append(
                (allocated - baseline_memory) / 1024**2
            )

    result = summarize_timings(
        times,
        tokens_per_iteration
    )

    result["peak_allocated_mib"] = (
        max(peak_allocated)
        if peak_allocated else None
    )

    result["peak_reserved_mib"] = (
        max(peak_reserved)
        if peak_reserved else None
    )

    result["peak_incremental_mib"] = (
        max(peak_incremental)
        if peak_incremental else None
    )

    return result


def save_results(
    results,
    results_dir,
    benchmark_name
):

    directory = Path(results_dir)

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S_%f")

    path = directory / (
        f"{benchmark_name}_{timestamp}.json"
    )

    with path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
            allow_nan=False
        )

    print(f"\nResults saved to: {path}")

    return path