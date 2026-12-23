
import argparse
import cProfile
import hashlib
import json
import os
import pickle
import platform
import pstats
import random
import sqlite3
import statistics
import subprocess
import sys
import threading
import time

from pathlib import Path

import psutil


# ============================================================
# Configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

DATABASE = ROOT / "intermediate" / "frequencies.sqlite"
CORPUS_REPORT = ROOT / "intermediate" / "corpus_report.json"

RESULTS = ROOT / "benchmarks" / "results"
SAMPLE_FILE = RESULTS / "sample.pkl"

NUM_SEGMENTS = 10_000
NUM_MERGES = 500
SEED = 42
REPEATS = 2

MIB = 1024 ** 2


# ============================================================
# Utilities
# ============================================================

def write_json(path, data):
    path.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8"
    )


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def ordered_merges(merges):
    return [
        [left, right, idx]
        for (left, right), idx in sorted(
            merges.items(),
            key=lambda item: item[1]
        )
    ]


def merge_hash(merges):
    data = json.dumps(
        ordered_merges(merges),
        separators=(",", ":")
    ).encode()

    return hashlib.sha256(data).hexdigest()


def percentile(values, p):
    if not values:
        return None

    values = sorted(values)
    position = (len(values) - 1) * p / 100

    lower = int(position)
    upper = min(lower + 1, len(values) - 1)

    fraction = position - lower

    return (
        values[lower] * (1 - fraction)
        + values[upper] * fraction
    )


def latency_stats(values):
    if not values:
        return {}

    return {
        "min_ms": min(values) * 1000,
        "mean_ms": statistics.mean(values) * 1000,
        "median_ms": statistics.median(values) * 1000,
        "p95_ms": percentile(values, 95) * 1000,
        "p99_ms": percentile(values, 99) * 1000,
        "max_ms": max(values) * 1000,
    }


# ============================================================
# Memory monitoring
# ============================================================

class MemoryMonitor:

    def __init__(self, interval=0.02):
        self.process = psutil.Process(os.getpid())
        self.interval = interval

        self.baseline = self.process.memory_info().rss
        self.peak = self.baseline

        self.stop_event = threading.Event()
        self.thread = None

    def sample(self):
        rss = self.process.memory_info().rss
        self.peak = max(self.peak, rss)

    def monitor(self):
        while not self.stop_event.is_set():
            self.sample()
            self.stop_event.wait(self.interval)

    def start(self):
        self.thread = threading.Thread(
            target=self.monitor,
            daemon=True
        )
        self.thread.start()

    def stop(self):
        self.stop_event.set()

        if self.thread is not None:
            self.thread.join()

        self.sample()

    def report(self):
        return {
            "baseline_rss_mib": self.baseline / MIB,
            "sampled_peak_rss_mib": self.peak / MIB,
            "rss_increase_mib": (
                self.peak - self.baseline
            ) / MIB,
            "sampling_interval_ms": self.interval * 1000,
        }


# ============================================================
# Deterministic reservoir sampling
# ============================================================

def build_sample():

    if not DATABASE.exists():
        raise FileNotFoundError(DATABASE)

    print("\nBuilding benchmark sample...")

    rng = random.Random(SEED)
    reservoir = []

    start = time.perf_counter()
    scanned = 0

    uri = DATABASE.resolve().as_uri() + "?mode=ro"

    with sqlite3.connect(uri, uri=True) as connection:

        complete = connection.execute(
            """
            SELECT value FROM metadata
            WHERE key = 'complete'
            """
        ).fetchone()

        if complete != ("true",):
            raise RuntimeError(
                "Frequency database is incomplete."
            )

        cursor = connection.execute(
            """
            SELECT sequence, frequency
            FROM frequencies
            ORDER BY sequence
            """
        )

        for sequence, frequency in cursor:

            if frequency <= 0:
                raise ValueError("Invalid frequency")

            scanned += 1
            item = (bytes(sequence), int(frequency))

            if len(reservoir) < NUM_SEGMENTS:
                reservoir.append(item)

            else:
                index = rng.randrange(scanned)

                if index < NUM_SEGMENTS:
                    reservoir[index] = item

            if scanned % 1_000_000 == 0:
                print(
                    f"Scanned {scanned:,} segments"
                )

    if len(reservoir) != NUM_SEGMENTS:
        raise RuntimeError(
            "Insufficient unique segments."
        )

    reservoir.sort(key=lambda item: item[0])

    elapsed = time.perf_counter() - start

    with SAMPLE_FILE.open("wb") as file:
        pickle.dump(
            reservoir,
            file,
            protocol=pickle.HIGHEST_PROTOCOL
        )

    unique_bytes = sum(
        len(sequence)
        for sequence, _ in reservoir
    )

    weighted_bytes = sum(
        len(sequence) * frequency
        for sequence, frequency in reservoir
    )

    stats = {
        "seed": SEED,
        "segments_scanned": scanned,
        "sample_segments": len(reservoir),
        "mergeable_segments": sum(
            len(sequence) >= 2
            for sequence, _ in reservoir
        ),
        "unique_byte_positions": unique_bytes,
        "weighted_bytes": weighted_bytes,
        "weighted_segment_count": sum(
            frequency
            for _, frequency in reservoir
        ),
        "mean_segment_length": (
            unique_bytes / len(reservoir)
        ),
        "sampling_seconds": elapsed,
        "database_scan_segments_per_second": (
            scanned / max(elapsed, 1e-9)
        ),
        "sample_file_bytes": SAMPLE_FILE.stat().st_size,
        "database_file_bytes": DATABASE.stat().st_size,
        "sample_sha256": sha256_file(SAMPLE_FILE),
    }

    write_json(RESULTS / "sample_metadata.json", stats)

    print(json.dumps(stats, indent=2))

    return stats


# ============================================================
# Historical preprocessing measurements
# ============================================================

def preprocessing_report():

    if not CORPUS_REPORT.exists():
        return {
            "available": False
        }

    data = json.loads(
        CORPUS_REPORT.read_text(encoding="utf-8")
    )

    elapsed = data.get("elapsed_seconds", 0)

    if elapsed <= 0:
        return {"available": False}

    return {
        "available": True,
        "source": "Existing corpus_report.json",
        "aggregation_seconds": elapsed,
        "training_bytes": data.get("training_bytes", 0),
        "training_documents": data.get(
            "training_documents", 0
        ),
        "validation_documents": data.get(
            "validation_documents", 0
        ),
        "training_mb_per_second": (
            data.get("training_bytes", 0)
            / elapsed / 1_000_000
        ),
        "segments_per_second": (
            data.get("total_segments", 0) / elapsed
        ),
        "documents_per_second": (
            data.get("total_documents", 0) / elapsed
        ),
    }


# ============================================================
# Reference trainer instrumentation
# ============================================================

def benchmark_reference(sample):

    from reference_bpe import ReferenceBPE

    trainer = ReferenceBPE(NUM_MERGES)

    original = trainer.get_pairwise_stats

    pair_count_times = []
    merge_starts = []

    initial_pairs = 0

    def timed_pair_count(sequences):

        nonlocal initial_pairs

        start = time.perf_counter()

        merge_starts.append(start)

        counts = original(sequences)

        elapsed = time.perf_counter() - start

        pair_count_times.append(elapsed)

        if len(pair_count_times) == 1:
            initial_pairs = len(counts)

        if len(pair_count_times) % 25 == 0:
            print(
                f"Reference: "
                f"{len(trainer.merges)}/{NUM_MERGES}",
                flush=True
            )

        return counts

    trainer.get_pairwise_stats = timed_pair_count

    start = time.perf_counter()

    merges = trainer.train(sample)

    end = time.perf_counter()

    completed = len(merges)

    # Each pair-count invocation marks the beginning
    # of a complete reference merge iteration.

    boundaries = merge_starts + [end]

    latencies = [
        boundaries[i + 1] - boundaries[i]
        for i in range(completed)
    ]

    initialization = (
        merge_starts[0] - start
        if merge_starts else end - start
    )

    return merges, {
        "initialization_seconds": initialization,
        "initial_pair_count_seconds": (
            pair_count_times[0]
            if pair_count_times else 0
        ),
        "initial_distinct_pairs": initial_pairs,
        "total_pair_count_seconds": sum(
            pair_count_times
        ),
        "merging_seconds": sum(latencies),
        "training_seconds": end - start,
        "merge_latency": latency_stats(latencies),
        "merge_times_seconds": latencies,
    }


# ============================================================
# Optimized trainer instrumentation
# ============================================================

def benchmark_optimized(sample):

    from training.optimized_bpe import OptimizedBPE

    trainer = OptimizedBPE(NUM_MERGES)

    original_select = trainer.select_pair
    original_apply = trainer.apply_merge

    selection_times = []
    application_times = []
    merge_starts = []

    replacements = 0

    def timed_select():

        start = time.perf_counter()

        merge_starts.append(start)

        selected = original_select()

        selection_times.append(
            time.perf_counter() - start
        )

        return selected

    def timed_apply(pair, new_id):

        nonlocal replacements

        start = time.perf_counter()

        count = original_apply(pair, new_id)

        application_times.append(
            time.perf_counter() - start
        )

        replacements += count

        return count

    trainer.select_pair = timed_select
    trainer.apply_merge = timed_apply

    start = time.perf_counter()

    trainer.initialize(sample)

    initialization = time.perf_counter() - start

    initial_pairs = len(trainer.pair_counts)
    initial_payload = trainer.memory_bytes()

    merge_start = time.perf_counter()

    merges = trainer.train()

    end = time.perf_counter()

    completed = len(merges)

    boundaries = merge_starts + [end]

    latencies = [
        boundaries[i + 1] - boundaries[i]
        for i in range(completed)
    ]

    return merges, {
        "initialization_seconds": initialization,
        "initial_pair_count_seconds": None,
        "initial_distinct_pairs": initial_pairs,
        "pair_selection_seconds": sum(selection_times),
        "merge_application_seconds": sum(
            application_times
        ),
        "merging_seconds": end - merge_start,
        "training_seconds": end - start,
        "initial_array_payload_bytes": initial_payload,
        "final_array_payload_bytes": (
            trainer.memory_bytes()
        ),
        "physical_replacements": replacements,
        "remaining_live_tokens": trainer.live_tokens,
        "merge_latency": latency_stats(latencies),
        "merge_times_seconds": latencies,
    }


# ============================================================
# Isolated benchmark worker
# ============================================================

def run_worker(implementation, run_id, profile=False):

    # Only load the sample created by this workbench.
    with SAMPLE_FILE.open("rb") as file:
        sample = pickle.load(file)

    monitor = MemoryMonitor()

    benchmark = (
        benchmark_reference
        if implementation == "reference"
        else benchmark_optimized
    )

    profiler = cProfile.Profile() if profile else None

    monitor.start()

    try:
        if profiler:
            profiler.enable()

        merges, metrics = benchmark(sample)

    finally:
        if profiler:
            profiler.disable()

        monitor.stop()

    completed = len(merges)

    metrics.update(monitor.report())

    metrics.update({
        "implementation": implementation,
        "run_id": run_id,
        "profiled": profile,
        "segments": len(sample),
        "requested_merges": NUM_MERGES,
        "completed_merges": completed,
        "vocab_size": 256 + completed,
        "merges_per_second": (
            completed
            / max(metrics["merging_seconds"], 1e-9)
        ),
        "merge_sha256": merge_hash(merges),
    })

    prefix = f"{implementation}_{run_id}"

    merge_file = RESULTS / f"{prefix}_merges.json"

    write_json(
        merge_file,
        ordered_merges(merges)
    )

    metrics["merge_artifact_bytes"] = (
        merge_file.stat().st_size
    )

    write_json(
        RESULTS / f"{prefix}_metrics.json",
        metrics
    )

    if profiler:
        with (
            RESULTS / f"{prefix}_profile.txt"
        ).open("w", encoding="utf-8") as file:

            pstats.Stats(
                profiler,
                stream=file
            ).strip_dirs().sort_stats(
                "cumulative"
            ).print_stats(50)

    print(
        f"\n{implementation}: "
        f"{completed} merges completed"
    )

    print(
        f"Training time: "
        f"{metrics['training_seconds']:.3f}s"
    )

    print(
        f"Peak RSS: "
        f"{metrics['sampled_peak_rss_mib']:.2f} MiB"
    )


# ============================================================
# Tokenization equivalence
# ============================================================

def validate_tokenizations(reference, optimized):

    from tokenizer import TesseraTokenizer

    def make_tokenizer(rows):

        merges = {
            (left, right): idx
            for left, right, idx in rows
        }

        size = 256 + len(merges)

        return TesseraTokenizer(
            merges=merges,
            special_tokens={
                "<|pad|>": size,
                "<|bos|>": size + 1,
                "<|eos|>": size + 2,
            },
            vocab_size=size + 3
        )

    ref = make_tokenizer(reference)
    opt = make_tokenizer(optimized)

    cases = [
        "",
        "Hello, world!",
        "aaaaaaa",
        "banana banana banana",
        "   leading and trailing   ",
        "\n\n\tHello\r\nWorld",
        "1234567890 2026-12-23",
        "def factorial(n):\n    return n * 2",
        "https://example.com/path?q=123",
        "C:\\Users\\Tessera\\tokenizer.py",
        "नमस्ते दुनिया",
        "你好世界",
        "తెలుగు భాష",
        "こんにちは世界",
        "😀🚀🔥",
        "∫ x² dx = x³/3 + C",
        "hello\u0301",
        "A" * 10000,
        "<|eos|>",
    ]

    results = []

    for text in cases:

        ref_ids = ref.encode(text)
        opt_ids = opt.encode(text)

        results.append({
            "text_preview": text[:80],
            "equal_tokenizations": ref_ids == opt_ids,
            "reference_roundtrip": (
                ref.decode(ref_ids) == text
            ),
            "optimized_roundtrip": (
                opt.decode(opt_ids) == text
            ),
        })

    # Also compare actual sampled training segments.

    with SAMPLE_FILE.open("rb") as file:
        sample = pickle.load(file)

    rng = random.Random(SEED)

    selected = rng.sample(
        sample,
        min(1000, len(sample))
    )

    segment_matches = sum(
        ref.encode_segment(sequence)
        == opt.encode_segment(sequence)
        for sequence, _ in selected
    )

    return {
        "text_cases": len(cases),
        "text_cases_passed": sum(
            all([
                row["equal_tokenizations"],
                row["reference_roundtrip"],
                row["optimized_roundtrip"],
            ])
            for row in results
        ),
        "real_segments_tested": len(selected),
        "real_segments_matched": segment_matches,
        "details": results,
    }


# ============================================================
# Comparison and report generation
# ============================================================

def compare_results():

    implementations = {}

    for implementation in ("reference", "optimized"):

        runs = [
            json.loads(
                (
                    RESULTS
                    / f"{implementation}_{i}_metrics.json"
                ).read_text(encoding="utf-8")
            )
            for i in range(1, REPEATS + 1)
        ]

        implementations[implementation] = {
            "runs": runs,
            "median_training_seconds": statistics.median(
                row["training_seconds"]
                for row in runs
            ),
            "median_merges_per_second": statistics.median(
                row["merges_per_second"]
                for row in runs
            ),
            "maximum_sampled_peak_rss_mib": max(
                row["sampled_peak_rss_mib"]
                for row in runs
            ),
            "deterministic": (
                len({
                    row["merge_sha256"]
                    for row in runs
                }) == 1
            ),
        }

    reference = implementations["reference"]
    optimized = implementations["optimized"]

    ref_merges = json.loads(
        (RESULTS / "reference_1_merges.json")
        .read_text(encoding="utf-8")
    )

    opt_merges = json.loads(
        (RESULTS / "optimized_1_merges.json")
        .read_text(encoding="utf-8")
    )

    matching_prefix = 0

    for a, b in zip(ref_merges, opt_merges):
        if a != b:
            break

        matching_prefix += 1

    speedup = (
        reference["median_training_seconds"]
        / optimized["median_training_seconds"]
    )

    tokenization = validate_tokenizations(
        ref_merges,
        opt_merges
    )

    correctness = {
        "exact_merge_order_match": (
            ref_merges == opt_merges
        ),
        "matching_merge_prefix": matching_prefix,
        "reference_deterministic": (
            reference["deterministic"]
        ),
        "optimized_deterministic": (
            optimized["deterministic"]
        ),
        "all_requested_merges_completed": all(
            row["completed_merges"] == NUM_MERGES
            for implementation in implementations.values()
            for row in implementation["runs"]
        ),
        "tokenization": tokenization,
    }

    passed = (
        correctness["exact_merge_order_match"]
        and correctness["reference_deterministic"]
        and correctness["optimized_deterministic"]
        and correctness["all_requested_merges_completed"]
        and tokenization["text_cases_passed"]
        == tokenization["text_cases"]
        and tokenization["real_segments_matched"]
        == tokenization["real_segments_tested"]
    )

    report = {
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(),
            "total_ram_mib": (
                psutil.virtual_memory().total / MIB
            ),
        },
        "configuration": {
            "segments": NUM_SEGMENTS,
            "merges": NUM_MERGES,
            "seed": SEED,
            "repeats": REPEATS,
        },
        "preprocessing": preprocessing_report(),
        "implementations": implementations,
        "comparison": {
            "training_speedup": speedup,
            "training_time_reduction_percent": (
                1 - 1 / speedup
            ) * 100,
            "throughput_multiplier": (
                optimized["median_merges_per_second"]
                / reference["median_merges_per_second"]
            ),
            "sampled_peak_rss_reduction_percent": (
                1
                - optimized["maximum_sampled_peak_rss_mib"]
                / reference["maximum_sampled_peak_rss_mib"]
            ) * 100,
        },
        "correctness": correctness,
        "passed": passed,
    }

    write_json(RESULTS / "benchmark_report.json", report)

    lines = [
        "# Tessera-BPE Large Benchmark",
        "",
        f"- Unique segments: {NUM_SEGMENTS:,}",
        f"- Requested merges: {NUM_MERGES:,}",
        f"- Runs per trainer: {REPEATS}",
        f"- Seed: {SEED}",
        "",
        "| Metric | Reference | Optimized |",
        "|---|---:|---:|",
    ]

    for key, label in [
        ("median_training_seconds", "Training time (s)"),
        ("median_merges_per_second", "Merges/s"),
        (
            "maximum_sampled_peak_rss_mib",
            "Sampled peak RSS (MiB)"
        ),
    ]:
        lines.append(
            f"| {label} | "
            f"{reference[key]:.3f} | "
            f"{optimized[key]:.3f} |"
        )

    lines.extend([
        "",
        f"- Training speedup: {speedup:.2f}x",
        f"- Matching merge prefix: {matching_prefix}",
        f"- Exact merge match: {ref_merges == opt_merges}",
        f"- Reference deterministic: {reference['deterministic']}",
        f"- Optimized deterministic: {optimized['deterministic']}",
        f"- Overall correctness: {'PASS' if passed else 'FAIL'}",
        "",
        "## Limitations",
        "",
        "- Peak RSS is sampled, not an exact OS high-water mark.",
        "- Optimized initialization includes pair counting and indexing.",
        "- Historical preprocessing was not rerun.",
        "- Rust was not benchmarked.",
        "- Profiling runs are excluded from timing comparisons.",
    ])

    (RESULTS / "benchmark_report.md").write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print("\n" + "\n".join(lines))

    return passed


# ============================================================
# Main controller
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--worker",
        choices=["reference", "optimized"]
    )

    parser.add_argument(
        "--run-id",
        default="1"
    )

    parser.add_argument(
        "--profile",
        action="store_true"
    )

    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)

    if args.worker:
        run_worker(
            args.worker,
            args.run_id,
            args.profile
        )
        return

    build_sample()

    script = str(Path(__file__).resolve())

    # Alternate implementations to reduce systematic
    # ordering and machine-temperature bias.

    for run_id in range(1, REPEATS + 1):

        order = (
            ("reference", "optimized")
            if run_id % 2
            else ("optimized", "reference")
        )

        for implementation in order:

            print(
                f"\n{'=' * 60}\n"
                f"{implementation.upper()} "
                f"RUN {run_id}/{REPEATS}\n"
                f"{'=' * 60}",
                flush=True
            )

            environment = os.environ.copy()
            environment["PYTHONHASHSEED"] = str(
                SEED + run_id
            )

            subprocess.run(
                [
                    sys.executable,
                    script,
                    "--worker",
                    implementation,
                    "--run-id",
                    str(run_id),
                ],
                check=True,
                env=environment
            )

    passed = compare_results()

    if args.profile:

        for implementation in (
            "reference", "optimized"
        ):

            subprocess.run(
                [
                    sys.executable,
                    script,
                    "--worker",
                    implementation,
                    "--run-id",
                    "profile",
                    "--profile",
                ],
                check=True
            )

    print(f"\nResults saved to:\n{RESULTS}")

    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
