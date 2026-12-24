import argparse
import hashlib
import json
import multiprocessing as mp
import os
import random
import statistics
import struct
import sys
import threading
import time

from functools import lru_cache
from pathlib import Path

import psutil


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from tokenizer import TesseraTokenizer
from encoder import encode_hybrid


ARTIFACT = ROOT / "artifacts" / "tokenizer.json"

CORPUS_DIR = ROOT.parent / "cleaned_v2" / "shards"

REPORT_PATH = ROOT / "benchmarks" / "encoder_benchmark_report.json"

CORPUS_BYTES = 7_261_634_228

THRESHOLDS = [8, 16, 32, 64, 128]

SEED = 42


# ---------------------------------------------------------
# Corpus sampling
# ---------------------------------------------------------

def sample_corpus(target_bytes, seed=SEED):

    rng = random.Random(seed)

    shards = sorted(CORPUS_DIR.rglob("*.jsonl"))

    if not shards:
        raise FileNotFoundError(
            f"No JSONL shards found in {CORPUS_DIR}"
        )

    rng.shuffle(shards)

    documents = []
    total_bytes = 0

    # Spread sampling across different shards
    selected_shards = shards[:min(64, len(shards))]

    bytes_per_shard = max(
        1,
        target_bytes // len(selected_shards)
    )

    print(
        f"Sampling from {len(selected_shards)} shards...",
        flush=True
    )

    for shard in selected_shards:

        shard_bytes = 0

        with shard.open(
            "r",
            encoding="utf-8"
        ) as f:

            for line in f:

                if not line.strip():
                    continue

                record = json.loads(line)

                if isinstance(record, str):
                    text = record

                else:
                    text = record.get("text")

                if not isinstance(text, str):
                    continue

                size = len(text.encode("utf-8"))

                if size == 0:
                    continue

                documents.append(text)

                total_bytes += size
                shard_bytes += size

                if shard_bytes >= bytes_per_shard:
                    break

        if total_bytes >= target_bytes:
            break

    if not documents:
        raise RuntimeError(
            "No valid documents sampled"
        )

    rng.shuffle(documents)

    return documents, total_bytes


# ---------------------------------------------------------
# Process memory monitoring
# ---------------------------------------------------------

class MemoryMonitor:

    def __init__(self):

        self.process = psutil.Process(os.getpid())

        self.baseline = (
            self.process.memory_info().rss
        )

        self.peak = self.baseline

        self.stop_event = threading.Event()

        self.thread = threading.Thread(
            target=self._monitor,
            daemon=True
        )

    def _monitor(self):

        while not self.stop_event.is_set():

            rss = self.process.memory_info().rss

            self.peak = max(self.peak, rss)

            self.stop_event.wait(0.02)

    def start(self):

        self.thread.start()

    def stop(self):

        self.stop_event.set()

        self.thread.join()

        self.peak = max(
            self.peak,
            self.process.memory_info().rss
        )

    def report(self):

        mib = 1024 ** 2

        return {
            "baseline_rss_mib": self.baseline / mib,
            "peak_rss_mib": self.peak / mib,
            "additional_rss_mib": (
                self.peak - self.baseline
            ) / mib
        }


# ---------------------------------------------------------
# Encoder configuration
# ---------------------------------------------------------

def configure_encoder(
    tokenizer,
    implementation,
    threshold
):

    cache_size = (
        tokenizer.cached_encode_segment
        .cache_info()
    )

    cache_size = (
        tokenizer.cached_encode_segment
        .cache_parameters()["maxsize"]
    )

    if implementation == "reference":

        tokenizer.encode_segment = (
            tokenizer.encode_segment_reference
        )

    elif implementation == "hybrid":

        def optimized(segment):

            return encode_hybrid(
                segment=segment,
                merges=tokenizer.merges,
                byte_to_id=tokenizer.byte_to_id,
                heap_threshold=threshold
            )

        tokenizer.encode_segment = optimized

    else:

        raise ValueError(
            f"Unknown implementation: {implementation}"
        )

    tokenizer.cached_encode_segment = lru_cache(
        maxsize=cache_size
    )(tokenizer.encode_segment)


# ---------------------------------------------------------
# Exact token sequence verification
# ---------------------------------------------------------

def hash_tokens(tokenizer, documents):

    digest = hashlib.sha256()

    token_count = 0

    for text in documents:

        ids = tokenizer.encode(text)

        token_count += len(ids)

        # Include document boundaries in the hash
        digest.update(
            struct.pack("<Q", len(ids))
        )

        if ids:

            digest.update(
                struct.pack(
                    f"<{len(ids)}H",
                    *ids
                )
            )

    return {
        "sha256": digest.hexdigest(),
        "tokens": token_count
    }


# ---------------------------------------------------------
# Timed encoding pass
# ---------------------------------------------------------

def timed_pass(
    tokenizer,
    documents,
    total_bytes,
    mode
):

    if mode == "cold":

        tokenizer.clear_cache()

    before = tokenizer.cache_info()

    monitor = MemoryMonitor()

    monitor.start()

    start = time.perf_counter()

    total_tokens = 0

    for text in documents:

        ids = tokenizer.encode(text)

        total_tokens += len(ids)

    elapsed = time.perf_counter() - start

    monitor.stop()

    after = tokenizer.cache_info()

    hits = after.hits - before.hits

    misses = after.misses - before.misses

    requests = hits + misses

    mb_per_second = (
        total_bytes / 1_000_000 / elapsed
    )

    return {
        "seconds": elapsed,

        "documents": len(documents),

        "input_bytes": total_bytes,

        "tokens": total_tokens,

        "documents_per_second": (
            len(documents) / elapsed
        ),

        "tokens_per_second": (
            total_tokens / elapsed
        ),

        "mb_per_second": mb_per_second,

        "bytes_per_token": (
            total_bytes / total_tokens
        ),

        "cache_hits": hits,

        "cache_misses": misses,

        "cache_hit_rate_percent": (
            100 * hits / requests
            if requests else 0
        ),

        "cache_size": after.currsize,

        "estimated_corpus_hours": (
            CORPUS_BYTES
            / 1_000_000
            / mb_per_second
            / 3600
        ),

        **monitor.report()
    }


# ---------------------------------------------------------
# Isolated benchmark worker
# ---------------------------------------------------------

def benchmark_worker(
    implementation,
    threshold,
    documents,
    total_bytes,
    repeats,
    queue
):

    try:

        tokenizer = TesseraTokenizer.load(
            ARTIFACT
        )

        configure_encoder(
            tokenizer,
            implementation,
            threshold
        )

        cold_results = []

        warm_results = []

        for repeat in range(repeats):

            cold = timed_pass(
                tokenizer,
                documents,
                total_bytes,
                mode="cold"
            )

            cold_results.append(cold)

            warm = timed_pass(
                tokenizer,
                documents,
                total_bytes,
                mode="warm"
            )

            warm_results.append(warm)

        # Correctness hashing is outside timed passes
        tokenizer.clear_cache()

        verification = hash_tokens(
            tokenizer,
            documents
        )

        queue.put({
            "status": "success",

            "implementation": implementation,

            "threshold": threshold,

            "cold_runs": cold_results,

            "warm_runs": warm_results,

            "verification": verification
        })

    except Exception:

        import traceback

        queue.put({
            "status": "error",
            "traceback": traceback.format_exc()
        })


# ---------------------------------------------------------
# Isolated process execution
# ---------------------------------------------------------

def run_benchmark(
    implementation,
    threshold,
    documents,
    total_bytes,
    repeats
):

    context = mp.get_context("spawn")

    queue = context.Queue()

    process = context.Process(
        target=benchmark_worker,

        args=(
            implementation,
            threshold,
            documents,
            total_bytes,
            repeats,
            queue
        )
    )

    process.start()

    result = queue.get()

    process.join()

    if result["status"] != "success":

        raise RuntimeError(
            result["traceback"]
        )

    return result


# ---------------------------------------------------------
# Statistical summaries
# ---------------------------------------------------------

def summarize_runs(runs):

    fields = [
        "seconds",
        "documents_per_second",
        "tokens_per_second",
        "mb_per_second",
        "bytes_per_token",
        "cache_hit_rate_percent",
        "cache_size",
        "baseline_rss_mib",
        "peak_rss_mib",
        "additional_rss_mib",
        "estimated_corpus_hours"
    ]

    summary = {}

    for field in fields:

        values = [
            run[field]
            for run in runs
        ]

        summary[field] = {
            "median": statistics.median(values),
            "minimum": min(values),
            "maximum": max(values)
        }

    return summary


def summarize_result(result):

    result["cold_summary"] = summarize_runs(
        result["cold_runs"]
    )

    result["warm_summary"] = summarize_runs(
        result["warm_runs"]
    )

    return result


def compare(reference, candidate, mode):

    baseline = reference[
        f"{mode}_summary"
    ]

    optimized = candidate[
        f"{mode}_summary"
    ]

    baseline_time = baseline[
        "seconds"
    ]["median"]

    optimized_time = optimized[
        "seconds"
    ]["median"]

    baseline_speed = baseline[
        "mb_per_second"
    ]["median"]

    optimized_speed = optimized[
        "mb_per_second"
    ]["median"]

    baseline_ram = baseline[
        "peak_rss_mib"
    ]["median"]

    optimized_ram = optimized[
        "peak_rss_mib"
    ]["median"]

    return {
        "speedup": (
            baseline_time / optimized_time
        ),

        "time_reduction_percent": (
            100
            * (baseline_time - optimized_time)
            / baseline_time
        ),

        "throughput_improvement_percent": (
            100
            * (optimized_speed - baseline_speed)
            / baseline_speed
        ),

        "ram_change_mib": (
            optimized_ram - baseline_ram
        ),

        "ram_change_percent": (
            100
            * (optimized_ram - baseline_ram)
            / baseline_ram
        )
    }


# ---------------------------------------------------------
# Console reporting
# ---------------------------------------------------------

def print_result(result):

    name = result["implementation"]

    threshold = result["threshold"]

    if threshold is not None:

        name += f" (threshold={threshold})"

    print(f"\n{name}")

    for mode in ["cold", "warm"]:

        summary = result[
            f"{mode}_summary"
        ]

        print(
            f"  {mode.upper():5s} | "
            f"{summary['seconds']['median']:8.3f} s | "
            f"{summary['mb_per_second']['median']:7.3f} MB/s | "
            f"{summary['tokens_per_second']['median']:12,.0f} tok/s | "
            f"RSS {summary['peak_rss_mib']['median']:8.2f} MiB | "
            f"Cache {summary['cache_hit_rate_percent']['median']:6.2f}%"
        )


# ---------------------------------------------------------
# Main benchmark
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--sample-mb",
        type=float,
        default=10
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=3
    )

    parser.add_argument(
        "--thresholds",
        type=int,
        nargs="+",
        default=THRESHOLDS
    )

    args = parser.parse_args()

    if args.sample_mb <= 0 or args.repeats < 1:

        parser.error(
            "Sample size and repetitions must be positive"
        )

    if any(t < 2 for t in args.thresholds):

        parser.error(
            "Heap thresholds must be at least 2"
        )

    target_bytes = int(
        args.sample_mb * 1_000_000
    )

    documents, total_bytes = sample_corpus(
        target_bytes
    )

    print("\nTessera Encoder Benchmark")

    print("=" * 70)

    print(
        f"Documents: {len(documents):,}"
    )

    print(
        f"Sample size: {total_bytes / 1_000_000:.3f} MB"
    )

    print(
        f"Repetitions: {args.repeats}"
    )

    print(
        f"Thresholds: {args.thresholds}"
    )

    print("\nRunning reference encoder...")

    reference = summarize_result(
        run_benchmark(
            "reference",
            None,
            documents,
            total_bytes,
            args.repeats
        )
    )

    print_result(reference)

    reference_hash = reference[
        "verification"
    ]["sha256"]

    candidates = []

    for threshold in args.thresholds:

        print(
            f"\nRunning hybrid encoder "
            f"with threshold={threshold}..."
        )

        result = summarize_result(
            run_benchmark(
                "hybrid",
                threshold,
                documents,
                total_bytes,
                args.repeats
            )
        )

        result["exact_equivalence"] = (
            result["verification"]["sha256"]
            == reference_hash
        )

        result["cold_comparison"] = compare(
            reference,
            result,
            "cold"
        )

        result["warm_comparison"] = compare(
            reference,
            result,
            "warm"
        )

        print_result(result)

        print(
            "  Exact equivalence:",
            result["exact_equivalence"]
        )

        print(
            "  Cold speedup:",
            f"{result['cold_comparison']['speedup']:.3f}x"
        )

        print(
            "  Warm speedup:",
            f"{result['warm_comparison']['speedup']:.3f}x"
        )

        candidates.append(result)

    valid_candidates = [
        candidate
        for candidate in candidates
        if candidate["exact_equivalence"]
    ]

    if not valid_candidates:

        raise RuntimeError(
            "No optimized encoder passed equivalence"
        )

    best_cold = max(
        valid_candidates,
        key=lambda result: result[
            "cold_summary"
        ]["mb_per_second"]["median"]
    )

    best_warm = max(
        valid_candidates,
        key=lambda result: result[
            "warm_summary"
        ]["mb_per_second"]["median"]
    )

    report = {
        "benchmark": "Tessera Encoder Benchmark",

        "sample": {
            "documents": len(documents),
            "bytes": total_bytes,
            "seed": SEED
        },

        "configuration": {
            "repeats": args.repeats,
            "thresholds": args.thresholds,
            "corpus_bytes": CORPUS_BYTES
        },

        "environment": {
            "python": sys.version,
            "platform": sys.platform,
            "logical_cpus": psutil.cpu_count(),
            "total_ram_mib": (
                psutil.virtual_memory().total
                / 1024 ** 2
            )
        },

        "reference": reference,

        "candidates": candidates,

        "best_cold_threshold": (
            best_cold["threshold"]
        ),

        "best_warm_threshold": (
            best_warm["threshold"]
        ),

        "all_candidates_equivalent": all(
            candidate["exact_equivalence"]
            for candidate in candidates
        )
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_PATH.write_text(
        json.dumps(
            report,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 70)

    print("BENCHMARK COMPLETE")

    print("=" * 70)

    print(
        f"Best cold threshold: "
        f"{best_cold['threshold']}"
    )

    print(
        f"Best warm threshold: "
        f"{best_warm['threshold']}"
    )

    print(
        f"Best cold speedup: "
        f"{best_cold['cold_comparison']['speedup']:.3f}x"
    )

    print(
        f"Best warm speedup: "
        f"{best_warm['warm_comparison']['speedup']:.3f}x"
    )

    print(
        f"Estimated full corpus encoding time: "
        f"{best_cold['cold_summary']['estimated_corpus_hours']['median']:.2f} hours"
    )

    print(
        f"All candidates equivalent: "
        f"{report['all_candidates_equivalent']}"
    )

    print(
        f"Report saved to: {REPORT_PATH}"
    )


if __name__ == "__main__":

    mp.freeze_support()

    main()