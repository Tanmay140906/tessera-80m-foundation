# Tessera-BPE Large Benchmark

- Unique segments: 10,000
- Requested merges: 500
- Runs per trainer: 2
- Seed: 42

| Metric | Reference | Optimized |
|---|---:|---:|
| Training time (s) | 52.652 | 0.268 |
| Merges/s | 9.835 | 3132.703 |
| Sampled peak RSS (MiB) | 33.668 | 40.082 |

- Training speedup: 196.76x
- Matching merge prefix: 500
- Exact merge match: True
- Reference deterministic: True
- Optimized deterministic: True
- Overall correctness: PASS

## Limitations

- Peak RSS is sampled, not an exact OS high-water mark.
- Optimized initialization includes pair counting and indexing.
- Historical preprocessing was not rerun.
- Rust was not benchmarked.
- Profiling runs are excluded from timing comparisons.