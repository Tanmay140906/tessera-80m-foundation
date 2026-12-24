# Tessera-LM — Part 1 Engineering Report

**Date:** 24 December 2026\
**Status:** Data preparation, tokenizer development and corpus tokenization complete. Dataset frozen at 1.625B tokens.\
**Overall engineering score:** 9/10 (subjective assessment, not an external benchmark).

## 1. Corpus preparation

Sources: FineWeb-Edu, Cosmopedia v2, English Wikipedia, Project Gutenberg and Python educational material.

| Metric                   | Result        |
| ------------------------ | ------------- |
| Raw bytes read           | 7,299,745,046 |
| Input text               | 7.276 GB      |
| Cleaned text             | 7.262 GB      |
| Text retained            | 99.80%        |
| Input documents          | 1,691,449     |
| Retained documents       | 1,688,162     |
| Removed documents        | 3,287         |
| Exact duplicates removed | 3,264         |
| Document retention       | 99.81%        |

Techniques: standardized JSONL documents, cleaning and filtering, exact deduplication, streaming shards, deterministic document-level train/validation split.

## 2. Custom tokenizer and BPE training

| Specification                   | Result                          |
| ------------------------------- | ------------------------------- |
| Tokenizer                       | Tessera-BPE v1.0.0              |
| Implementation                  | Custom Python byte-level BPE    |
| Vocabulary                      | 32,000 IDs                      |
| Base / learned / special tokens | 256 / 31,741 / 3                |
| Special IDs                     | PAD 31997, BOS 31998, EOS 31999 |
| Encoding / normalization        | UTF-8 / none                    |
| Serialized artifact             | 2.636 MB                        |
| Frequency aggregation           | \~59.50 min                     |
| Unique aggregated segments      | 6,636,620                       |
| Retained mergeable segments     | 6,636,520                       |
| Initial stored positions        | 65,878,259                      |
| Initialization                  | 192.72 s                        |
| Merge stage                     | 378.05 s                        |
| Total trainer runtime           | 570.78 s (9m 31s)               |
| Full-run merge throughput       | 83.96 merges/s                  |
| Average time per merge          | 11.91 ms                        |
| Typed-array payload             | 1.399 GiB (not peak RSS)        |

Techniques: cl100k-inspired regex pre-tokenization, weighted sequence aggregation using SQLite, intrusive occurrence lists, incremental local pair updates, packed pair keys, compact 16/32/64-bit arrays, lazy priority queue with stale-entry rejection and rebuilding, deterministic tie-breaking, non-overlapping merges and checkpoint support.

## 3. Controlled BPE trainer benchmark

10,000 unique segments; 500 merges; two runs per implementation; seed 42.

| Metric                    | Reference | Optimized  |
| ------------------------- | --------- | ---------- |
| Median trainer time       | 52.652 s  | 0.268 s    |
| Median merge throughput   | 9.83/s    | 3,132.70/s |
| Reported sampled peak RSS | 33.67 MiB | 40.08 MiB  |

- **196.76x trainer speedup; 99.49% less runtime.**
- 318.54x merge-stage throughput; 19.05% higher sampled RSS.
- Exact merge order: 500/500; deterministic outputs in both implementations.
- Speedup applies to the controlled subset, not the entire corpus.

## 4. Encoder and decoder

Techniques: direct byte-to-ID lookup, hybrid reference/heap BPE, local neighboring-pair updates, lazy heap invalidation, 100,000-entry LRU cache, compiled regex, iterator/batch APIs, bidirectional vocabulary mappings, strict artifact validation, configurable UTF-8 decoding and raw-byte decoding.

Benchmark: 50.672 MB, 13,602 documents, 11,824,299 tokens per pass, three repetitions per configuration; thresholds 16/32/64 bytes.

| Cold-cache metric | Reference   | Optimized (16 bytes) |
| ----------------- | ----------- | -------------------- |
| Median runtime    | 13.695 s    | 11.988 s             |
| Tokens/s          | 863,422     | 986,362              |
| Text MB/s         | 3.700       | 4.227                |
| Sampled peak RSS  | 152.754 MiB | 152.953 MiB          |
| Cache hit rate    | 96.21%      | 96.21%               |

- **14.24% higher throughput; 12.46% less runtime; 1.142x speedup.**
- Additional sampled RSS: 0.20 MiB (+0.13%).
- Best cold threshold: 16 bytes; best warm threshold: 32 bytes (986,414 tokens/s). Difference between thresholds is small; 16 bytes recommended for streaming.
- All configurations produced matching token-sequence hashes.

## 5. Correctness and testing

| Test suite / check                  | Result                                                          |
| ----------------------------------- | --------------------------------------------------------------- |
| BPE trainer correctness             | 26/26 passed; 2,060 matching merge decisions                    |
| Controlled trainer benchmark        | 500/500 exact merges; 19/19 text and 1,000/1,000 segment checks |
| Vocabulary and artifact tests       | 26/26 passed                                                    |
| Encoder/decoder tests               | 19/19 passed                                                    |
| Combined tokenizer suite            | **45/45 passed in 10.615 s**                                    |
| Vocabulary segment equivalence      | 31,997 ordinary entries checked                                 |
| Random byte / heap / Unicode checks | 2,000 / 1,000 / 500                                             |
| Corpus smoke test                   | 20,000 documents; 9,669,630 tokens; PASS                        |
| Production corpus checks            | PASS (reported successful completion)                           |

Coverage: merge ordering, overlaps, deterministic output, vocabulary reconstruction, invalid artifacts and IDs, Unicode and raw bytes, round trips, special tokens, caching, batch/iterator encoding, split membership, EOS placement, offsets and shard integrity.

## 6. Final production dataset (frozen)

| Metric                  | Total         | Training      | Validation |
| ----------------------- | ------------- | ------------- | ---------- |
| Documents               | 1,688,162     | 1,679,672     | 8,490      |
| Tokens including EOS    | 1,624,743,431 | 1,616,790,448 | 7,952,983  |
| Average tokens/document | 962.43        | 962.56        | 936.75     |
| Token storage (GB)      | 3.24949       | 3.23358       | 0.01591    |

| Storage / dataset metric               | Result        |
| -------------------------------------- | ------------- |
| Ordinary text tokens                   | 1,623,055,269 |
| EOS tokens                             | 1,688,162     |
| Bytes/token including EOS              | 4.4694        |
| Token storage reduction                | **55.25%**    |
| Compression ratio (text / token bytes) | 2.235:1       |
| Document offset storage (calculated)   | \~13.51 MB    |
| Combined token and offset storage      | \~3.263 GB    |
| Committed chunks                       | 85            |

Techniques: single-process streaming, little-endian uint16 token shards, uint64 document offsets, EOS-only boundaries, separate train/validation files, 20,000-document checkpoints, atomic manifest commits, SHA-256 checksums, sampled round trips and on-disk validation. No padding or context packing at this stage.

## 7. Benchmark vs production

| Metric         | Encoder benchmark | Pipeline smoke test | Full production |
| -------------- | ----------------- | ------------------- | --------------- |
| Text processed | 50.672 MB         | 32.067 MB           | 7,261.634 MB    |
| Documents      | 13,602            | 20,000              | 1,688,162       |
| Tokens         | 11,824,299        | 9,669,630           | 1,624,743,431   |
| Runtime        | 11.988 s          | 9.554 s             | 101.99 min      |
| Tokens/s       | 986,362           | 1,012,051           | 265,507         |
| Documents/s    | 1,135             | 2,093               | 275.87          |
| Text MB/s      | 4.227             | 3.356               | 1.187           |
| Bytes/token    | 4.2854            | 3.3162              | 4.4694          |

- Production runtime: **1h 42m**; \~26.9% of benchmark token throughput and \~28.1% of benchmark text throughput.
- Original encoder-only projection: 28.63 min; end-to-end estimate: 35–50 min. Actual runtime was 2.04–2.91x the end-to-end estimate.
- Observed production RAM: \~2.4 GB (user observation, not instrumented peak); instantaneous speed varied roughly 50–800 docs/s.
- Benchmark and production workloads differ; document length, cache behavior and I/O are possible contributors, not confirmed bottlenecks. Benchmark excludes production shard writing and validation.
- Environment: Python 3.12.10, Windows 11, 12 logical CPUs, \~16 GB installed RAM; no GPU or parallel encoder.

## 8. Overall assessment and next phase

| Area                                                | Status   |
| --------------------------------------------------- | -------- |
| Data acquisition and cleaning                       | Complete |
| Custom BPE training and benchmarking                | Complete |
| Vocabulary, encoder, decoder and tests              | Complete |
| Full corpus encoding and storage                    | Complete |
| Transformer implementation                          | Next     |
| DataLoader, training infrastructure and pretraining | Pending  |

**Score: 9/10.** Strong correctness coverage, substantial controlled trainer speedup, compact storage and successful full-corpus execution. Deductions reflect benchmark representativeness, missing production profiling and untested recovery.

The finalized corpus is accepted as-is; the earlier 2B-token planning estimate is retired. Planned model: \~41.5M parameters, 8 decoder blocks, 512 hidden dimension, 2,048 context, GQA, RoPE, RMSNorm, SwiGLU and tied embeddings. Available training tokens per estimated parameter: \~39. Architecture and parameter count remain to be implemented and verified.

## 9. Evidence and limitations

Sources: `status_report_tokenizer.md`, `benchmark_report.json`, `benchmark_summary.md`, `encoder_benchmark_report.json`, `architecture.md`, reported combined unittest output, smoke manifest and final production console output. Decimal MB/GB used unless MiB/GiB specified. Production rates calculated from reported session duration, assuming an uninterrupted run; setup outside the timer is excluded. Final binary files and full manifest were not independently inspected. Actual interruption/recovery, near-duplicate detection, licensing and contamination audits remain unverified. Score is editorial, not a standardized quality rating.