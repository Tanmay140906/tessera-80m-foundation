# Tessera-LM — Tokenizer and Data Pipeline Status Report

**Status:** Tokenizer trained; structural artifact validation passed; production corpus encoding and end-to-end validation pending.

## 1. Executive summary

Tessera-LM now has a dataset acquisition and cleaning pipeline, an independently trained byte-level BPE tokenizer, a reference trainer, an optimized trainer, a serialized 32,000-token vocabulary, and an encoder/decoder implementation. Approximately 7.3 GB of source data was processed. The optimized BPE trainer completed 31,741 merges in 378.05 seconds, with total initialization and merging time of 570.78 seconds (9 min 31 s). All 26 reported reference-comparison tests passed. The tokenizer artifact was additionally inspected directly for this report.

## 2. Dataset acquisition and cleaning

Corpus sources: FineWeb-Edu, Cosmopedia v2, English Wikipedia, Project Gutenberg and Python educational text. Individual source sizes and dataset revisions are not available in the evidence used for this report.

| Metric | Value |
|---|---:|
| Bytes read (including input framing/overhead) | 7,299,745,046 (7.300 GB) |
| Input text bytes | 7,276,064,760 (7.276 GB) |
| Kept text bytes | 7,261,634,228 (7.262 GB) |
| Text bytes removed | 14,430,532 (14.43 MB) |
| Text retained | 99.8017% |
| Text removed | 0.1983% |
| Input documents | 1,691,449 |
| Kept documents | 1,688,162 |
| Documents removed | 3,287 (0.1943%) |
| Documents retained | 99.8057% |
| Exact duplicates | 3,264 (0.1930% of input documents) |
| Other document removals (inferred by subtraction) | 23 |
| Exact duplicates as share of removals | 99.30% |

GB and MB above use decimal units. The cleaned shards, manifest, configuration, index and cleaning report were produced. The low rejection rate describes the cleaning outcome; it does not independently establish dataset quality, absence of near-duplicates, licensing compliance or absence of evaluation contamination. Exact reasons for the remaining 23 removals were not verified.

## 3. Tokenizer specification

| Property | Value |
|---|---|
| Name / version | Tessera-BPE / 1.0.0 |
| Algorithm | Byte-level BPE, independently trained, cl100k-inspired pre-tokenization |
| Text encoding | UTF-8 |
| Normalization | None |
| Total vocabulary | 32,000 IDs |
| Base byte tokens | 256 (IDs 0–255; 0.8%) |
| Learned merge tokens | 31,741 (IDs 256–31,996; 99.1906%) |
| Special tokens | 3 (0.009375%) |
| Padding | `<|pad|>` = 31997 |
| Beginning of sequence | `<|bos|>` = 31998 |
| End of sequence | `<|eos|>` = 31999 |
| Unknown token | Not required for valid UTF-8 input |
| Serialized artifact | `tokenization/artifacts/tokenizer.json` |
| Artifact size | 2,635,798 bytes (2.636 MB / 2.514 MiB) |

Regex pre-tokenization separates letter runs, contractions, numbers (up to three digits), punctuation and whitespace while preserving text. Training uses weighted adjacent-pair counts over aggregated segments, deterministic tie-breaking and non-overlapping replacements. The encoder applies learned merges by rank; the decoder reconstructs bytes and decodes UTF-8. BOS/EOS insertion is optional in the encoder; the corpus boundary policy still needs verification. No special end-of-line token is defined in the artifact.

## 4. Engineering work and optimizations

The initial reference implementation provides a straightforward correctness baseline. The earlier optimized Python implementation indexed pairs by affected sequence, but recounted adjacent pairs across whole affected sequences after each merge. This became a bottleneck on the full corpus.

The replacement trainer uses:

- **Frequency aggregation:** identical pre-tokenized byte sequences are represented once with a frequency weight, preserving their contribution to pair counts.
- **Occurrence-level indexing:** each active pair occurrence is indexed through intrusive doubly linked lists, rather than searching or recounting whole affected sequences.
- **Incremental local updates:** remove only edges destroyed by a merge and add newly created edges. For `A B C D E` with `B C -> X`, remove `AB`, `BC`, `CD` and add `AX`, `XD`; unaffected edges remain unchanged.
- **Compact typed arrays:** token IDs use 16-bit storage; links and sequence IDs use 32-bit storage; frequencies use 64-bit storage. Positions are reused rather than rebuilding sequences.
- **Packed pair keys:** two 16-bit token IDs form one integer key.
- **Priority queue:** a lazy max-frequency heap with deterministic pair ordering, stale-entry rejection and periodic rebuilding avoids a full global pair scan each merge.
- **Overlap handling:** repeated identical tokens are merged left-to-right without overlapping replacements.
- **Checkpoint support:** the supplied trainer implementation includes local checkpoint/resume logic; recovery behavior has not been independently tested.

The algorithm changes bookkeeping rather than the BPE objective. Local edge updates have constant work per replacement, excluding dictionary/heap operations and repeated-run traversal. Total merge cost still depends on occurrence count and heap maintenance.

## 5. Full tokenizer training metrics

| Metric | Reported result |
|---|---:|
| Frequency aggregation runtime | Approximately 1 hour |
| Input aggregated segments | 6,636,620 |
| Retained segments for merging | 6,636,520 |
| Skipped segments | 100 (0.00151%) |
| Initial stored token positions | 65,878,259 |
| Mean positions per retained segment | 9.93 |
| Initial distinct adjacent pairs | 22,025 |
| Initialization throughput | Approximately 34,441 segments/s |
| Initialization time | 192.72 s (3 min 13 s) |
| Learned merges | 31,741 / 31,741 (100%) |
| Merging time | 378.05 s (6 min 18 s) |
| Average merging throughput | 83.96 merges/s |
| Average time per merge | 11.91 ms |
| Observed short-term throughput | Up to approximately 700 merges/s (user observation) |
| Total trainer time | 570.78 s (9 min 31 s) |
| Initialization share of trainer time | 33.76% |
| Merging share of trainer time | 66.24% |
| Compact array payload | 1,502,413,858 bytes (1,432.81 MiB / 1.399 GiB) |
| Available RAM reported by user | Approximately 6.2 GB |

The 65.88 million positions represent stored aggregated sequences, not the total number of corpus tokens. Array payload is calculated as 22 bytes per position plus 8 bytes per retained sequence; it excludes Python dictionaries, heap, spare capacity and runtime overhead. Peak process RAM was not measured. Aggregation is separate from trainer time; combined reported aggregation and training took roughly 1 hour 10 minutes, excluding acquisition and cleaning.

## 6. Performance improvement

| Baseline | Optimized | Throughput multiplier | Throughput increase | Time per merge reduction |
|---|---:|---:|---:|---:|
| 0.33 merges/s (earlier reported estimate) | 83.96 merges/s | 254.4x | 25,342% | 99.607% |
| 14 s/merge (observed stalled full-corpus run; ~0.0714 merges/s) | 11.91 ms/merge | 1,175.4x | 117,444% | 99.915% |

At a constant 0.33 merges/s, 31,741 merges would take approximately 26.72 hours. At a constant 14 seconds per merge, they would take approximately 123.44 hours (5.14 days). The actual optimized merging stage took 6.30 minutes.

These are illustrative comparisons and extrapolations, not controlled end-to-end benchmarks. The earlier run was stopped, its throughput could vary by merge rank, and the two reported baselines are distinct observations. No measured peak-memory reduction or controlled speedup is claimed. The 83.96 merges/s value comes from the reported full-run log, rather than the rounded 83.3 merges/s in the Git commit message.

## 7. Correctness and artifact validation

### Reference comparison tests

The supplied validation log was inspected for this report: 26 passing tests and 2,060 matching merge decisions. Six targeted cases and 20 randomized trials were reported. Tests cover overlapping pairs, frequency weighting, ties, empty/single-byte cases, Unicode and whitespace. The suite compares ordered merge results against a full-recount reference; deterministic repeat checks were part of the supplied test design.

### Direct artifact inspection

The uploaded `tokenizer.json` was parsed and checked during report preparation:

- 31,741 learned merges and 31,997 ordinary vocabulary entries.
- All merge IDs are consecutive and each parent ID exists before its child is created.
- No duplicate merge pairs.
- Reconstructed byte vocabulary exactly matches every serialized hexadecimal vocabulary entry.
- All 31,997 ordinary byte representations are unique.
- Three special IDs complete the declared 32,000-token vocabulary without ID overlap.

These checks establish structural consistency of the saved artifact, not proof that every full-corpus merge was globally optimal. Full encoder/decoder execution and real-corpus reference comparison remain pending.

## 8. Repository and deliverables

The source pipeline has been organized and the user reports GitHub setup complete. Raw data, cleaned shards, rejected records, SQLite index, aggregation intermediates and tokenized corpora are excluded from source control; the trained tokenizer artifact is retained. The final remote repository contents were not independently inspected.

Key deliverables: acquisition scripts, cleaning scripts and reports, pre-tokenizer, sequence-frequency aggregation, reference and optimized BPE trainers, tokenizer JSON, encoder/decoder implementation, validation scripts and corpus tokenization script.

## 9. Remaining work before model pretraining

1. Compare optimized and reference trainers on a representative real-corpus subset (for example, 10,000 aggregated segments and 500 merges).
2. Execute encoder/decoder round-trip tests on multilingual text, whitespace, code, punctuation, emoji and special-token handling. Define behavior for incomplete UTF-8 during generation.
3. Measure encoder throughput, bytes per token, tokens per document, compression by source and peak RAM. Do not infer corpus token count from stored BPE positions.
4. Confirm document-boundary policy and tokenize the cleaned corpus into training-ready shards; verify token ID ranges, counts and shard integrity.
5. Define reproducible train/validation splits, sequence packing, dataset manifests and sampling policy; check licensing and contamination as appropriate.
6. Implement and validate the model and training loop, then run a small overfit/smoke test before full pretraining.

## 10. Next milestone: Tessera-LM v0.1

The planned model is a decoder-only Transformer with approximately 41.5M parameters, 32,000-token vocabulary, 2,048-token context, 8 blocks, hidden dimension 512, 8 query heads and 4 KV heads, RoPE, pre-norm RMSNorm, SwiGLU (intermediate dimension 1,024) and tied embeddings. The planned training target is approximately 2B tokens; actual available token count has not yet been measured. Model architecture and pretraining are planned, not claimed complete.

## Evidence and limitations

Dataset and full-run metrics are taken from previously reported project logs; the complete raw cleaning report and full training log were not re-opened for this report. The uploaded tokenizer JSON and validation log were directly inspected. Model targets come from `architecture.md`; pipeline scope comes from `tessera_lm_full_pipeline_to_pretraining.md`. Percentages and extrapolations are derived from the reported counts and timings. The report distinguishes observed, calculated, planned and unverified results; no additional training or corpus encoding was performed.
