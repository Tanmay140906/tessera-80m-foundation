# Tessera-LM: End-to-End Build Pipeline

## From Custom BPE Tokenizer to Decoder-Only Transformer Pretraining

## Project Objective

Build Tessera-LM from the ground up: a custom byte-level BPE tokenizer,
an efficient corpus-tokenization pipeline, and a decoder-only
Transformer architecture ready for next-token-prediction pretraining.

The pipeline ends when the model, tokenized data, training
configuration, and training infrastructure are validated and ready to
begin pretraining.

### Core Design Decisions

-   **Tokenizer:** Custom byte-level BPE.
-   **Base vocabulary:** 256 byte values, plus explicitly reserved
    special tokens.
-   **Target vocabulary:** 32K or 40K tokens; finalize this before full
    tokenizer training.
-   **Corpus:** The collected training corpus (approximately 8.4 GB in
    the current project).
-   **Training data:** Use a representative subset for development and
    validation, then the full approved corpus for pretraining.
-   **Model:** Decoder-only Transformer trained with causal next-token
    prediction.
-   **Context window:** Select and fix either 1024 or 2048 tokens for
    the first model configuration. Do not mix sequence lengths
    accidentally within a training run.
-   **Embeddings:** No separate embedding model. The token embedding
    matrix is part of the Transformer and is learned jointly during
    pretraining.
-   **Implementation:** Python/PyTorch for the model and orchestration;
    Rust for performance-critical tokenizer components where
    benchmarking justifies it.

------------------------------------------------------------------------

# Phase 1: Corpus Inspection and Preparation

## 1. Inspect the Collected Datasets

-   Identify every dataset and its configuration.
-   Record document counts, file sizes, formats, and storage locations.
-   Inspect the schema and identify the text field for each dataset.
-   Check for missing, empty, malformed, or non-text records.
-   Inspect representative samples from every dataset.
-   Identify language distribution and major content categories.
-   Estimate the total number of documents, characters, words, and
    bytes.
-   Record dataset provenance and applicable usage/licensing
    restrictions.

## 2. Define a Consistent Document Format

-   Convert source records into a common document representation.
-   Keep each document as a distinct logical unit.
-   Preserve useful metadata separately from the text.
-   Normalize line endings consistently.
-   Decide how to handle null bytes, invalid Unicode, control
    characters, and malformed text.
-   Avoid aggressive normalization that could remove meaningful
    distinctions.
-   Preserve code, mathematical notation, punctuation, and multilingual
    text.
-   Define a consistent policy for empty and extremely short documents.

## 3. Clean and Filter the Corpus

-   Remove empty documents.
-   Remove exact duplicate documents.
-   Detect near-duplicates where practical.
-   Filter obvious boilerplate, corrupted records, and unusable text.
-   Apply language identification if language filtering is required.
-   Filter documents using quality heuristics without over-filtering
    useful content.
-   Detect unusually long or repetitive documents.
-   Keep a record of every filtering rule and the number of documents
    removed by it.

## 4. Split the Corpus Before Training

-   Create training, validation, and optional test partitions at the
    document level.
-   Ensure documents do not leak across splits through duplication.
-   Use a deterministic seed and save the split manifest.
-   Keep the validation set separate from tokenizer/model training
    decisions where appropriate.
-   Preserve dataset representation across splits.

## 5. Build a Streaming Data Pipeline

-   Read data incrementally instead of loading the entire corpus into
    RAM.
-   Use buffered file reads and streaming dataset iterators.
-   Process documents in manageable batches.
-   Avoid retaining raw documents after they have been written or
    processed.
-   Add checkpointing so interrupted processing can resume.
-   Track processed-document counts, bytes read, errors, and throughput.
-   Write intermediate outputs incrementally.
-   Use deterministic ordering where reproducibility is required.

### Possible Optimizations

-   Use buffered I/O and appropriately sized read chunks.
-   Parallelize independent file reading and document preprocessing.
-   Use worker processes for CPU-heavy cleaning.
-   Avoid excessive process creation and inter-process data copying.
-   Use memory-mapped files or indexed shards for large intermediate
    datasets.
-   Store compact metadata rather than duplicating full text.
-   Compress archival raw data if storage is a constraint; benchmark
    decompression overhead before using compressed data directly in
    training.
-   Shard the corpus to make retries, parallel processing, and data
    loading easier.

### Deliverables

-   Cleaned and standardized corpus.
-   Dataset manifest.
-   Train/validation/test split manifests.
-   Cleaning statistics and reproducible preprocessing configuration.

------------------------------------------------------------------------

# Phase 2: Design and Implement the BPE Tokenizer

## 6. Define Tokenizer Specifications

-   Finalize the target vocabulary size: 32K or 40K.
-   Define the 256 initial byte tokens.
-   Define the special-token inventory, such as:
    -   `<PAD>` if required by batching.
    -   `<UNK>` only if required by the design; byte-level tokenization
        normally does not need it for arbitrary valid UTF-8 input.
    -   `<BOS>` if the sequence format requires it.
    -   `<EOS>` for document boundaries where appropriate.
    -   Any additional control tokens that the model genuinely needs.
-   Decide whether special tokens are included inside or outside the
    stated vocabulary target.
-   Define the exact ID allocation policy.
-   Define the tokenizer serialization format and version.
-   Define the text normalization and pre-tokenization behavior.
-   Ensure the training and inference implementations use identical
    rules.

## 7. Implement a Basic Byte-Level BPE Trainer

-   Convert each input text segment into UTF-8 bytes.
-   Represent each byte as one of the 256 initial byte tokens.
-   Count frequencies of adjacent token pairs across the training
    corpus.
-   Multiply pair contributions by the frequency of repeated
    sequences/documents where applicable.
-   Identify the most frequent eligible pair.
-   Merge occurrences of the selected pair according to a clearly
    defined non-overlapping replacement rule.
-   Assign a new token ID to the merged token.
-   Update the token sequence representation.
-   Repeat until the target number of merge operations or vocabulary
    size is reached.
-   Store every merge in exact training order.
-   Make tie-breaking deterministic so identical inputs and
    configurations produce identical results.

## 8. Implement Pre-tokenization

-   Split text into units before applying BPE.
-   Define rules for:
    -   Whitespace and runs of spaces.
    -   Letters.
    -   Numbers.
    -   Punctuation.
    -   Newlines and other whitespace.
    -   Unicode characters and scripts.
    -   Common contractions and mixed alphanumeric sequences, if
        supported by the chosen pattern.
-   Decide whether leading spaces are attached to following text
    segments or represented separately.
-   Implement the agreed character-category merge restrictions.
-   Implement special handling for spaces consistently.
-   Ensure merges never cross pre-tokenization boundaries.
-   Ensure the same pre-tokenization behavior is used by the trainer and
    encoder.
-   Test behavior on code, URLs, numbers, mathematical expressions, and
    multilingual text.

## 9. Build a Correct Reference BPE Implementation

-   Keep a straightforward Python implementation as the correctness
    reference.
-   Separate pre-tokenization, pair counting, merge selection, merge
    application, and serialization into testable components.
-   Add unit tests for pair counting and merge application.
-   Test repeated pairs and overlapping pair occurrences.
-   Test ties in pair frequency.
-   Test empty input and one-token input.
-   Test merges that involve whitespace.
-   Verify that merge ranks reflect the exact learned order.
-   Save small synthetic corpora and expected merge outputs as
    regression fixtures.

## 10. Optimize BPE Training

Implement optimizations incrementally and benchmark each one against the
reference implementation.

### Pair Counting and Merge Updates

-   Replace repeated full-corpus pair rescans with incremental
    pair-frequency updates.
-   Update only the pairs affected by each merge.
-   Avoid creating unnecessary intermediate token lists.
-   Maintain occurrence positions for candidate pairs.
-   Use compact representations for token sequences.
-   Aggregate identical pre-tokenized sequences and track their
    multiplicities.
-   Avoid processing identical sequences repeatedly.

### Priority Queue and Stale Entry Management

-   Use a max heap or priority queue to select the highest-frequency
    pair.
-   Add version counters or lazy invalidation for stale heap entries.
-   Revalidate a candidate's current frequency before applying a merge.
-   Define deterministic tie-breaking.
-   Periodically rebuild the heap if stale entries cause excessive
    memory or runtime overhead.

### Memory and Data Layout

-   Use integer token IDs rather than repeatedly storing token strings.
-   Use compact integer arrays where safe.
-   Choose integer widths based on the maximum token ID and sequence
    size.
-   Store pair counts in appropriate integer types.
-   Reduce Python object overhead in large collections.
-   Reuse buffers and avoid unnecessary allocations.
-   Avoid copying entire sequences when only local regions change.
-   Profile peak memory usage, not just average memory.

### Parallelism

-   Parallelize independent document reading and preprocessing.
-   Parallelize initial pair counting across corpus shards, then
    aggregate counts.
-   Aggregate repeated pre-tokenized sequences before expensive training
    operations.
-   Avoid parallelizing merge decisions in a way that changes the
    globally selected merge order.
-   Measure process communication and serialization overhead.

### Rust Implementation

-   Move performance-critical BPE data structures and merge operations
    into Rust after the algorithm is validated.
-   Expose the Rust implementation to Python using an appropriate
    binding layer.
-   Keep a stable interface between Python orchestration and the Rust
    core.
-   Benchmark Rust against the optimized Python version.
-   Verify exact merge-order and output equivalence on test corpora.
-   Keep the Python reference implementation for debugging and
    regression tests.

## 11. Benchmark and Validate BPE Training

-   Measure preprocessing throughput.
-   Measure initial pair-counting time.
-   Measure time per merge and total training time.
-   Measure peak RAM usage.
-   Measure storage overhead.
-   Compare basic Python, optimized Python, and Rust implementations.
-   Compare learned merge sequences and resulting tokenizations.
-   Test deterministic reproducibility.
-   Test correctness on synthetic and representative real data.
-   Profile bottlenecks before adding further optimizations.

## 12. Train the Final BPE Tokenizer

-   Train on the approved training corpus only.
-   Stream the corpus or process it in shards.
-   Aggregate repeated pre-tokenized sequences where possible.
-   Build initial byte-level pair frequencies.
-   Execute the optimized merge algorithm.
-   Continue until the target vocabulary size is reached.
-   Save the merge sequence, frequencies if useful, and training
    configuration.
-   Save logs and performance measurements.
-   Do not use validation/test documents to learn BPE merges unless that
    is an explicitly chosen and documented design decision.

### Deliverables

-   Basic Python BPE trainer.
-   Optimized BPE implementation.
-   Rust core, if benchmarked and justified.
-   Final ordered merge list.
-   Pre-tokenization specification.
-   BPE training configuration and benchmark report.

------------------------------------------------------------------------

# Phase 3: Build Vocabulary, Mappings, Encoder, and Decoder

## 13. Construct the Final Vocabulary

-   Include all 256 initial byte tokens.
-   Add every learned BPE token in merge order.
-   Add reserved special tokens using the defined ID policy.
-   Ensure every token has exactly one unique ID.
-   Confirm whether the final vocabulary target includes special tokens.
-   Verify that the vocabulary size matches the configured target.
-   Ensure no duplicate token byte sequences are assigned conflicting
    IDs unless explicitly required by the representation.

## 14. Create Token-to-ID and ID-to-Token Mappings

-   Build `token_to_id`.
-   Build `id_to_token`.
-   Ensure IDs are contiguous and deterministic.
-   Verify that both mappings are exact inverses.
-   Keep special-token IDs separately accessible.
-   Use a representation that can be loaded efficiently during
    inference.

## 15. Save Tokenizer Artifacts

Save the following:

-   Vocabulary.
-   Ordered merge rules.
-   Merge ranks.
-   Special-token definitions and IDs.
-   Pre-tokenization configuration.
-   Normalization configuration.
-   Vocabulary size.
-   Tokenizer version.
-   Training corpus/split reference.
-   Training parameters and implementation version.

Use a versioned directory or manifest so that a model checkpoint can
always be associated with the exact tokenizer that produced its training
data.

## 16. Implement the BPE Encoder

-   Accept raw text.
-   Apply the exact training-time normalization policy.
-   Apply the exact pre-tokenization rules.
-   Convert each pre-tokenized unit to UTF-8 bytes.
-   Initialize the byte-token sequence.
-   Apply learned merges according to merge priority/rank.
-   Ensure merges remain within pre-tokenization boundaries.
-   Convert final tokens to token IDs.
-   Return a sequence of token IDs.
-   Support batch encoding.
-   Support configurable special-token handling.

### Encoder Optimizations

-   Precompile or efficiently implement pre-tokenization patterns.
-   Cache frequently encountered pre-tokenized segments where memory
    permits.
-   Avoid repeated conversion between strings and lists.
-   Use efficient byte buffers.
-   Use Rust for the performance-critical encoding path if benchmarks
    justify it.
-   Support batch processing and parallelize independent documents.
-   Avoid unbounded caches.
-   Benchmark throughput in bytes/second and tokens/second.

## 17. Implement the BPE Decoder

-   Accept token IDs.
-   Map each ID back to its token representation.
-   Reconstruct the original byte sequence from byte-level tokens.
-   Decode the byte sequence as UTF-8.
-   Define behavior for invalid IDs.
-   Handle special tokens according to explicit options:
    -   Preserve their visible spellings.
    -   Skip selected special tokens.
    -   Treat document/control tokens appropriately.
-   Ensure ordinary text round-trips exactly when no intentional
    normalization has been applied.

## 18. Validate the Tokenizer

Test the following:

-   Ordinary English text.
-   Long documents.
-   Repeated words and phrases.
-   Leading, trailing, and repeated whitespace.
-   Newlines and tabs.
-   Numbers and dates.
-   Punctuation.
-   Code and programming syntax.
-   URLs and file paths.
-   Mathematical notation.
-   Hindi, Chinese, and other Unicode scripts.
-   Emojis and uncommon Unicode characters.
-   Empty input and special-token-only input.

Verify:

-   Encode/decode round trips.
-   No invalid token IDs.
-   Correct special-token behavior.
-   Consistent pre-tokenization.
-   Deterministic output.
-   Vocabulary and merge-rank consistency.
-   Encoding and decoding throughput.
-   Memory use on long inputs.

### Deliverables

-   Final vocabulary and mappings.
-   Tokenizer encoder and decoder.
-   Serialized tokenizer artifacts.
-   Correctness test suite.
-   Tokenizer benchmark report.

------------------------------------------------------------------------

# Phase 4: Tokenize and Store the Training Corpus

## 19. Define Document and Sequence Boundary Policy

-   Decide whether to append `<EOS>` to every document.
-   Decide whether `<BOS>` is required.
-   Preserve document boundaries in the encoded representation.
-   Prevent unintended prediction across unrelated documents if the
    training strategy requires isolation.
-   Decide how documents will be packed into fixed-length training
    sequences.
-   Keep the boundary policy consistent across training, validation, and
    inference.

## 20. Tokenize the Corpus

-   Load the finalized tokenizer artifacts.
-   Stream the approved training split.
-   Encode documents in batches.
-   Preserve document boundaries or store boundary offsets.
-   Append special tokens according to the boundary policy.
-   Write token IDs incrementally.
-   Record document-to-token offsets if needed.
-   Keep validation and test data separate.
-   Save tokenizer version and dataset metadata with the encoded output.

## 21. Store Token IDs Efficiently

-   Use compact integer arrays.
-   Select an integer dtype capable of representing every token ID.
-   Use `uint16` only if the vocabulary and special-token ID range fit;
    otherwise use a wider type such as `int32`.
-   Store large encoded corpora in shards.
-   Consider memory-mapped arrays for efficient random access.
-   Keep document offsets or an index for reconstructing document
    boundaries.
-   Avoid storing one Python integer object per token.
-   Make the encoded dataset reusable without repeating tokenization.

## 22. Validate the Encoded Dataset

-   Check total token count.
-   Check token ID minimum and maximum.
-   Verify every ID is within vocabulary range.
-   Check document-boundary token placement.
-   Inspect decoded samples.
-   Compare document counts before and after tokenization.
-   Measure tokens per document and token-frequency distribution.
-   Check for unexpected empty or extremely long sequences.
-   Verify that train, validation, and test partitions remain separate.
-   Confirm that the tokenizer version matches the encoded dataset
    metadata.

### Possible Optimizations

-   Batch tokenizer calls.
-   Parallelize independent document tokenization.
-   Use Rust tokenizer bindings for throughput.
-   Write output in large buffered shards.
-   Use memory mapping for training-time access.
-   Cache tokenized datasets so tokenizer work is not repeated.
-   Store document offsets in a compact index.
-   Profile disk throughput and CPU utilization to identify the actual
    bottleneck.

### Deliverables

-   Tokenized training dataset.
-   Tokenized validation dataset.
-   Optional tokenized test dataset.
-   Document-boundary index.
-   Dataset metadata and tokenization statistics.

------------------------------------------------------------------------

# Phase 5: Define the Transformer Architecture

## 23. Finalize the Model Configuration

Before implementation, define a single reproducible configuration.

Choose one initial context length:

-   **1024 tokens:** Lower memory and compute requirements; useful for
    an initial implementation and debugging.
-   **2048 tokens:** More context, but higher attention and
    activation-memory costs.

Do not assume that changing the context length is free. It affects
positional representation, attention computation, memory requirements,
and training configuration.

Also define:

-   Vocabulary size.
-   `d_model` (hidden dimension).
-   Number of Transformer layers.
-   Number of attention heads.
-   Head dimension.
-   Feed-forward/intermediate dimension.
-   Activation function.
-   Dropout settings.
-   Normalization type and placement.
-   Positional encoding/position embedding strategy.
-   Bias settings for linear layers.
-   Weight-tying policy.
-   Parameter initialization.
-   Precision and hardware strategy.

Ensure:

\[ d\_{`\text{model}`{=tex}} `\bmod `{=tex}n\_{`\text{heads}`{=tex}} = 0
\]

and:

\[ d\_{`\text{head}`{=tex}} =
`\frac{d_{\text{model}}}{n_{\text{heads}}}`{=tex} \]

Save all choices in a version-controlled model configuration.

## 24. Implement Token Embeddings

-   Create `nn.Embedding(vocab_size, d_model)`.
-   Map each token ID to a learnable vector.
-   Initialize the embedding matrix.
-   Ensure the embedding dimension matches the Transformer hidden
    dimension.
-   Decide whether input embeddings are scaled.
-   Decide whether the output projection will share weights with the
    input embedding matrix.
-   Do not train a separate embedding model.
-   Learn the embedding matrix jointly with the complete Transformer
    through next-token prediction.

## 25. Implement Positional Information

Choose and implement a positional strategy compatible with the selected
context length.

Possible approaches:

-   Learned absolute positional embeddings.
-   Sinusoidal positional embeddings.
-   Rotary Positional Embeddings (RoPE).

For a modern decoder-only architecture, RoPE is a strong option to
investigate.

If using RoPE:

-   Implement rotary transformations for query and key vectors.
-   Ensure the rotary dimension is compatible with the head dimension.
-   Precompute or efficiently generate rotary frequencies.
-   Cache positional values where appropriate.
-   Validate positions at the maximum configured context length.
-   Do not assume that simply changing the configured context length
    automatically makes a model trained at a shorter length reliable at
    a longer length.

## 26. Implement Causal Self-Attention

-   Project hidden states into query, key, and value tensors.
-   Split projections into attention heads.
-   Apply positional transformations if using RoPE.
-   Compute scaled dot-product attention.
-   Apply a causal mask so a position cannot attend to future tokens.
-   Apply attention dropout if configured.
-   Combine attention heads.
-   Apply the output projection.
-   Ensure tensor shapes are correct throughout.

Conceptually:

\[ `\operatorname{Attention}`{=tex}(Q,K,V) =
`\operatorname{softmax}`{=tex} `\left`{=tex}(
`\frac{QK^T}{\sqrt{d_{\text{head}}}}`{=tex} + M `\right`{=tex})V \]

where (M) prevents attention to future positions.

### Attention Optimizations

-   Use PyTorch scaled dot-product attention
    (`torch.nn.functional.scaled_dot_product_attention`) where
    supported.
-   Use FlashAttention or an optimized SDPA backend when supported by
    the hardware and software stack.
-   Avoid materializing large attention matrices unnecessarily.
-   Use efficient causal masking.
-   Avoid redundant tensor transposes and copies.
-   Keep tensor layouts compatible with optimized kernels.
-   Benchmark attention implementations on the actual target hardware.
-   Validate numerical equivalence within an appropriate tolerance.

## 27. Implement the Feed-Forward Network

-   Implement the position-wise MLP.
-   Define the intermediate dimension.
-   Choose an activation function, such as GELU or SwiGLU.
-   Implement the required linear projections.
-   Apply dropout if configured.
-   Verify input and output dimensions.

Possible optimizations:

-   Use fused operations where available.
-   Avoid unnecessary intermediate allocations.
-   Benchmark different intermediate dimensions.
-   Consider SwiGLU if using a modern gated MLP design.

## 28. Implement Normalization and Residual Connections

-   Choose LayerNorm or RMSNorm.
-   Define pre-normalization or post-normalization.
-   Implement residual connections around attention and MLP sublayers.
-   Ensure residual dimensions match.
-   Validate numerical stability.
-   Keep normalization behavior consistent across all Transformer
    blocks.

A pre-normalized decoder block commonly follows:

1.  Normalize hidden states.
2.  Apply causal self-attention.
3.  Add the attention residual.
4.  Normalize again.
5.  Apply the feed-forward network.
6.  Add the MLP residual.

## 29. Build the Decoder-Only Transformer Block

Combine:

-   Normalization.
-   Causal self-attention.
-   Residual connection.
-   Normalization.
-   Feed-forward network.
-   Residual connection.

Implement the block as a reusable PyTorch module.

Test it independently before stacking multiple blocks.

## 30. Stack Transformer Blocks

-   Instantiate the configured number of decoder blocks.
-   Pass hidden states sequentially through each block.
-   Apply final normalization.
-   Ensure the model supports the configured maximum sequence length.
-   Validate parameter counts.
-   Verify that gradients propagate through every block.

## 31. Implement the Language Model Head

-   Project final hidden states to vocabulary logits.
-   Produce one vocabulary-sized prediction per input position.
-   Decide whether to tie the output projection weights to the input
    embedding matrix.
-   Ensure output shape is:

\[ (B, T, V) \]

where:

-   \(B\) is batch size.
-   \(T\) is sequence length.
-   \(V\) is vocabulary size.

Do not apply softmax before `CrossEntropyLoss`, since PyTorch's
cross-entropy loss expects logits.

## 32. Assemble the Complete Transformer

The forward pipeline should be:

1.  Input token IDs.
2.  Token embedding lookup.
3.  Positional information.
4.  Decoder-only Transformer blocks.
5.  Final normalization.
6.  Language model head.
7.  Vocabulary logits.

Implement a clean `forward()` method.

Support:

-   Training mode.
-   Evaluation mode.
-   Optional labels for loss calculation.
-   Attention-mask or padding handling if required by the data strategy.
-   A clear configuration interface.
-   A separate generation/inference interface to be developed after the
    pretraining-ready model is validated.

------------------------------------------------------------------------

# Phase 6: Transformer and Model-Level Optimizations

## 33. Parameter and Architecture Efficiency

-   Select model dimensions based on available compute and the intended
    parameter budget.
-   Avoid unnecessarily large hidden dimensions or layer counts.
-   Use weight tying where appropriate.
-   Consider RMSNorm to reduce normalization overhead.
-   Consider SwiGLU and benchmark its quality/compute trade-off.
-   Avoid adding architectural components without a measurable reason.
-   Calculate parameter count before full training.
-   Estimate activation and optimizer-state memory.

## 34. Attention and Sequence Efficiency

-   Use optimized scaled dot-product attention.
-   Use FlashAttention where available.
-   Use causal attention without constructing unnecessary dense masks.
-   Use efficient sequence packing.
-   Avoid padding when a packed or length-bucketed strategy is more
    efficient.
-   Consider grouped-query attention (GQA) only if its inference or
    memory benefits justify the added implementation complexity.
-   Keep attention computation compatible with the chosen context
    length.

## 35. PyTorch and Kernel Optimizations

-   Use efficient tensor layouts.
-   Avoid unnecessary `.contiguous()` calls and tensor copies.
-   Use fused optimizer implementations where supported.
-   Use `torch.compile` only after establishing a correct baseline and
    measuring its benefits.
-   Consider activation checkpointing to trade compute for lower
    activation memory.
-   Use pinned host memory when transferring batches to a supported
    accelerator.
-   Use asynchronous data transfers where supported and beneficial.
-   Benchmark every optimization rather than assuming it improves
    performance.

## 36. Precision and Numerical Stability

-   Use FP32 as a correctness baseline.
-   Evaluate BF16 or FP16 mixed precision if supported by the hardware.
-   Prefer BF16 where hardware support and numerical behavior make it
    suitable.
-   Use gradient scaling when required for FP16.
-   Monitor loss for NaN or infinity.
-   Check gradient norms.
-   Use stable initialization and normalization.
-   Compare optimized precision against the FP32 baseline on a small
    test.

## 37. Hardware and Memory Planning

-   Estimate model parameter memory.
-   Estimate optimizer-state memory.
-   Estimate activation memory at the chosen batch size and context
    length.
-   Estimate memory used by input batches and temporary tensors.
-   Measure actual peak memory with a representative forward and
    backward pass.
-   Choose batch size based on measured memory use.
-   Use gradient accumulation if the desired effective batch size does
    not fit in memory.
-   Consider CPU offloading or other memory strategies only if required
    and practical.
-   Record hardware, driver, CUDA, PyTorch, and library versions.

For context length, remember that standard full self-attention has
compute and attention-memory costs that grow approximately quadratically
with sequence length. Moving from 1024 to 2048 tokens can therefore be
materially more expensive.

------------------------------------------------------------------------

# Phase 7: Prepare the Pretraining Dataset and Batches

## 38. Choose the Context Length and Packing Strategy

-   Finalize either 1024 or 2048 tokens for the first training
    configuration.
-   Keep training sequence length consistent with the configured context
    window.
-   Decide whether documents are packed together into fixed-length
    blocks.
-   Define how document boundaries are represented.
-   Decide whether attention is allowed across packed document
    boundaries.
-   If cross-document attention is not desired, implement the
    appropriate boundary-aware masking strategy.
-   Avoid silently allowing a target to cross a boundary when that would
    violate the chosen objective.
-   Document the packing policy.

## 39. Generate Input and Target Sequences

For ordinary causal next-token prediction:

-   Construct input sequence `X`.
-   Construct target sequence `Y` by shifting the token stream one
    position to the right.
-   For a sequence of length (T), use the first (T) tokens as inputs and
    the next (T) tokens as targets.
-   Ensure the model predicts the next token at every valid position.
-   Apply the correct boundary and masking rules.
-   Do not accidentally shift labels twice.

Example:

``` text
Tokens: [A, B, C, D, E]

X:      [A, B, C, D]
Y:      [B, C, D, E]
```

## 40. Build Dataset and DataLoader

-   Implement a PyTorch `Dataset` or an efficient iterable/sharded
    dataset.
-   Load tokenized shards without loading the entire corpus into RAM.
-   Return fixed-length training examples.
-   Implement efficient batch construction.
-   Use a deterministic shuffle strategy where appropriate.
-   Keep validation loading separate.
-   Configure `DataLoader` workers based on actual hardware.
-   Avoid excessive worker processes on memory-constrained systems.
-   Use pinned memory when transferring batches to an accelerator.
-   Ensure batches have the expected integer dtype.

## 41. Optimize Data Loading

-   Store token IDs in compact arrays.
-   Use memory-mapped files or indexed shards.
-   Prefetch batches where useful.
-   Use buffered reads.
-   Avoid repeated tokenization during training.
-   Shuffle at the shard or block level when full random access is too
    expensive.
-   Keep enough randomness to prevent the model from learning file-order
    artifacts.
-   Measure data-loading throughput separately from model throughput.
-   Ensure the training loop is not waiting on the data pipeline
    unnecessarily.

## 42. Validate Training and Validation Splits

-   Confirm that training and validation documents are disjoint.
-   Check for exact and near-duplicate leakage.
-   Ensure validation data was not used to train tokenizer merges if the
    split policy excludes it.
-   Encode validation data with the exact same tokenizer.
-   Use the same document-boundary and packing policy.
-   Keep validation batches deterministic.
-   Save the split and dataset manifests.

------------------------------------------------------------------------

# Phase 8: Implement the Pretraining Objective and Training Infrastructure

## 43. Implement Causal Language Modeling Loss

-   Use next-token prediction as the training objective.
-   Compute logits for each input position.
-   Shift or prepare labels correctly.
-   Flatten logits and targets into the shape expected by cross-entropy,
    or use an equivalent correctly shaped implementation.
-   Ignore padded or otherwise invalid target positions using the
    appropriate ignore index.
-   Ensure the causal mask prevents access to future tokens.
-   Verify that loss is calculated only over valid prediction targets.

## 44. Implement the Optimizer

-   Choose an optimizer, such as AdamW.
-   Configure learning rate.
-   Configure beta values and epsilon.
-   Configure weight decay.
-   Define which parameters should and should not receive weight decay.
-   Use parameter groups where appropriate.
-   Verify optimizer state and parameter updates on a small batch.

## 45. Implement the Learning-Rate Schedule

-   Choose a warmup strategy.
-   Define the warmup duration or number of steps.
-   Choose a decay schedule, such as cosine decay.
-   Define the maximum and minimum learning rates.
-   Decide whether the schedule is step-based or token-based.
-   Save scheduler state in checkpoints.
-   Ensure the scheduler advances at the intended point in the training
    loop.

## 46. Implement Gradient and Batch Management

-   Set the effective batch size.
-   Use gradient accumulation if necessary.
-   Clear gradients efficiently.
-   Apply gradient clipping if required.
-   Use `optimizer.zero_grad(set_to_none=True)` where appropriate.
-   Ensure loss scaling is handled correctly when using FP16.
-   Verify that accumulation produces the intended effective batch
    behavior.
-   Track tokens processed, not only batches or steps.

## 47. Implement Checkpointing and Resume

Save enough information to resume training correctly:

-   Model state.
-   Optimizer state.
-   Scheduler state.
-   Gradient scaler state, if used.
-   Training step.
-   Tokens processed.
-   Random number generator states where practical.
-   Model configuration.
-   Tokenizer version/reference.
-   Dataset and split references.
-   Training configuration.

Also:

-   Save checkpoints periodically.
-   Save a separate best-validation checkpoint if useful.
-   Use atomic or safe checkpoint-writing practices.
-   Test loading and resuming from a checkpoint.
-   Avoid overwriting the only valid checkpoint.

## 48. Implement Logging and Monitoring

Track:

-   Training loss.

-   Validation loss.

-   Learning rate.

-   Gradient norm.

-   Tokens per second.

-   Sequences per second.

-   GPU/CPU utilization.

-   Peak memory usage.

-   Data-loading time.

-   Forward and backward time.

-   Checkpoint time.

-   Total training time.

-   Log configuration and software versions.

-   Detect NaN and infinity.

-   Save logs in a structured format.

-   Keep experiment names and run IDs reproducible.

------------------------------------------------------------------------

# Phase 9: Validate the Complete Pretraining Pipeline

## 49. Validate the Tokenizer-to-Model Interface

-   Confirm tokenizer vocabulary size equals model vocabulary size.
-   Confirm every encoded token ID is valid.
-   Confirm special-token IDs match the model configuration.
-   Confirm the model embedding table has the correct number of rows.
-   Confirm the language model head outputs the correct vocabulary
    dimension.
-   Confirm the context length matches the dataset sequence length.

## 50. Validate Tensor Shapes and Dtypes

For a batch of size (B) and context length (T):

-   Input IDs: `(B, T)`.
-   Target IDs: `(B, T)`.
-   Logits: `(B, T, vocab_size)`.
-   Input and target IDs should use an integer dtype accepted by the
    embedding and loss operations.
-   Model activations should use the selected training precision.
-   Check all tensor dimensions at every major stage.

## 51. Run a Small Forward and Backward Pass

-   Load a small batch.
-   Run the model forward.
-   Calculate next-token prediction loss.
-   Run backward propagation.
-   Verify gradients exist for expected parameters.
-   Verify gradients are finite.
-   Perform an optimizer update.
-   Confirm that parameters change.
-   Confirm that loss is a finite scalar.

## 52. Overfit a Tiny Dataset

-   Select a very small training sample.
-   Train the model repeatedly on that sample.
-   Verify that training loss decreases substantially.
-   Check that the model can learn simple token patterns.
-   Investigate masking, label shifting, and data-pipeline errors if it
    cannot overfit.
-   Do not use this experiment as evidence of general language quality.

## 53. Run a Short End-to-End Dry Run

-   Load a few tokenized shards.
-   Initialize the model.
-   Initialize optimizer and scheduler.
-   Run several training steps.
-   Run validation.
-   Save a checkpoint.
-   Restart from that checkpoint.
-   Confirm training resumes correctly.
-   Measure throughput and peak memory.
-   Check that logs and checkpoints contain the expected information.

## 54. Establish a Pretraining Baseline

Before full pretraining, record:

-   Model parameter count.
-   Vocabulary size.
-   Context length.
-   Number of layers.
-   Hidden dimension.
-   Number of attention heads.
-   Effective batch size.
-   Tokens per optimizer step.
-   Precision.
-   Optimizer and scheduler.
-   Peak memory.
-   Training throughput.
-   Initial training and validation loss.
-   Hardware and software environment.

Use this baseline to evaluate future optimizations.

------------------------------------------------------------------------

# Phase 10: Pretraining Readiness and Launch

## 55. Final Readiness Checklist

### Tokenizer

-   [ ] BPE training is complete.
-   [ ] Pre-tokenization rules are finalized.
-   [ ] Merge rules and ranks are saved.
-   [ ] Vocabulary size is verified.
-   [ ] Token-to-ID and ID-to-token mappings are valid.
-   [ ] Encoder and decoder pass round-trip tests.
-   [ ] Special-token behavior is verified.
-   [ ] Tokenizer artifacts are versioned.

### Dataset

-   [ ] Corpus cleaning is complete.
-   [ ] Dataset splits are saved.
-   [ ] Tokenized training data is saved.
-   [ ] Validation data is separate.
-   [ ] Document boundaries are preserved.
-   [ ] Token IDs are within vocabulary range.
-   [ ] Dataset metadata identifies the tokenizer version.
-   [ ] Data loading has been benchmarked.

### Transformer

-   [ ] Model configuration is finalized.
-   [ ] Context length is fixed at 1024 or 2048.
-   [ ] Token embeddings are integrated into the Transformer.
-   [ ] Positional strategy is implemented.
-   [ ] Causal attention is correct.
-   [ ] Feed-forward blocks are correct.
-   [ ] Normalization and residual connections are correct.
-   [ ] Language model head is correct.
-   [ ] Weight tying is configured if selected.
-   [ ] Parameter count is verified.

### Training Infrastructure

-   [ ] Next-token labels are shifted correctly.
-   [ ] Causal masking is verified.
-   [ ] Loss is finite.
-   [ ] Backpropagation works.
-   [ ] Optimizer and scheduler work.
-   [ ] Checkpoint saving works.
-   [ ] Checkpoint resume works.
-   [ ] Validation works.
-   [ ] Logging and monitoring work.
-   [ ] Memory and throughput have been measured.
-   [ ] A short end-to-end dry run has succeeded.

## 56. Begin Transformer Pretraining

Once all readiness checks pass:

-   Initialize the final model using the saved configuration.
-   Load the tokenized training and validation datasets.
-   Initialize optimizer, scheduler, and training state.
-   Begin causal next-token prediction training.
-   Save periodic checkpoints.
-   Monitor training and validation loss.
-   Monitor tokens processed and training throughput.
-   Track numerical stability and resource usage.
-   Adjust training settings based on measured behavior.
-   Preserve experiment configurations and checkpoints.

------------------------------------------------------------------------

# Final Pipeline Summary

1.  Inspect and standardize the collected corpus.
2.  Clean, filter, deduplicate, and split documents.
3.  Build a streaming corpus pipeline.
4.  Define tokenizer specifications and special tokens.
5.  Implement basic byte-level BPE.
6.  Implement pre-tokenization and merge restrictions.
7.  Build a correctness-focused Python reference implementation.
8.  Optimize BPE pair counting and incremental merge updates.
9.  Add occurrence tracking, a priority queue, and stale-entry handling.
10. Aggregate repeated sequences and optimize memory use.
11. Parallelize independent preprocessing and counting operations.
12. Implement the performance-critical BPE core in Rust where
    beneficial.
13. Benchmark and validate BPE implementations.
14. Train the final BPE tokenizer on the approved corpus.
15. Construct vocabulary and token mappings.
16. Save tokenizer artifacts and configuration.
17. Implement the encoder and decoder.
18. Validate tokenizer correctness and performance.
19. Tokenize the training and validation corpora.
20. Store token IDs efficiently in reusable shards.
21. Validate tokenized data and document boundaries.
22. Finalize the Transformer configuration and context length.
23. Implement token embeddings and positional information.
24. Implement causal self-attention.
25. Implement feed-forward networks, normalization, and residual
    connections.
26. Build and stack decoder-only Transformer blocks.
27. Implement the language model head and optional weight tying.
28. Assemble and validate the complete Transformer.
29. Apply and benchmark model-level optimizations.
30. Prepare fixed-length training sequences and next-token labels.
31. Build efficient Dataset and DataLoader implementations.
32. Implement causal language modeling loss.
33. Implement optimizer, learning-rate schedule, and gradient
    management.
34. Implement checkpointing, resume, logging, and monitoring.
35. Validate forward pass, backward pass, and tiny-dataset overfitting.
36. Run an end-to-end training dry run.
37. Establish the pretraining baseline.
38. Begin full Transformer pretraining.

------------------------------------------------------------------------

# Important Architectural Notes

## No Standalone Embedding Training

The token embedding matrix is part of the decoder-only Transformer:

\[ E `\in `{=tex}`\mathbb{R}`{=tex}\^{V
`\times `{=tex}d\_{`\text{model}`{=tex}}} \]

It is initialized with the model and learned jointly through next-token
prediction. A separate Word2Vec-style embedding-training stage is not
required.

## Context Window Is a Model Configuration

The first model should use one fixed context length: 1024 or 2048
tokens. The choice should be based on available compute, memory, and the
intended training setup. Increasing context length increases attention
costs and should be treated as an architectural/training change, not
merely a data-loader setting.

## Optimize Against Measurements

Do not implement every possible optimization blindly. Keep a correct
baseline, profile the real bottleneck, introduce one optimization at a
time, and verify both correctness and performance. This is especially
important for BPE merge logic, Rust integration, attention kernels,
compilation, mixed precision, and data loading.

## Keep the Project Reproducible

Version and preserve:

-   Corpus manifests and split definitions.
-   Cleaning and preprocessing configuration.
-   Tokenizer vocabulary and merge rules.
-   Tokenizer implementation/version.
-   Tokenized dataset metadata.
-   Transformer configuration.
-   Training configuration.
-   Software and hardware environment.
-   Benchmarks, logs, and checkpoints.

The exact tokenizer and model configuration used for a checkpoint must
always be recoverable.
