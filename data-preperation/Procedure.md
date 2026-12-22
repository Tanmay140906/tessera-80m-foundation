
# Data Collection Pipeline

## 1. Objective

Build a diverse, predominantly English corpus for training Tessera-LM's custom BPE tokenizer and subsequent LLM pretraining.

## 2. Datasets Collected

| Dataset | Configuration | Documents | Storage |
|---|---|---:|---:|
| FineWeb-Edu | sample-10BT | 944,041 | 4.5 GB |
| Cosmopedia V2 | cosmopedia-v2 | 266,619 | 1 GB |
| Project Gutenberg (PG-19) | default | 1,051 | 0.4 GB |
| Python EDU | null | 252,206 | 0.4 GB |
| English Wikipedia | 20231101.en | 233,767 | 1 GB |
| **Total** | | **1,697,684** | **~8.4 GB** |

## 3. Implementation

- Used Hugging Face streaming to collect datasets incrementally without loading entire datasets into RAM.
- Stored each dataset separately as a UTF-8 `.txt` file.
- Consolidated dataset metadata and collection statistics into `data/configurations.json`.

## 4. Engineering Decisions

- **Multiple datasets:** Combined educational, web, literary, programming and encyclopedic content to improve domain diversity.
- **Separate corpus files:** Preserved dataset identity for independent preprocessing and sampling.
- **Streaming:** Controlled memory usage and storage consumption during collection.
- **Centralized configuration:** Maintained a single source of truth for dataset metadata and collection statistics.

## 5. Next Step: Data Preprocessing

The training corpus consists of approximately 8.4 GB of predominantly English educational and synthetic educational text, sourced from FineWeb-Edu and Cosmopedia V2. Based on available dataset-level language metadata, English is expected to account for approximately 97–99% of the corpus. The exact language distribution has not yet been independently measured on the collected files.

## 6. Pipeline Status

| Stage | Status |
|---|---|
| Dataset collection | Completed |
| Raw corpus storage | Completed |
| Dataset metadata configuration | Completed |
| English language filtering | Pending |
| Cleaned corpus generation | Pending |

**Current Status:** Raw data collection completed. English filtering pending.
