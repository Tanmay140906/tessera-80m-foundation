
import os
import json
import time
import hashlib

from pathlib import Path
from datasets import load_dataset
from tqdm import tqdm


# ==================================================
# GLOBAL CONFIGURATION
# ==================================================

DOCUMENT_DELIMITER = "<|endoftext|>"

MIB = 1024 * 1024
GB = 1_000_000_000

BUFFER_SIZE = MIB

# Match clean.py configuration.
MAX_DOCUMENT_BYTES = 32 * MIB

OUTPUT_DIRECTORY = Path("data")

PIPELINE_VERSION = "2.0"


# ==================================================
# DOCUMENT VALIDATION
# ==================================================

def validate_document(text):

    if text is None:
        return "missing_text"

    if not isinstance(text, str):
        return "non_text_record"

    if not text.strip():
        return "empty_document"

    if "\x00" in text:
        return "null_byte"

    # Prevent collisions with the document separator.
    if any(
        line == DOCUMENT_DELIMITER
        for line in text.splitlines()
    ):
        return "delimiter_collision"

    return None


# ==================================================
# DOWNLOAD A SINGLE DATASET
# ==================================================

def download_dataset(
    dataset_name,
    config,
    output_file,
    max_size_bytes,
    split="train",
    text_column="text",
    revision=None,
    overwrite=False,
):

    output_file = Path(output_file)

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if output_file.exists() and not overwrite:

        raise FileExistsError(
            f"Output already exists: {output_file}\n"
            "Move the existing file or choose "
            "another output directory."
        )

    partial_file = output_file.with_suffix(
        output_file.suffix + ".partial"
    )

    if partial_file.exists():

        raise FileExistsError(
            f"An incomplete download exists: "
            f"{partial_file}"
        )

    total_bytes = 0
    total_documents = 0
    scanned_documents = 0

    rejected = {}

    checksum = hashlib.sha256()

    start_time = time.perf_counter()

    print("\n" + "=" * 60)
    print(f"Dataset: {dataset_name}")
    print(f"Configuration: {config}")
    print(f"Split: {split}")
    print(f"Output: {output_file}")
    print(f"Storage limit: {max_size_bytes / GB:.3f} GB")
    print("=" * 60)

    # ----------------------------------------------
    # STREAM DATASET
    # ----------------------------------------------

    dataset_options = {
        "split": split,
        "streaming": True,
    }

    if config is not None:
        dataset_options["name"] = config

    if revision is not None:
        dataset_options["revision"] = revision

    dataset = load_dataset(
        dataset_name,
        **dataset_options,
    )

    delimiter = (
        DOCUMENT_DELIMITER + "\n"
    ).encode("utf-8")

    # ----------------------------------------------
    # DOWNLOAD AND WRITE DOCUMENTS
    # ----------------------------------------------

    try:

        with (
            partial_file.open(
                "wb",
                buffering=BUFFER_SIZE,
            ) as file,

            tqdm(
                desc="Downloading",
                unit="B",
                unit_scale=True,
                total=max_size_bytes,
            ) as progress,
        ):

            for document in dataset:

                scanned_documents += 1

                text = document.get(text_column)

                reason = validate_document(text)

                if reason is not None:

                    rejected[reason] = (
                        rejected.get(reason, 0) + 1
                    )

                    continue

                # Preserve the original document.
                # Do not strip whitespace, indentation,
                # comments or existing line endings.

                try:

                    raw = text.encode("utf-8")

                except UnicodeEncodeError:

                    rejected["invalid_unicode"] = (
                        rejected.get(
                            "invalid_unicode", 0
                        ) + 1
                    )

                    continue

                # The cleaner requires the delimiter
                # to appear on its own physical line.

                if not raw.endswith(b"\n"):

                    raw += b"\n"

                # Prevent oversized documents from
                # crashing the cleaning pipeline.

                if len(raw) > MAX_DOCUMENT_BYTES:

                    rejected["oversized_document"] = (
                        rejected.get(
                            "oversized_document", 0
                        ) + 1
                    )

                    continue

                record_size = (
                    len(raw) + len(delimiter)
                )

                if (
                    total_bytes + record_size
                    > max_size_bytes
                ):

                    print("\nStorage limit reached.")

                    break

                # Write incrementally.
                # No complete dataset is held in RAM.

                file.write(raw)
                file.write(delimiter)

                checksum.update(raw)
                checksum.update(delimiter)

                total_bytes += record_size
                total_documents += 1

                progress.update(record_size)

                if total_documents % 1000 == 0:

                    progress.set_postfix({
                        "docs": total_documents,
                        "rejected": sum(
                            rejected.values()
                        ),
                    })

            file.flush()
            os.fsync(file.fileno())

    except BaseException:

        print(
            "\nDownload interrupted. "
            "Incomplete data retained at:"
        )

        print(partial_file)

        raise

    # ----------------------------------------------
    # FINALIZE DOWNLOAD
    # ----------------------------------------------

    if total_documents == 0:

        raise RuntimeError(
            f"No valid documents downloaded "
            f"from {dataset_name}"
        )

    actual_size = partial_file.stat().st_size

    if actual_size != total_bytes:

        raise RuntimeError(
            "Written file size does not match "
            "recorded byte count."
        )

    os.replace(
        partial_file,
        output_file,
    )

    elapsed = max(
        time.perf_counter() - start_time,
        0.001,
    )

    # ----------------------------------------------
    # DOWNLOAD STATISTICS
    # ----------------------------------------------

    stats = {
        "pipeline_version": PIPELINE_VERSION,
        "dataset": dataset_name,
        "configuration": config,
        "revision": revision,
        "split": split,
        "text_column": text_column,
        "documents": total_documents,
        "scanned_documents": scanned_documents,
        "rejected_documents": sum(
            rejected.values()
        ),
        "rejection_reasons": rejected,
        "storage_bytes": total_bytes,
        "storage_gb": total_bytes / GB,
        "output_file": str(output_file),
        "encoding": "utf-8",
        "format": "delimiter_separated_text",
        "delimiter": DOCUMENT_DELIMITER,
        "max_document_bytes": MAX_DOCUMENT_BYTES,
        "sha256": checksum.hexdigest(),
        "elapsed_seconds": round(elapsed, 2),
        "throughput_mib_per_second": round(
            total_bytes / elapsed / MIB,
            2,
        ),
    }

    stats_file = output_file.with_name(
        output_file.stem + "_stats.json"
    )

    with stats_file.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            stats,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\nDownload summary")
    print("-" * 50)
    print(f"Documents: {total_documents:,}")
    print(f"Rejected: {sum(rejected.values()):,}")
    print(f"Storage: {total_bytes / GB:.3f} GB")
    print(f"Elapsed: {elapsed / 60:.2f} minutes")
    print(f"Output: {output_file}")
    print(f"Statistics: {stats_file}")

    return stats


# ==================================================
# CORPUS CONFIGURATION
# ==================================================

CORPORA = [

    {
        "dataset_name": "Avelina/python-edu-cleaned",
        "config": None,
        "output_file": "data/python_edu.txt",
        "max_size_bytes": 400_000_000,
    },

    {
        "dataset_name": "wikimedia/wikipedia",
        "config": "20231101.en",
        "output_file": "data/wikipedia_en.txt",
        "max_size_bytes": 1_000_000_000,
    },

    {
        "dataset_name": "HuggingFaceFW/fineweb-edu",
        "config": "sample-10BT",
        "output_file": "data/fineweb_edu.txt",
        "max_size_bytes": 4_500_000_000,
    },

    {
        "dataset_name": "HuggingFaceTB/smollm-corpus",
        "config": "cosmopedia-v2",
        "output_file": "data/cosmopedia_v2.txt",
        "max_size_bytes": 1_000_000_000,
    },

    {
        "dataset_name": "emozilla/pg19",
        "config": "default",
        "output_file": "data/project_gutenberg.txt",
        "max_size_bytes": 400_000_000,
    },

]


# ==================================================
# DOWNLOAD ALL CORPORA
# ==================================================

def download_all_corpora():

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Preflight check before downloading anything.

    for corpus in CORPORA:

        path = Path(corpus["output_file"])

        if path.exists():

            raise FileExistsError(
                f"Existing file detected: {path}\n"
                "Back up your original corpus first."
            )

        partial = path.with_suffix(
            path.suffix + ".partial"
        )

        if partial.exists():

            raise FileExistsError(
                f"Incomplete download detected: "
                f"{partial}"
            )

    all_stats = []

    for corpus in CORPORA:

        stats = download_dataset(
            **corpus,
            split="train",
            text_column="text",
            overwrite=False,
        )

        all_stats.append(stats)

    summary = {
        "pipeline_version": PIPELINE_VERSION,
        "split": "train",
        "delimiter": DOCUMENT_DELIMITER,
        "total_documents": sum(
            item["documents"]
            for item in all_stats
        ),
        "total_storage_bytes": sum(
            item["storage_bytes"]
            for item in all_stats
        ),
        "datasets": all_stats,
    }

    summary_file = (
        OUTPUT_DIRECTORY
        / "all_corpora_stats.json"
    )

    with summary_file.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\n" + "=" * 60)
    print("ALL CORPORA DOWNLOADS FINISHED")
    print("=" * 60)

    print(
        f"Total documents: "
        f"{summary['total_documents']:,}"
    )

    print(
        f"Total storage: "
        f"{summary['total_storage_bytes'] / GB:.3f} GB"
    )

    print(f"Manifest: {summary_file}")


if __name__ == "__main__":

    download_all_corpora()
