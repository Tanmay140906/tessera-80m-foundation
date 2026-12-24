import argparse
import hashlib
import json
import os
import time

from pathlib import Path

import numpy as np
from tqdm import tqdm


ROOT = Path(__file__).resolve().parent

EOS = 31999
VOCAB = 32000


# ---------------------------------------------------------
# File integrity and atomic writes
# ---------------------------------------------------------

def sha(path):

    with path.open("rb") as f:

        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()


def atomic_json(path, obj):

    tmp = path.with_suffix(".tmp")

    with tmp.open("w", encoding="utf-8") as f:

        json.dump(obj, f, indent=2)

        f.flush()
        os.fsync(f.fileno())

    os.replace(tmp, path)


def sync_close(f):

    f.flush()
    os.fsync(f.fileno())
    f.close()


# ---------------------------------------------------------
# Main corpus tokenization pipeline
# ---------------------------------------------------------

def main():

    from config import (
        TEXT_FIELD,
        VALIDATION_FILE,
        CORPUS_REPORT
    )

    from corpus import (
        iter_documents,
        is_validation_document
    )

    from tokenizer import TesseraTokenizer

    parser = argparse.ArgumentParser(
        description="Tessera-LM Corpus Tokenization"
    )

    parser.add_argument(
        "--smoke",
        action="store_true"
    )

    parser.add_argument(
        "--output",
        type=Path
    )

    parser.add_argument(
        "--chunk-docs",
        type=int,
        default=20000
    )

    args = parser.parse_args()

    if args.chunk_docs < 1:

        parser.error(
            "chunk-docs must be positive"
        )

    out = args.output or ROOT / (
        "tokenized_smoke"
        if args.smoke
        else "tokenized"
    )

    out.mkdir(
        parents=True,
        exist_ok=True
    )

    artifact = (
        ROOT / "artifacts" / "tokenizer.json"
    )

    report = json.loads(
        Path(CORPUS_REPORT).read_text(
            encoding="utf-8"
        )
    )

    print("Loading Tessera tokenizer...")

    tok = TesseraTokenizer.load(artifact)

    if (
        tok.vocab_size != VOCAB
        or tok.special_tokens["<|eos|>"] != EOS
    ):

        raise ValueError(
            "Unexpected tokenizer specification"
        )

    # -----------------------------------------------------
    # Preserve original validation split
    # -----------------------------------------------------

    def text_hash(text):

        return hashlib.sha256(
            text.encode("utf-8")
        ).hexdigest()

    print("Loading validation membership...")

    with Path(VALIDATION_FILE).open(
        encoding="utf-8"
    ) as f:

        validation = {
            text_hash(
                json.loads(line)[TEXT_FIELD]
            )
            for line in f
            if line.strip()
        }

    if len(validation) != report["validation_documents"]:

        raise ValueError(
            "Validation manifest count mismatch"
        )

    expected = report["total_documents"]

    limit = (
        min(expected, 20000)
        if args.smoke
        else expected
    )

    # -----------------------------------------------------
    # Reproducible dataset configuration
    # -----------------------------------------------------

    config = {
        "format_version": 1,

        "tokenizer_sha256": sha(artifact),

        "validation_sha256": sha(
            Path(VALIDATION_FILE)
        ),

        "corpus_report_sha256": sha(
            Path(CORPUS_REPORT)
        ),

        "dtype": "<u2",

        "offsets_dtype": "<u8",

        "eos": EOS,

        "bos": False,

        "chunk_docs": args.chunk_docs,

        "smoke": args.smoke,

        "limit": limit
    }

    state_path = out / "manifest.json"

    # -----------------------------------------------------
    # Load checkpoint or initialize new run
    # -----------------------------------------------------

    if state_path.exists():

        print("Existing checkpoint found.")

        state = json.loads(
            state_path.read_text(
                encoding="utf-8"
            )
        )

        if state["config"] != config:

            raise ValueError(
                "Resume configuration differs. "
                "Use a new output directory."
            )

    else:

        state = {
            "config": config,
            "chunks": [],
            "complete": False
        }

        atomic_json(
            state_path,
            state
        )

    # -----------------------------------------------------
    # Verify previously committed shards
    # -----------------------------------------------------

    for chunk in state["chunks"]:

        for entry in chunk["splits"].values():

            for name, digest in entry["files"].items():

                if sha(out / name) != digest:

                    raise ValueError(
                        f"Corrupt committed file: {name}"
                    )

    if state["complete"]:

        print("Corpus tokenization already completed.")

        print(
            json.dumps(
                state["totals"],
                indent=2
            )
        )

        return

    start = time.perf_counter()

    records = iter(iter_documents())

    seen_validation = set()

    progress = tqdm(
        total=limit,
        unit="doc",
        desc="Tokenizing",
        dynamic_ncols=True
    )

    # -----------------------------------------------------
    # Read and validate one source document
    # -----------------------------------------------------

    def get_record():

        record = next(records)

        text = record[TEXT_FIELD]

        if not isinstance(text, str) or not text:

            raise ValueError(
                "Unexpected empty/non-text document"
            )

        raw = text.encode("utf-8")

        digest = hashlib.sha256(
            raw
        ).hexdigest()

        val = is_validation_document(text)

        if val != (digest in validation):

            raise ValueError(
                "Original split and validation "
                "manifest disagree"
            )

        if val:

            if digest in seen_validation:

                raise ValueError(
                    "Duplicate validation document"
                )

            seen_validation.add(digest)

        split = (
            "validation"
            if val
            else "train"
        )

        return text, raw, digest, split

    # -----------------------------------------------------
    # Resume from previously committed input prefix
    # -----------------------------------------------------

    done = 0

    for chunk in state["chunks"]:

        h = hashlib.sha256()

        for _ in range(chunk["documents"]):

            _, _, digest, _ = get_record()

            h.update(
                bytes.fromhex(digest)
            )

        if h.hexdigest() != chunk["input_sha256"]:

            raise ValueError(
                "Committed corpus prefix changed"
            )

        done += chunk["documents"]

        progress.update(
            chunk["documents"]
        )

    # -----------------------------------------------------
    # Streaming corpus tokenization
    # -----------------------------------------------------

    while done < limit:

        n = min(
            args.chunk_docs,
            limit - done
        )

        index = len(state["chunks"])

        h = hashlib.sha256()

        splits = {}

        handles = {}

        try:

            # ---------------------------------------------
            # Initialize temporary binary shards
            # ---------------------------------------------

            for split in ("train", "validation"):

                prefix = f"{split}_{index:05d}"

                names = [
                    prefix + ".bin",
                    prefix + ".idx"
                ]

                handles[split] = [
                    (out / (name + ".part")).open("wb")
                    for name in names
                ]

                # First document starts at token offset 0
                handles[split][1].write(
                    np.array(
                        [0],
                        dtype="<u8"
                    ).tobytes()
                )

                splits[split] = {
                    "documents": 0,
                    "text_bytes": 0,
                    "tokens": 0,
                    "min_id": None,
                    "max_id": None,
                    "max_document_tokens": 0,
                    "files": {},
                    "names": names
                }

            # ---------------------------------------------
            # Encode individual documents
            # ---------------------------------------------

            for i in range(n):

                text, raw, digest, split = get_record()

                h.update(
                    bytes.fromhex(digest)
                )

                ids = tok.encode(
                    text,
                    add_eos=True
                )

                a = np.asarray(
                    ids,
                    dtype=np.int64
                )

                # Validate before converting to uint16
                if (
                    a.size < 2
                    or a[-1] != EOS
                    or a.min() < 0
                    or a.max() >= VOCAB
                    or np.any(a[:-1] >= 31997)
                ):

                    raise ValueError(
                        "Invalid token IDs or "
                        "document boundary"
                    )

                s = splits[split]

                # -----------------------------------------
                # Sampled round-trip correctness check
                # -----------------------------------------

                if (
                    s["documents"] == 0
                    or (done + i) % 1000 == 0
                ):

                    decoded = tok.decode(
                        ids,
                        errors="strict"
                    )

                    if decoded != text:

                        raise ValueError(
                            "Round-trip mismatch"
                        )

                # -----------------------------------------
                # Write little-endian uint16 token IDs
                # -----------------------------------------

                handles[split][0].write(
                    a.astype("<u2").tobytes()
                )

                s["documents"] += 1

                s["text_bytes"] += len(raw)

                s["tokens"] += len(ids)

                lo = int(a.min())

                hi = int(a.max())

                s["min_id"] = (
                    lo
                    if s["min_id"] is None
                    else min(s["min_id"], lo)
                )

                s["max_id"] = (
                    hi
                    if s["max_id"] is None
                    else max(s["max_id"], hi)
                )

                s["max_document_tokens"] = max(
                    s["max_document_tokens"],
                    len(ids)
                )

                # Store cumulative document end offset
                handles[split][1].write(
                    np.array(
                        [s["tokens"]],
                        dtype="<u8"
                    ).tobytes()
                )

                progress.update(1)

            # ---------------------------------------------
            # Finalize and validate completed shards
            # ---------------------------------------------

            for split, s in splits.items():

                for f in handles[split]:

                    sync_close(f)

                names = s.pop("names")

                for name in names:

                    os.replace(
                        out / (name + ".part"),
                        out / name
                    )

                    s["files"][name] = sha(
                        out / name
                    )

                # Validate binary file sizes
                if (
                    (out / names[0]).stat().st_size
                    != 2 * s["tokens"]

                    or

                    (out / names[1]).stat().st_size
                    != 8 * (s["documents"] + 1)
                ):

                    raise ValueError(
                        "Shard size mismatch"
                    )

                # -----------------------------------------
                # Validate actual on-disk binary data
                # -----------------------------------------

                if s["documents"]:

                    tokens = np.memmap(
                        out / names[0],
                        dtype="<u2",
                        mode="r"
                    )

                    offsets = np.fromfile(
                        out / names[1],
                        dtype="<u8"
                    )

                    if (
                        offsets[0] != 0

                        or offsets[-1] != len(tokens)

                        or np.any(
                            offsets[1:] <= offsets[:-1]
                        )

                        or not np.all(
                            tokens[offsets[1:] - 1] == EOS
                        )
                    ):

                        raise ValueError(
                            "On-disk boundary validation failed"
                        )

                    if (
                        int(tokens.max()) >= VOCAB

                        or np.count_nonzero(tokens == EOS)
                        != s["documents"]
                    ):

                        raise ValueError(
                            "On-disk token validation failed"
                        )

                    del tokens

            # ---------------------------------------------
            # Commit checkpoint
            # ---------------------------------------------

            state["chunks"].append({
                "documents": n,

                "input_sha256": h.hexdigest(),

                "splits": splits
            })

            atomic_json(
                state_path,
                state
            )

            done += n

            elapsed = time.perf_counter() - start

            progress.set_postfix(
                chunks=len(state["chunks"]),
                committed=f"{done:,}"
            )

        finally:

            for pair in handles.values():

                for f in pair:

                    if not f.closed:

                        f.close()

    progress.close()

    # -----------------------------------------------------
    # Aggregate final corpus statistics
    # -----------------------------------------------------

    totals = {

        split: {

            key: sum(
                c["splits"][split][key]
                for c in state["chunks"]
            )

            for key in (
                "documents",
                "text_bytes",
                "tokens"
            )
        }

        for split in (
            "train",
            "validation"
        )
    }

    # -----------------------------------------------------
    # Validate complete corpus against training report
    # -----------------------------------------------------

    if not args.smoke:

        if (
            next(records, None) is not None

            or seen_validation != validation
        ):

            raise ValueError(
                "Corpus length or validation "
                "membership mismatch"
            )

        for split, prefix in [
            ("train", "training"),
            ("validation", "validation")
        ]:

            if (
                totals[split]["documents"]
                != report[prefix + "_documents"]

                or

                totals[split]["text_bytes"]
                != report[prefix + "_bytes"]
            ):

                raise ValueError(
                    "Corpus totals differ from "
                    "tokenizer training report"
                )

    # -----------------------------------------------------
    # Save completed manifest
    # -----------------------------------------------------

    state["totals"] = totals

    state["complete"] = True

    state["last_session_seconds"] = (
        time.perf_counter() - start
    )

    atomic_json(
        state_path,
        state
    )

    # -----------------------------------------------------
    # Final summary
    # -----------------------------------------------------

    total_documents = sum(
        s["documents"]
        for s in totals.values()
    )

    total_tokens = sum(
        s["tokens"]
        for s in totals.values()
    )

    total_bytes = sum(
        s["text_bytes"]
        for s in totals.values()
    )

    storage_bytes = total_tokens * 2

    print("\n" + "=" * 65)

    print("TESSERA CORPUS TOKENIZATION COMPLETE")

    print("=" * 65)

    print(
        f"Total documents: {total_documents:,}"
    )

    print(
        f"Training documents: "
        f"{totals['train']['documents']:,}"
    )

    print(
        f"Validation documents: "
        f"{totals['validation']['documents']:,}"
    )

    print(
        f"Total tokens: {total_tokens:,}"
    )

    print(
        f"Training tokens: "
        f"{totals['train']['tokens']:,}"
    )

    print(
        f"Validation tokens: "
        f"{totals['validation']['tokens']:,}"
    )

    print(
        f"Text size: "
        f"{total_bytes / 1e9:.4f} GB"
    )

    print(
        f"Binary token storage: "
        f"{storage_bytes / 1e9:.4f} GB"
    )

    if total_tokens:

        print(
            f"Bytes per token (including EOS): "
            f"{total_bytes / total_tokens:.4f}"
        )

    if total_bytes:

        print(
            f"Token storage reduction: "
            f"{100 * (1 - storage_bytes / total_bytes):.2f}%"
        )

    print(
        f"Committed chunks: {len(state['chunks'])}"
    )

    print(
        f"Session duration: "
        f"{state['last_session_seconds'] / 60:.2f} minutes"
    )

    print(
        f"Manifest: {state_path}"
    )

    print("=" * 65)


if __name__ == "__main__":

    main()