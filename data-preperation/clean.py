
"""
Tessera-LM Corpus Cleaning Pipeline
Version: 2.0

Requirements:
    Python 3.10+
    No external dependencies

Features:
    Bounded streaming
    Parallel document preprocessing
    Global exact deduplication
    Normalized deduplication
    Conservative quality filtering
    Python code preservation
    Transactional checkpoints
    Resumable processing
    Sharded JSONL output
    Dataset manifests
"""

import argparse
import hashlib
import json
import os
import re
import sqlite3
import time

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


VERSION = "2.0"

MIB = 1024 * 1024
BUFFER_SIZE = MIB

CONTROL_RE = re.compile(
    r"[\x01-\x08\x0b\x0c\x0e-\x1f\x7f]"
)

WHITESPACE_RE = re.compile(r"\s+")

BOILERPLATE_LINES = {
    "accept all cookies",
    "accept cookies",
    "cookie settings",
    "skip to main content",
    "all rights reserved",
}

GUTENBERG_START = re.compile(
    r"^\*{3}\s*START OF (?:THE|THIS) "
    r"PROJECT GUTENBERG EBOOK.*$",
    re.MULTILINE | re.IGNORECASE,
)

GUTENBERG_END = re.compile(
    r"^\*{3}\s*END OF (?:THE|THIS) "
    r"PROJECT GUTENBERG EBOOK.*$",
    re.MULTILINE | re.IGNORECASE,
)


# ==================================================
# 1. CONFIGURATION AND SOURCE VALIDATION
# ==================================================

def canonical_json(obj):

    return json.dumps(
        obj,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def fingerprint(obj):

    return hashlib.sha256(
        canonical_json(obj).encode("utf-8")
    ).hexdigest()


def validate_config(config):

    sources = config.get("sources", [])

    if not sources:
        raise ValueError("No input sources configured.")

    for spec in sources:

        path = Path(spec["path"])

        if not path.is_file():
            raise FileNotFoundError(path)

        if path.stat().st_size == 0:
            raise ValueError(f"Empty source file: {path}")

        if spec["kind"] not in {"text", "code"}:
            raise ValueError(f"Invalid kind: {path}")

        if spec["mode"] not in {"line", "delimiter"}:
            raise ValueError(f"Invalid reading mode: {path}")

        if spec["mode"] == "delimiter":

            marker = spec.get("delimiter", "")

            if not marker or "\n" in marker or "\r" in marker:
                raise ValueError(
                    f"Invalid delimiter: {path}"
                )

        if spec["kind"] == "code" and spec["mode"] == "line":

            raise ValueError(
                f"Line mode is unsafe for multiline code: {path}"
            )

    for key in (
        "max_document_mib",
        "batch_documents",
        "batch_mib",
        "workers",
    ):

        if int(config.get(key, 1)) < 1:
            raise ValueError(f"Invalid configuration: {key}")


def source_metadata(spec):

    path = Path(spec["path"]).resolve()
    stat = path.stat()

    # Sample fingerprint detects many accidental
    # source changes without hashing the entire file.

    with path.open("rb") as f:

        first = f.read(MIB)

        f.seek(max(0, stat.st_size - MIB))

        last = f.read(MIB)

    return {
        "path": str(path),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "sample_sha256": hashlib.sha256(
            first + last
        ).hexdigest(),
    }


# ==================================================
# 2. BOUNDED STREAMING DOCUMENT READER
# ==================================================

def documents(spec, start_offset, max_bytes):

    path = Path(spec["path"])

    mode = spec["mode"]

    marker = spec.get(
        "delimiter", ""
    ).encode("utf-8")

    with path.open(
        "rb",
        buffering=BUFFER_SIZE,
    ) as f:

        f.seek(start_offset)

        start = f.tell()

        buf = bytearray()

        while True:

            # Bounded readline prevents a giant
            # individual line from exhausting RAM.

            line = f.readline(max_bytes + 1)

            if not line:

                if buf:
                    yield start, f.tell(), bytes(buf)

                break

            if len(line) > max_bytes:

                raise RuntimeError(
                    f"Oversized line in {path} "
                    f"at byte {start}. "
                    "Verify document boundaries."
                )

            if mode == "line":

                yield start, f.tell(), line

                start = f.tell()

                continue

            if line.rstrip(b"\r\n") == marker:

                yield start, f.tell(), bytes(buf)

                buf.clear()

                start = f.tell()

                continue

            if len(buf) + len(line) > max_bytes:

                raise RuntimeError(
                    f"Document exceeds configured size "
                    f"in {path} at byte {start}. "
                    "Check the delimiter or increase "
                    "max_document_mib for valid long documents."
                )

            buf.extend(line)


# ==================================================
# 3. BOILERPLATE CLEANING
# ==================================================

def remove_gutenberg_wrapper(text):

    start = GUTENBERG_START.search(text)

    if start:
        text = text[start.end():]

    end = GUTENBERG_END.search(text)

    if end:
        text = text[:end.start()]

    return text


def remove_boilerplate(text):

    # Only remove complete lines matching
    # conservative known boilerplate strings.

    return "".join(
        line
        for line in text.splitlines(keepends=True)
        if line.strip().casefold()
        not in BOILERPLATE_LINES
    )


# ==================================================
# 4. QUALITY FILTERING
# ==================================================

def excessive_repetition(text):

    lines = [
        line.strip()
        for line in text.splitlines()
        if len(line.strip()) >= 20
    ]

    if len(lines) < 10:
        return False

    counts = Counter(lines)

    most_common = counts.most_common(1)[0][1]

    # Reject only extreme line repetition.

    return most_common / len(lines) >= 0.60


def reject_result(reason):

    return {
        "reason": reason,
        "text": None,
        "exact_hash": None,
        "normalized_hash": None,
        "kept_bytes": 0,
    }


# ==================================================
# 5. DOCUMENT PREPROCESSING
# ==================================================

def preprocess(task):

    raw, spec, options = task

    # Decode once. Strict decoding detects
    # malformed UTF-8 without silent replacement.

    try:

        text = raw.decode("utf-8")

    except UnicodeDecodeError:

        return reject_result("invalid_utf8")

    if not text.strip():

        return reject_result("empty_document")

    if "\x00" in text:

        return reject_result("null_byte")

    if spec["kind"] == "code":

        # No normalization, stripping,
        # whitespace changes or boilerplate removal.

        return {
            "reason": None,
            "text": text,
            "exact_hash": hashlib.sha256(raw).digest(),
            "normalized_hash": None,
            "kept_bytes": len(raw),
        }

    # Detect heavily corrupted natural text.

    control_count = sum(
        1 for _ in CONTROL_RE.finditer(text)
    )

    if control_count / max(1, len(text)) > 0.01:

        return reject_result("excessive_control_characters")

    if text.count("\ufffd") / max(1, len(text)) > 0.01:

        return reject_result("corrupted_text")

    # Normalize line endings for natural text only.

    text = text.replace("\r\n", "\n").replace("\r", "\n")

    text = CONTROL_RE.sub("", text)

    if spec.get("gutenberg_cleanup", False):

        text = remove_gutenberg_wrapper(text)

    if spec.get("boilerplate_cleanup", False):

        text = remove_boilerplate(text)

    if not text.strip():

        return reject_result("empty_after_cleaning")

    if spec.get("repetition_filter", False):

        if excessive_repetition(text):

            return reject_result("excessive_repetition")

    # Encode once for exact hashing and byte counts.

    encoded = text.encode("utf-8")

    exact_hash = hashlib.sha256(encoded).digest()

    normalized_hash = None

    if options.get("normalized_dedup", True):

        # Comparison copy only.
        # Never modify the retained document.

        normalized = WHITESPACE_RE.sub(
            " ",
            text,
        ).strip()

        normalized_hash = hashlib.sha256(
            normalized.encode("utf-8")
        ).digest()

    return {
        "reason": None,
        "text": text,
        "exact_hash": exact_hash,
        "normalized_hash": normalized_hash,
        "kept_bytes": len(encoded),
    }


# ==================================================
# 6. BOUNDED BATCH GENERATOR
# ==================================================

def batches(iterator, max_docs, max_bytes):

    batch = []

    size = 0

    for record in iterator:

        raw = record[2]

        if batch and (
            len(batch) >= max_docs
            or size + len(raw) > max_bytes
        ):

            yield batch

            batch = []

            size = 0

        batch.append(record)

        size += len(raw)

    if batch:

        yield batch


# ==================================================
# 7. DATABASE AND CHECKPOINTS
# ==================================================

def open_database(out):

    db = sqlite3.connect(
        out / "index.sqlite"
    )

    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=FULL")
    db.execute("PRAGMA cache_size=-65536")
    db.execute("PRAGMA busy_timeout=30000")

    db.executescript("""
        CREATE TABLE IF NOT EXISTS exact_seen (
            hash BLOB PRIMARY KEY,
            doc_id TEXT NOT NULL
        ) WITHOUT ROWID;

        CREATE TABLE IF NOT EXISTS normalized_seen (
            hash BLOB PRIMARY KEY,
            doc_id TEXT NOT NULL
        ) WITHOUT ROWID;

        CREATE TABLE IF NOT EXISTS metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS progress (
            source_id INTEGER PRIMARY KEY,
            byte_offset INTEGER NOT NULL,
            documents INTEGER NOT NULL,
            finished INTEGER NOT NULL DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS shards (
            shard_id INTEGER PRIMARY KEY,
            source_id INTEGER NOT NULL,
            train_path TEXT NOT NULL,
            rejected_path TEXT NOT NULL,
            statistics TEXT NOT NULL
        );
    """)

    db.commit()

    return db


def get_metadata(db, key):

    row = db.execute(
        "SELECT value FROM metadata WHERE key = ?",
        (key,),
    ).fetchone()

    return row[0] if row else None


def initialize_run(db, config, metadata):

    identity = fingerprint({
        "version": VERSION,
        "config": config,
        "sources": metadata,
    })

    existing = get_metadata(db, "identity")

    if existing is not None:

        if existing != identity:

            raise RuntimeError(
                "Configuration or source files changed. "
                "Use a new output directory."
            )

        return

    with db:

        db.execute(
            "INSERT INTO metadata VALUES (?, ?)",
            ("identity", identity),
        )

        for source_id in range(len(metadata)):

            db.execute(
                "INSERT INTO progress VALUES (?, 0, 0, 0)",
                (source_id,),
            )


def recover_output(db, out):

    committed = set()

    for train, rejected in db.execute(
        "SELECT train_path, rejected_path FROM shards"
    ):

        committed.add(train)
        committed.add(rejected)

    # Remove files from interrupted,
    # uncommitted batches.

    for folder in ("shards", "rejected"):

        for path in (out / folder).iterdir():

            relative = path.relative_to(out).as_posix()

            if path.is_file() and relative not in committed:

                path.unlink()

    # Never silently continue if committed
    # output files have been lost.

    for relative in committed:

        if not (out / relative).is_file():

            raise RuntimeError(
                f"Missing committed shard: {relative}"
            )


# ==================================================
# 8. GLOBAL DEDUPLICATION
# ==================================================

def find_duplicate(db, result):

    exact = result["exact_hash"]

    row = db.execute(
        "SELECT doc_id FROM exact_seen WHERE hash = ?",
        (exact,),
    ).fetchone()

    if row:

        return "exact_duplicate", row[0]

    normalized = result["normalized_hash"]

    if normalized is not None:

        row = db.execute(
            """
            SELECT doc_id FROM normalized_seen
            WHERE hash = ?
            """,
            (normalized,),
        ).fetchone()

        if row:

            return "normalized_duplicate", row[0]

    return None, None


def register_document(db, result, doc_id):

    db.execute(
        "INSERT INTO exact_seen VALUES (?, ?)",
        (result["exact_hash"], doc_id),
    )

    normalized = result["normalized_hash"]

    if normalized is not None:

        db.execute(
            "INSERT INTO normalized_seen VALUES (?, ?)",
            (normalized, doc_id),
        )


# ==================================================
# 9. JSONL WRITING
# ==================================================

def write_record(file, record):

    file.write(
        json.dumps(
            record,
            ensure_ascii=False,
            separators=(",", ":"),
        )
    )

    file.write("\n")


def flush_file(file):

    file.flush()

    os.fsync(file.fileno())


def write_json_atomic(path, data):

    temporary = path.with_suffix(".tmp")

    with temporary.open(
        "w",
        encoding="utf-8",
        newline="\n",
    ) as f:

        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False,
        )

        flush_file(f)

    os.replace(temporary, path)


# ==================================================
# 10. PROCESS AND COMMIT A BATCH
# ==================================================

def process_batch(
    db,
    out,
    source_id,
    spec,
    batch,
    options,
    pool,
):

    tasks = (
        (raw, spec, options)
        for _, _, raw in batch
    )

    if pool is None:

        results = map(preprocess, tasks)

    else:

        results = pool.map(
            preprocess,
            tasks,
            chunksize=8,
        )

    shard_id = db.execute(
        "SELECT COALESCE(MAX(shard_id), -1) + 1 FROM shards"
    ).fetchone()[0]

    train_name = f"shards/shard_{shard_id:07d}.jsonl"

    reject_name = f"rejected/shard_{shard_id:07d}.jsonl"

    stats = Counter()

    # Database changes are committed only after
    # both output files have been flushed.

    with db:

        with (
            (out / train_name).open(
                "w",
                encoding="utf-8",
                newline="\n",
                buffering=BUFFER_SIZE,
            ) as accepted,

            (out / reject_name).open(
                "w",
                encoding="utf-8",
                newline="\n",
                buffering=BUFFER_SIZE,
            ) as rejected,
        ):

            for record, result in zip(batch, results):

                start, end, raw = record

                doc_id = f"{source_id}:{start}"

                stats["input_documents"] += 1
                stats["input_text_bytes"] += len(raw)
                stats["bytes_read"] += end - start

                reason = result["reason"]

                duplicate_of = None

                if reason is None:

                    reason, duplicate_of = find_duplicate(
                        db,
                        result,
                    )

                if reason is not None:

                    stats["rejected_documents"] += 1
                    stats[reason] += 1

                    write_record(rejected, {
                        "id": doc_id,
                        "source": spec["path"],
                        "byte_offset": start,
                        "reason": reason,
                        "duplicate_of": duplicate_of,
                    })

                    continue

                register_document(
                    db,
                    result,
                    doc_id,
                )

                write_record(accepted, {
                    "id": doc_id,
                    "source": spec["path"],
                    "kind": spec["kind"],
                    "text": result["text"],
                })

                stats["kept_documents"] += 1

                stats["kept_bytes"] += result["kept_bytes"]

            flush_file(accepted)
            flush_file(rejected)

        db.execute(
            """
            INSERT INTO shards
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                shard_id,
                source_id,
                train_name,
                reject_name,
                canonical_json(dict(stats)),
            ),
        )

        db.execute(
            """
            UPDATE progress
            SET byte_offset = ?,
                documents = documents + ?
            WHERE source_id = ?
            """,
            (
                batch[-1][1],
                len(batch),
                source_id,
            ),
        )

    return stats


# ==================================================
# 11. REPORTS AND DATASET MANIFEST
# ==================================================

def generate_reports(db, out, config, metadata):

    totals = Counter()

    source_stats = {
        i: Counter()
        for i in range(len(metadata))
    }

    shards = []

    for shard_id, source_id, train, rejected, stats in db.execute(
        """
        SELECT shard_id, source_id,
               train_path, rejected_path, statistics
        FROM shards
        ORDER BY shard_id
        """
    ):

        stats = json.loads(stats)

        totals.update(stats)

        source_stats[source_id].update(stats)

        shards.append({
            "id": shard_id,
            "source_id": source_id,
            "path": train,
            "rejected_path": rejected,
            "documents": stats.get("kept_documents", 0),
            "text_bytes": stats.get("kept_bytes", 0),
            "file_bytes": (out / train).stat().st_size,
        })

    progress = {}

    for source_id, offset, count, finished in db.execute(
        "SELECT * FROM progress"
    ):

        progress[source_id] = {
            "byte_offset": offset,
            "documents": count,
            "finished": bool(finished),
        }

    source_reports = []

    for i, info in enumerate(metadata):

        source_reports.append({
            **info,
            "source_id": i,
            "statistics": dict(source_stats[i]),
            "progress": progress[i],
        })

    manifest = {
        "pipeline_version": VERSION,
        "split": config.get("split", "train"),
        "complete": all(
            p["finished"]
            for p in progress.values()
        ),
        "configuration_hash": fingerprint(config),
        "format": "jsonl",
        "encoding": "utf-8",
        "sources": source_reports,
        "shards": shards,
        "totals": dict(totals),
    }

    report = {
        "totals": dict(totals),
        "sources": source_reports,
        "retention_percent": (
            100
            * totals["kept_bytes"]
            / max(1, totals["input_text_bytes"])
        ),
    }

    write_json_atomic(
        out / "manifest.json",
        manifest,
    )

    write_json_atomic(
        out / "report.json",
        report,
    )

    write_json_atomic(
        out / "config.json",
        config,
    )


# ==================================================
# 12. MAIN PIPELINE
# ==================================================

def run(config, out, resume=False):

    validate_config(config)

    if out.exists() and not resume:

        raise FileExistsError(
            f"{out} already exists. "
            "Use --resume or choose another directory."
        )

    if resume and not (out / "index.sqlite").is_file():

        raise FileNotFoundError(
            "No checkpoint database to resume."
        )

    out.mkdir(parents=True, exist_ok=True)

    (out / "shards").mkdir(exist_ok=True)
    (out / "rejected").mkdir(exist_ok=True)

    metadata = [
        source_metadata(spec)
        for spec in config["sources"]
    ]

    db = open_database(out)

    pool = None

    workers = int(config.get("workers", 2))

    max_document_bytes = int(
        config.get("max_document_mib", 32)
    ) * MIB

    batch_bytes = int(
        config.get("batch_mib", 16)
    ) * MIB

    batch_documents = int(
        config.get("batch_documents", 2048)
    )

    options = {
        "normalized_dedup": config.get(
            "normalized_dedup",
            True,
        )
    }

    try:

        initialize_run(db, config, metadata)

        recover_output(db, out)

        if workers > 1:

            pool = ProcessPoolExecutor(
                max_workers=workers
            )

        total_bytes = sum(
            item["size"]
            for item in metadata
        )

        initial_offset = db.execute(
            "SELECT SUM(byte_offset) FROM progress"
        ).fetchone()[0] or 0

        processed_bytes = initial_offset

        start_time = time.perf_counter()

        for source_id, spec in enumerate(config["sources"]):

            offset, count, finished = db.execute(
                """
                SELECT byte_offset, documents, finished
                FROM progress
                WHERE source_id = ?
                """,
                (source_id,),
            ).fetchone()

            if finished:

                print(f"Skipping completed: {spec['path']}")

                continue

            print(f"\nProcessing: {spec['path']}")
            print(f"Code protection: {spec['kind'] == 'code'}")
            print(f"Starting offset: {offset:,}")

            iterator = documents(
                spec,
                offset,
                max_document_bytes,
            )

            for batch in batches(
                iterator,
                batch_documents,
                batch_bytes,
            ):

                stats = process_batch(
                    db,
                    out,
                    source_id,
                    spec,
                    batch,
                    options,
                    pool,
                )

                processed_bytes += stats["bytes_read"]

                count += stats["input_documents"]

                elapsed = max(
                    time.perf_counter() - start_time,
                    0.001,
                )

                speed = (
                    processed_bytes - initial_offset
                ) / elapsed

                percent = (
                    processed_bytes
                    / max(1, total_bytes)
                    * 100
                )

                remaining = max(
                    0,
                    total_bytes - processed_bytes,
                )

                eta = remaining / max(1, speed)

                print(
                    f"{percent:6.2f}% | "
                    f"{speed / MIB:6.2f} MiB/s | "
                    f"Docs: {count:,} | "
                    f"ETA: {eta / 60:.1f} min",
                    flush=True,
                )

            with db:

                db.execute(
                    """
                    UPDATE progress
                    SET finished = 1,
                        byte_offset = ?
                    WHERE source_id = ?
                    """,
                    (
                        metadata[source_id]["size"],
                        source_id,
                    ),
                )

            generate_reports(
                db,
                out,
                config,
                metadata,
            )

        print("\nCleaning completed successfully.")

    except KeyboardInterrupt:

        print(
            "\nInterrupted. Resume using --resume."
        )

        raise

    finally:

        if pool is not None:

            pool.shutdown(
                wait=True,
                cancel_futures=True,
            )

        # Recover uncommitted output files before
        # generating reports for an interrupted run.

        if get_metadata(db, "identity") == fingerprint({
            "version": VERSION,
            "config": config,
            "sources": metadata,
        }):

            recover_output(db, out)

            generate_reports(
                db,
                out,
                config,
                metadata,
            )

        db.close()


# ==================================================
# 13. COMMAND-LINE INTERFACE
# ==================================================

def main():

    parser = argparse.ArgumentParser(
        description="Tessera-LM Corpus Cleaner"
    )

    parser.add_argument(
        "--config",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--out",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--resume",
        action="store_true",
    )

    args = parser.parse_args()

    config = json.loads(
        args.config.read_text(encoding="utf-8")
    )

    run(
        config,
        args.out,
        resume=args.resume,
    )


if __name__ == "__main__":

    main()
