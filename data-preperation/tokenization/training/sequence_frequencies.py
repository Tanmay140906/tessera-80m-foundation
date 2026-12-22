
import json
import sqlite3
import time

from collections import Counter
from tqdm import tqdm

from config import (
    FREQUENCIES_FILE,
    VALIDATION_FILE,
    CORPUS_REPORT,
    AGGREGATION_BATCH_BYTES,
    TEXT_FIELD,
    create_directories,
)

from corpus import (
    iter_documents,
    is_validation_document,
)

from pretokenizer import pretokenize_bytes


def flush_frequencies(connection, frequencies):

    connection.executemany(
        """
        INSERT INTO frequencies(sequence, frequency)
        VALUES (?, ?)

        ON CONFLICT(sequence)
        DO UPDATE SET frequency =
            frequencies.frequency + excluded.frequency
        """,
        frequencies.items()
    )

    connection.commit()
    frequencies.clear()


def build_sequence_frequencies():

    create_directories()

    if FREQUENCIES_FILE.exists():
        raise FileExistsError(
            "Frequency database already exists. "
            "Remove it before rebuilding."
        )

    start_time = time.perf_counter()

    connection = sqlite3.connect(FREQUENCIES_FILE)

    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")

    connection.execute("""
        CREATE TABLE frequencies (
            sequence BLOB PRIMARY KEY,
            frequency INTEGER NOT NULL
        ) WITHOUT ROWID
    """)

    connection.execute("""
        CREATE TABLE metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
    """)

    frequencies = Counter()
    batch_bytes = 0

    stats = {
        "total_documents": 0,
        "training_documents": 0,
        "validation_documents": 0,
        "training_bytes": 0,
        "validation_bytes": 0,
        "total_segments": 0,
    }

    try:
        with VALIDATION_FILE.open(
            "w", encoding="utf-8"
        ) as validation_file:

            progress = tqdm(
                iter_documents(),
                desc="Pre-tokenizing",
                unit="docs"
            )

            for record in progress:

                text = record[TEXT_FIELD]
                byte_count = len(text.encode("utf-8"))

                stats["total_documents"] += 1

                if is_validation_document(text):

                    validation_file.write(
                        json.dumps(
                            record,
                            ensure_ascii=False
                        ) + "\n"
                    )

                    stats["validation_documents"] += 1
                    stats["validation_bytes"] += byte_count

                    continue

                stats["training_documents"] += 1
                stats["training_bytes"] += byte_count

                for segment in pretokenize_bytes(text):

                    frequencies[segment] += 1

                    stats["total_segments"] += 1
                    batch_bytes += len(segment)

                    if batch_bytes >= AGGREGATION_BATCH_BYTES:

                        flush_frequencies(
                            connection,
                            frequencies
                        )

                        batch_bytes = 0

            if frequencies:
                flush_frequencies(
                    connection,
                    frequencies
                )

        stats["unique_segments"] = connection.execute(
            "SELECT COUNT(*) FROM frequencies"
        ).fetchone()[0]

        stats["elapsed_seconds"] = (
            time.perf_counter() - start_time
        )

        CORPUS_REPORT.write_text(
            json.dumps(stats, indent=2),
            encoding="utf-8"
        )

        connection.execute(
            "INSERT INTO metadata VALUES (?, ?)",
            ("complete", "true")
        )

        connection.commit()

    finally:
        connection.close()

    print(json.dumps(stats, indent=2))

    return stats


def load_sequence_frequencies():

    with sqlite3.connect(FREQUENCIES_FILE) as connection:

        complete = connection.execute(
            "SELECT value FROM metadata WHERE key = ?",
            ("complete",)
        ).fetchone()

        if complete != ("true",):
            raise RuntimeError(
                "Frequency aggregation is incomplete."
            )

        cursor = connection.execute(
            """
            SELECT sequence, frequency
            FROM frequencies
            ORDER BY sequence
            """
        )

        for sequence, frequency in cursor:
            yield sequence, frequency
