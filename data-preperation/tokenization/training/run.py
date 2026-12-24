
import argparse
import json

from config import (
    create_directories,
    NUM_MERGES,
    TOKENIZER_FILE,
    ARTIFACTS_DIR,
    FREQUENCIES_FILE,
)

from sequence_frequencies import (
    build_sequence_frequencies,
    load_sequence_frequencies,
)

from optimized_bpe import OptimizedBPE

from tokenizer import TesseraTokenizer

from validation import (
    test_bpe_implementations,
    validate_tokenizer,
)

from tokenize_corpus import tokenize_corpus


def run_tests():

    print("\n=== TESTING BPE IMPLEMENTATIONS ===\n")

    test_bpe_implementations()


def run_aggregation():

    print("\n=== PRE-TOKENIZATION AND AGGREGATION ===\n")

    build_sequence_frequencies()


def run_training():

    print("\n=== TRAINING TESSERA-BPE ===\n")

    if not FREQUENCIES_FILE.exists():

        raise FileNotFoundError(
            "Run aggregation before training."
        )

    trainer = OptimizedBPE(
        num_merges=NUM_MERGES
    )

    merges = trainer.train(
        load_sequence_frequencies()
    )

    if len(merges) != NUM_MERGES:

        raise RuntimeError(
            f"Expected {NUM_MERGES} merges, "
            f"but learned {len(merges)}"
        )

    tokenizer = TesseraTokenizer(merges)

    all_ids = (
        set(tokenizer.vocab)
        | set(tokenizer.special_ids)
    )

    assert all_ids == set(
        range(tokenizer.vocab_size)
    )

    tokenizer.save(TOKENIZER_FILE)

    print(f"Tokenizer saved to {TOKENIZER_FILE}")


def run_validation():

    print("\n=== VALIDATING TOKENIZER ===\n")

    tokenizer = TesseraTokenizer.load(
        TOKENIZER_FILE
    )

    stats = validate_tokenizer(tokenizer)

    report_path = (
        ARTIFACTS_DIR / "validation_report.json"
    )

    report_path.write_text(
        json.dumps(stats, indent=2),
        encoding="utf-8"
    )


def run_tokenization():

    print("\n=== TOKENIZING CORPUS ===\n")

    tokenizer = TesseraTokenizer.load(
        TOKENIZER_FILE
    )

    tokenize_corpus(tokenizer)


def main():

    create_directories()

    parser = argparse.ArgumentParser(
        description="Tessera-BPE Pipeline"
    )

    parser.add_argument(
        "stage",
        choices=[
            "test",
            "aggregate",
            "train",
            "validate",
            "tokenize",
            "all",
        ]
    )

    args = parser.parse_args()

    if args.stage == "test":
        run_tests()

    elif args.stage == "aggregate":
        run_aggregation()

    elif args.stage == "train":
        run_training()

    elif args.stage == "validate":
        run_validation()

    elif args.stage == "tokenize":
        run_tokenization()

    elif args.stage == "all":

        run_tests()
        run_aggregation()
        run_training()
        run_validation()
        run_tokenization()

    print("\nStage completed successfully.")


if __name__ == "__main__":
    main()
