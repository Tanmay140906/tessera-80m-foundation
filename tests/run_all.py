
import subprocess
import sys


MODULES = [
    "tests.test_embeddings",
    "tests.test_components",
    "tests.test_transformer",
    "tests.test_kv_cache",
    "tests.test_reference_equivalence",
    "tests.test_attention_backends",
    "tests.test_checkpointing",
    "tests.test_training_components",
    "tests.test_loss",
    "tests.test_diagnostics",
    "tests.test_training_pipeline",
    "tests.test_gpu",
]


def main():

    failed = []

    for module in MODULES:

        print(
            f"\n{'=' * 60}\n"
            f"{module}\n"
            f"{'=' * 60}",
            flush=True,
        )

        result = subprocess.run([
            sys.executable,
            "-m",
            module,
        ])

        if result.returncode != 0:
            failed.append(module)

    print("\n--- Consolidated Test Summary ---")

    print(
        "Successful modules: "
        f"{len(MODULES) - len(failed)}/{len(MODULES)}"
    )

    if failed:

        print("Failed modules:")

        for module in failed:
            print(module)

        sys.exit(1)

    print("No test module failures.")
    print("Check individual outputs for skipped GPU tests.")


if __name__ == "__main__":
    main()
