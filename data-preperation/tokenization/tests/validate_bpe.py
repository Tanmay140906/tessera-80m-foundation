
import random
from collections import Counter
from optimized_bpe import OptimizedBPE


def reference_train(data, num_merges):

    sequences = [
        (list(sequence), frequency)
        for sequence, frequency in data
    ]

    merges = {}

    for new_id in range(256, 256 + num_merges):

        counts = Counter()

        for tokens, frequency in sequences:
            for pair in zip(tokens, tokens[1:]):
                counts[pair] += frequency

        if not counts:
            break

        selected = min(
            counts,
            key=lambda pair: (-counts[pair], pair)
        )

        merges[selected] = new_id

        updated = []

        for tokens, frequency in sequences:

            result = []
            i = 0

            while i < len(tokens):

                if (
                    i + 1 < len(tokens)
                    and (tokens[i], tokens[i + 1]) == selected
                ):
                    result.append(new_id)
                    i += 2
                else:
                    result.append(tokens[i])
                    i += 1

            updated.append((result, frequency))

        sequences = updated

    return merges


def validate(name, data, num_merges):

    print(f"\nTesting: {name}")

    reference_merges = reference_train(
        data, num_merges
    )

    optimized_merges = OptimizedBPE(
        num_merges
    ).train(iter(data))

    expected = list(reference_merges.items())
    actual = list(optimized_merges.items())

    assert actual == expected, (
        f"FAILED: {name}\n"
        f"Expected: {expected}\n"
        f"Actual: {actual}"
    )

    # Verify deterministic reproducibility.
    repeated_merges = OptimizedBPE(
        num_merges
    ).train(iter(data))

    assert actual == list(repeated_merges.items()), (
        "Determinism test failed"
    )

    print(f"PASSED: {name}")
    print(f"Identical merges: {len(actual)}")


# Test 1: Overlapping pairs
validate("Overlapping pairs", [
    (b"aaaaa", 100),
    (b"aaaa", 50),
    (b"aaa", 25),
    (b"aa", 10)
], 100)


# Test 2: Weighted frequencies
validate("Weighted frequencies", [
    (b"hello", 1000),
    (b"help", 500),
    (b"helmet", 250),
    (b"hellohello", 100)
], 100)


# Test 3: Equal-frequency pairs
validate("Tie breaking", [
    (b"ab", 10),
    (b"bc", 10),
    (b"cd", 10)
], 100)


# Test 4: Empty and single-byte sequences
validate("Edge cases", [
    (b"", 10),
    (b"a", 20),
    (b"ab", 30)
], 100)


# Test 5: Unicode
validate("Unicode", [
    ("नमस्ते".encode("utf-8"), 100),
    ("你好世界".encode("utf-8"), 200),
    ("Hello 🌍".encode("utf-8"), 300)
], 100)


# Test 6: Whitespace
validate("Whitespace", [
    (b" hello", 100),
    (b"   ", 200),
    (b"\n\n\n", 300),
    (b"\t\t", 50)
], 100)


# Test 7: Randomized regression
rng = random.Random(42)

for trial in range(20):

    data = [
        (
            bytes(
                rng.randrange(97, 103)
                for _ in range(rng.randint(1, 40))
            ),
            rng.randint(1, 1000)
        )
        for _ in range(100)
    ]

    validate(
        f"Randomized trial {trial + 1}",
        data,
        100
    )


print("\n" + "=" * 50)
print("ALL BPE CORRECTNESS TESTS PASSED")
print("=" * 50)
