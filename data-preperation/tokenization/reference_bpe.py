
from collections import Counter


def merge_pairs(tokens, pair, new_id):

    new_tokens = []
    i = 0

    while i < len(tokens):

        if (
            i < len(tokens) - 1
            and tokens[i] == pair[0]
            and tokens[i + 1] == pair[1]
        ):
            new_tokens.append(new_id)
            i += 2

        else:
            new_tokens.append(tokens[i])
            i += 1

    return tuple(new_tokens)


class ReferenceBPE:

    def __init__(self, num_merges):

        self.num_merges = num_merges
        self.merges = {}

    @staticmethod
    def get_pairwise_stats(sequences):

        counts = Counter()

        for tokens, frequency in sequences.items():

            for pair in zip(tokens, tokens[1:]):
                counts[pair] += frequency

        return counts

    def train(self, sequence_frequencies):

        self.merges = {}

        sequences = Counter()

        for sequence, frequency in sequence_frequencies:
            sequences[tuple(sequence)] += frequency

        for new_id in range(
            256, 256 + self.num_merges
        ):

            counts = self.get_pairwise_stats(sequences)

            if not counts:
                break

            pair = min(
                counts,
                key=lambda p: (-counts[p], p)
            )

            self.merges[pair] = new_id

            updated_sequences = Counter()

            for tokens, frequency in sequences.items():

                merged = merge_pairs(
                    tokens,
                    pair,
                    new_id
                )

                updated_sequences[merged] += frequency

            sequences = updated_sequences

        return self.merges
