
import heapq
import os
import pickle
import time

from array import array
from tqdm import tqdm


class OptimizedBPE:

    VERSION = 2
    BASE_VOCAB = 256
    SHIFT = 16
    MASK = 0xFFFF
    NIL = -1

    def __init__(self, num_merges):

        if not 0 <= num_merges <= 65536 - 256:
            raise ValueError("Invalid number of merges")

        self.num_merges = num_merges
        self.reset()

    def reset(self):

        # Contiguous token storage.
        self.tokens = array("H")

        # Token sequence links.
        self.prev = array("i")
        self.next = array("i")

        # Sequence ownership.
        self.sequence_ids = array("I")
        self.sequence_frequencies = array("Q")

        # Intrusive occurrence lists.
        # Every token position can represent one outgoing pair.
        self.occ_prev = array("i")
        self.occ_next = array("i")

        # Packed pair -> first occurrence position.
        self.pair_heads = {}

        # Packed pair -> weighted frequency.
        self.pair_counts = {}

        # Priority queue.
        self.heap = []

        # Ordered learned merges.
        self.merges = {}

        self.initialized = False
        self.live_tokens = 0

    @staticmethod
    def pack_pair(left, right):
        return (left << 16) | right

    @staticmethod
    def unpack_pair(pair):
        return pair >> 16, pair & 0xFFFF

    def initialize(self, sequence_frequencies):

        self.reset()

        start = time.perf_counter()

        tokens = self.tokens
        prev = self.prev
        nxt = self.next

        sequence_ids = self.sequence_ids
        frequencies = self.sequence_frequencies

        occ_prev = self.occ_prev
        occ_next = self.occ_next

        heads = self.pair_heads
        counts = self.pair_counts

        for sequence, frequency in tqdm(
            sequence_frequencies,
            desc="Initializing BPE",
            unit="segments"
        ):

            frequency = int(frequency)

            if frequency <= 0:
                raise ValueError(
                    "Sequence frequency must be positive"
                )

            if len(sequence) < 2:
                continue

            if any(not 0 <= token < 256 for token in sequence):
                raise ValueError(
                    "Initial sequences must contain byte IDs"
                )

            sid = len(frequencies)
            base = len(tokens)
            length = len(sequence)
            end = base + length

            if end > 2**31 - 1:
                raise OverflowError(
                    "Token position exceeds int32 capacity"
                )

            frequencies.append(frequency)

            tokens.extend(sequence)

            prev.append(-1)
            prev.extend(range(base, end - 1))

            nxt.extend(range(base + 1, end))
            nxt.append(-1)

            sequence_ids.extend(
                array("I", [sid]) * length
            )

            occ_prev.extend(
                array("i", [-1]) * length
            )

            occ_next.extend(
                array("i", [-1]) * length
            )

            # Register each initial adjacent pair.
            for pos in range(base, end - 1):

                pair = (
                    (tokens[pos] << 16)
                    | tokens[pos + 1]
                )

                old_head = heads.get(pair, -1)

                occ_next[pos] = old_head

                if old_head != -1:
                    occ_prev[old_head] = pos

                heads[pair] = pos

                counts[pair] = (
                    counts.get(pair, 0) + frequency
                )

        self.live_tokens = len(tokens)

        self.rebuild_heap()
        self.initialized = True

        elapsed = time.perf_counter() - start

        print("\nInitialization complete")
        print(f"Sequences: {len(frequencies):,}")
        print(f"Token positions: {len(tokens):,}")
        print(f"Unique pairs: {len(counts):,}")
        print(f"Initialization time: {elapsed:.2f}s")

        self.print_memory()

    def rebuild_heap(self):

        self.heap = [
            (-frequency, pair)
            for pair, frequency
            in self.pair_counts.items()
            if frequency > 0
        ]

        heapq.heapify(self.heap)

    def select_pair(self):

        heap = self.heap
        counts = self.pair_counts

        while heap:

            negative_frequency, pair = heapq.heappop(heap)

            frequency = -negative_frequency

            if (
                frequency > 0
                and counts.get(pair, 0) == frequency
            ):
                return pair, frequency

        return None

    def remove_occurrence(
        self,
        pos,
        frequency,
        changed_pairs
    ):

        right = self.next[pos]

        if right == -1:
            return

        pair = (
            (self.tokens[pos] << 16)
            | self.tokens[right]
        )

        left_occ = self.occ_prev[pos]
        right_occ = self.occ_next[pos]

        # Unlink occurrence from its pair list.
        if left_occ != -1:
            self.occ_next[left_occ] = right_occ
        else:
            if right_occ != -1:
                self.pair_heads[pair] = right_occ
            else:
                del self.pair_heads[pair]

        if right_occ != -1:
            self.occ_prev[right_occ] = left_occ

        self.occ_prev[pos] = -1
        self.occ_next[pos] = -1

        # Weighted frequency adjustment.
        count = self.pair_counts[pair] - frequency

        if count < 0:
            raise RuntimeError(
                "Negative pair frequency"
            )

        if count:
            self.pair_counts[pair] = count
        else:
            del self.pair_counts[pair]

        changed_pairs.add(pair)

    def add_occurrence(
        self,
        pos,
        frequency,
        changed_pairs
    ):

        right = self.next[pos]

        if right == -1:
            return

        pair = (
            (self.tokens[pos] << 16)
            | self.tokens[right]
        )

        old_head = self.pair_heads.get(pair, -1)

        self.occ_prev[pos] = -1
        self.occ_next[pos] = old_head

        if old_head != -1:
            self.occ_prev[old_head] = pos

        self.pair_heads[pair] = pos

        self.pair_counts[pair] = (
            self.pair_counts.get(pair, 0)
            + frequency
        )

        changed_pairs.add(pair)

    def merge_at(
        self,
        left,
        new_id,
        changed_pairs
    ):

        tokens = self.tokens
        prev = self.prev
        nxt = self.next

        right = nxt[left]

        if right == -1:
            return False

        before = prev[left]
        after = nxt[right]

        frequency = self.sequence_frequencies[
            self.sequence_ids[left]
        ]

        remove = self.remove_occurrence
        add = self.add_occurrence

        # Remove only affected old pairs.
        #
        # (before, left)
        # (left, right)
        # (right, after)

        if before != -1:
            remove(
                before,
                frequency,
                changed_pairs
            )

        remove(
            left,
            frequency,
            changed_pairs
        )

        if after != -1:
            remove(
                right,
                frequency,
                changed_pairs
            )

        # Merge in place.
        tokens[left] = new_id
        nxt[left] = after

        if after != -1:
            prev[after] = left

        # Invalidate the removed token position.
        prev[right] = -1
        nxt[right] = -1

        # Register only affected new pairs.
        #
        # (before, new_token)
        # (new_token, after)

        if before != -1:
            add(
                before,
                frequency,
                changed_pairs
            )

        if after != -1:
            add(
                left,
                frequency,
                changed_pairs
            )

        return True

    def apply_merge(self, selected_pair, new_id):

        left_id, right_id = self.unpack_pair(
            selected_pair
        )

        changed_pairs = set()

        replacements = 0

        heads = self.pair_heads
        tokens = self.tokens
        nxt = self.next
        prev = self.prev

        merge_at = self.merge_at

        if left_id != right_id:

            # Distinct-token pairs cannot overlap
            # with another occurrence of themselves.
            #
            # Consume the occurrence list directly.
            # No sorting or copying required.

            while selected_pair in heads:

                pos = heads[selected_pair]

                merge_at(
                    pos,
                    new_id,
                    changed_pairs
                )

                replacements += 1

        else:

            # Identical-token pairs can overlap.
            #
            # Find the beginning of the repeated-token
            # run, then merge strictly left-to-right.
            #
            # Example:
            # A A A A A -> X X A

            while selected_pair in heads:

                pos = heads[selected_pair]

                # Find beginning of this run.
                while (
                    prev[pos] != -1
                    and tokens[prev[pos]] == left_id
                ):
                    pos = prev[pos]

                # Consume non-overlapping pairs.
                while pos != -1:

                    right = nxt[pos]

                    if (
                        right == -1
                        or tokens[pos] != left_id
                        or tokens[right] != right_id
                    ):
                        break

                    merge_at(
                        pos,
                        new_id,
                        changed_pairs
                    )

                    replacements += 1

                    pos = nxt[pos]

        self.live_tokens -= replacements

        # Update heap only once per changed pair.
        heap = self.heap
        counts = self.pair_counts
        push = heapq.heappush

        for pair in changed_pairs:

            frequency = counts.get(pair, 0)

            if frequency > 0:
                push(
                    heap,
                    (-frequency, pair)
                )

        # Prevent unbounded stale heap growth.
        if len(heap) > max(
            1000,
            3 * len(counts)
        ):
            self.rebuild_heap()

        return replacements

    def memory_bytes(self):

        # Exact occupied array payload sizes.
        arrays = (
            self.tokens,
            self.prev,
            self.next,
            self.sequence_ids,
            self.sequence_frequencies,
            self.occ_prev,
            self.occ_next
        )

        return sum(
            len(a) * a.itemsize
            for a in arrays
        )

    def print_memory(self):

        memory = self.memory_bytes()

        print(
            f"Array payload memory: "
            f"{memory / 1024**2:,.2f} MiB"
        )

        print(
            "Excludes Python dictionaries, heap, "
            "array spare capacity and runtime overhead."
        )

    def save_checkpoint(self, path):

        path = os.fspath(path)
        temporary_path = path + ".tmp"

        state = {
            "version": self.VERSION,
            "num_merges": self.num_merges,
            "tokens": self.tokens,
            "prev": self.prev,
            "next": self.next,
            "sequence_ids": self.sequence_ids,
            "sequence_frequencies":
                self.sequence_frequencies,
            "occ_prev": self.occ_prev,
            "occ_next": self.occ_next,
            "pair_heads": self.pair_heads,
            "pair_counts": self.pair_counts,
            "merges": self.merges,
            "live_tokens": self.live_tokens
        }

        with open(temporary_path, "wb") as file:

            pickle.dump(
                state,
                file,
                protocol=pickle.HIGHEST_PROTOCOL
            )

            file.flush()
            os.fsync(file.fileno())

        os.replace(temporary_path, path)

    def load_checkpoint(self, path):

        # Only load trusted local checkpoint files.
        with open(path, "rb") as file:
            state = pickle.load(file)

        if state["version"] != self.VERSION:
            raise ValueError(
                "Incompatible checkpoint version"
            )

        if len(state["merges"]) > self.num_merges:
            raise ValueError(
                "Checkpoint exceeds requested merges"
            )

        self.reset()

        for name in (
            "tokens",
            "prev",
            "next",
            "sequence_ids",
            "sequence_frequencies",
            "occ_prev",
            "occ_next",
            "pair_heads",
            "pair_counts",
            "merges",
            "live_tokens"
        ):
            setattr(self, name, state[name])

        self.rebuild_heap()
        self.initialized = True

        print(
            f"Resumed from "
            f"{len(self.merges):,} learned merges"
        )

    def train(
        self,
        sequence_frequencies=None,
        checkpoint_path=None,
        checkpoint_every=1000,
        resume=False
    ):

        start_time = time.perf_counter()

        if resume:

            if checkpoint_path is None:
                raise ValueError(
                    "Resume requires checkpoint_path"
                )

            self.load_checkpoint(checkpoint_path)

        elif not self.initialized:

            if sequence_frequencies is None:
                raise ValueError(
                    "Sequence frequencies are required"
                )

            self.initialize(sequence_frequencies)

        initial_merges = len(self.merges)

        merge_start = time.perf_counter()

        progress = tqdm(
            range(
                self.BASE_VOCAB + initial_merges,
                self.BASE_VOCAB + self.num_merges
            ),
            total=self.num_merges,
            initial=initial_merges,
            desc="Training BPE",
            unit="merge",
            smoothing=0.1
        )

        for new_id in progress:

            selected = self.select_pair()

            if selected is None:
                break

            pair, frequency = selected

            replacements = self.apply_merge(
                pair,
                new_id
            )

            self.merges[
                self.unpack_pair(pair)
            ] = new_id

            completed = len(self.merges)

            if completed % 10 == 0:

                elapsed = (
                    time.perf_counter()
                    - merge_start
                )

                rate = (
                    completed - initial_merges
                ) / max(elapsed, 1e-9)

                progress.set_postfix(
                    frequency=frequency,
                    occurrences=replacements,
                    pairs=len(self.pair_counts),
                    merges_s=f"{rate:.2f}",
                    vocab=256 + completed
                )

            if (
                checkpoint_path is not None
                and checkpoint_every > 0
                and completed % checkpoint_every == 0
            ):

                self.save_checkpoint(
                    checkpoint_path
                )

        progress.close()

        merge_elapsed = (
            time.perf_counter() - merge_start
        )

        if checkpoint_path is not None:
            self.save_checkpoint(checkpoint_path)

        elapsed = time.perf_counter() - start_time

        learned = len(self.merges) - initial_merges

        print("\nBPE training complete")
        print(f"Learned merges: {len(self.merges):,}")
        print(f"Merging time: {merge_elapsed:.2f}s")
        print(f"Total time: {elapsed:.2f}s")

        print(
            f"Average merging speed: "
            f"{learned / max(merge_elapsed, 1e-9):.3f}"
            f" merges/s"
        )

        self.print_memory()

        return self.merges
