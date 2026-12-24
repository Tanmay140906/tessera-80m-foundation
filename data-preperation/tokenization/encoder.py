import heapq


def encode_reference(segment, merges):

    tokens = list(segment)

    while len(tokens) > 1:

        best_rank = None
        best_pair = None

        for i in range(len(tokens) - 1):

            pair = (tokens[i], tokens[i + 1])
            rank = merges.get(pair)

            if rank is not None:
                if best_rank is None or rank < best_rank:
                    best_rank = rank
                    best_pair = pair

        if best_pair is None:
            break

        result = []
        i = 0

        while i < len(tokens):

            if (
                i + 1 < len(tokens)
                and tokens[i] == best_pair[0]
                and tokens[i + 1] == best_pair[1]
            ):
                result.append(best_rank)
                i += 2

            else:
                result.append(tokens[i])
                i += 1

        tokens = result

    return tuple(tokens)


def encode_heap(segment, merges):

    n = len(segment)

    if n < 2:
        return tuple(segment)

    tokens = list(segment)

    prev = [i - 1 for i in range(n)]
    next_ = [i + 1 for i in range(n)]

    next_[-1] = -1

    alive = [True] * n

    heap = []

    def push_pair(left):

        if left == -1 or not alive[left]:
            return

        right = next_[left]

        if right == -1 or not alive[right]:
            return

        rank = merges.get(
            (tokens[left], tokens[right])
        )

        if rank is not None:

            heapq.heappush(
                heap,
                (rank, left, right)
            )

    # Initial pair candidates
    for i in range(n - 1):

        rank = merges.get(
            (tokens[i], tokens[i + 1])
        )

        if rank is not None:
            heap.append((rank, i, i + 1))

    heapq.heapify(heap)

    while heap:

        rank, left, right = heapq.heappop(heap)

        # Reject stale heap entries
        if not alive[left] or not alive[right]:
            continue

        if next_[left] != right:
            continue

        if merges.get(
            (tokens[left], tokens[right])
        ) != rank:
            continue

        before = prev[left]
        after = next_[right]

        # Merge into the left node
        tokens[left] = rank

        alive[right] = False

        next_[left] = after

        if after != -1:
            prev[after] = left

        # Update only affected neighboring pairs
        push_pair(before)
        push_pair(left)

    # Reconstruct the final token sequence
    result = []

    current = 0

    while current != -1:

        result.append(tokens[current])

        current = next_[current]

    return tuple(result)


def encode_hybrid(
    segment,
    merges,
    byte_to_id,
    heap_threshold=16
    
):

    if not segment:
        return ()

    if len(segment) == 1:
        return (segment[0],)

    # Fast path for a complete vocabulary token
    token_id = byte_to_id.get(segment)

    if token_id is not None:
        return (token_id,)

    # Avoid heap overhead on short segments
    if len(segment) < heap_threshold:
        return encode_reference(segment, merges)

    return encode_heap(segment, merges)