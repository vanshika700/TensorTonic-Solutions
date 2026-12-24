from collections import Counter


def train_bpe(corpus: list[str], vocab_size: int) -> dict:
    # Map token_id -> list[int] (byte sequence); initial IDs are 0..255.
    token_bytes: dict[int, list[int]] = {i: [i] for i in range(256)}

    # Represent each document independently as a list of integer token IDs.
    sequences: list[list[int]] = [
        list(text.encode("utf-8")) for text in corpus
    ]

    vocab: list[list[object]] = []
    merges: list[list[int]] = []

    if vocab_size <= 256 or not sequences:
        return {"vocab": vocab, "merges": merges}

    next_id = 256
    target_new_tokens = vocab_size - 256

    while len(merges) < target_new_tokens:
        pair_counts: Counter[tuple[int, int]] = Counter()

        for seq in sequences:
            for i in range(len(seq) - 1):
                pair_counts[(seq[i], seq[i + 1])] += 1

        if not pair_counts:
            break

        # Highest frequency first; ties broken by byte-string comparison (never token IDs).
        best_pair = max(
            pair_counts.keys(),
            key=lambda pair: (
                pair_counts[pair],
                token_bytes[pair[0]],
                token_bytes[pair[1]],
            ),
        )

        left_id, right_id = best_pair
        new_id = next_id
        next_id += 1

        new_bytes = token_bytes[left_id] + token_bytes[right_id]
        token_bytes[new_id] = new_bytes

        merges.append([int(left_id), int(right_id), int(new_id)])
        vocab.append([int(new_id), [int(b) for b in new_bytes]])

        # Replace matches without overlap, scanning left to right.
        updated_sequences: list[list[int]] = []
        for seq in sequences:
            merged_seq: list[int] = []
            i = 0
            n = len(seq)
            while i < n:
                if i + 1 < n and seq[i] == left_id and seq[i + 1] == right_id:
                    merged_seq.append(new_id)
                    i += 2
                else:
                    merged_seq.append(seq[i])
                    i += 1
            updated_sequences.append(merged_seq)
        sequences = updated_sequences

    return {"vocab": vocab, "merges": merges}
