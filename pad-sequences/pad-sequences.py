
import numpy as np

def pad_sequences(seqs: list[list[int]], pad_value: int = 0, max_len: int | None = None) -> np.ndarray:
    # Edge case: empty input list
    if not seqs:
        return np.empty((0, 0), dtype=int)
    
    # Determine target sequence width
    if max_len is None:
        max_len = max(len(seq) for seq in seqs)
        
    # Pre-fill the entire (N, max_len) matrix with pad_value
    out = np.full((len(seqs), max_len), pad_value, dtype=int)
    
    # Copy each sequence (truncated to max_len if necessary) into the matrix
    for i, seq in enumerate(seqs):
        trunc = seq[:max_len]
        if trunc:  # Guard against empty inner sequences like []
            out[i, :len(trunc)] = trunc
            
    return out
