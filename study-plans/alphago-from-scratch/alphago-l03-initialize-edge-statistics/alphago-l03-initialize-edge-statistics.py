import numpy as np

def initialize_mcts_edges(policy_logits: np.ndarray, legal_mask: np.ndarray) -> dict[str, np.ndarray]:
    logits = np.asarray(policy_logits, dtype=np.float64)
    mask = np.asarray(legal_mask, dtype=bool)
    num_actions = logits.shape[0]

    N = np.zeros(num_actions, dtype=np.int64)
    W = np.zeros(num_actions, dtype=np.float64)
    Q = np.zeros(num_actions, dtype=np.float64)
    P = np.zeros(num_actions, dtype=np.float64)

    legal_logits = logits[mask]
    max_logit = np.max(legal_logits)
    exp_logits = np.exp(legal_logits - max_logit)

    P[mask] = exp_logits / np.sum(exp_logits)

    return {
        "N": N,
        "W": W,
        "Q": Q,
        "P": P,
    }
