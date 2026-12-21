import numpy as np

def entropy_node(y) -> float:
    y = np.asarray(y)
    
    # Handle empty input
    if y.size == 0:
        return 0.0
    
    # Count unique class occurrences and compute probabilities
    _, counts = np.unique(y, return_counts=True)
    probs = counts / y.size
    
    # Compute Shannon entropy
    entropy = -np.sum(probs * np.log2(probs))
    
    return float(entropy) + 0.0
