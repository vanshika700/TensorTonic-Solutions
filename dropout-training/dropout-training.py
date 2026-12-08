import numpy as np

def dropout(x, p, rng=None):
    x_arr = np.asarray(x, dtype=float)
    
    if rng is not None:
        rand_vals = rng.random(x_arr.shape)
    else:
        rand_vals = np.random.random(x_arr.shape)
    
    keep_prob = 1.0 - p
    mask = (rand_vals < keep_prob).astype(float)
    dropout_pattern = mask / keep_prob
    
    output = x_arr * dropout_pattern
    return output, dropout_pattern
