import numpy as np

def bootstrap_mean(x, n_bootstrap=1000, ci=0.95, seed=None):
    arr = np.asarray(x, dtype=float)
    n = arr.shape[0]
    
    # Initialize RNG and generate all B x N resample indices at once
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n, size=(n_bootstrap, n))
    
    # Compute the mean for each bootstrap resample
    resample_means = arr[indices].mean(axis=1)
    
    # Calculate alpha and the corresponding lower/upper quantiles
    alpha = (1.0 - ci) / 2.0
    lower, upper = np.quantile(resample_means, [alpha, 1.0 - alpha])
    
    return {
        "bootstrap_mean": float(resample_means.mean()),
        "lower": float(lower),
        "upper": float(upper),
    }
