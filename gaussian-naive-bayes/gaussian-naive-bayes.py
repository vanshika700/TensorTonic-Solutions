import numpy as np

def gaussian_naive_bayes(X_train, y_train, X_test):
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train)
    X_test = np.asarray(X_test, dtype=np.float64)
    
    n_samples = X_train.shape[0]
    classes = np.unique(y_train)
    eps = 1e-9
    
    # Store log posteriors for each class across all test samples: shape (n_classes, n_test)
    log_posteriors = []
    
    for c in classes:
        X_c = X_train[y_train == c]
        
        # Prior: log P(c)
        log_prior = np.log(X_c.shape[0] / n_samples)
        
        # Mean and population variance (ddof=0) + epsilon
        mean = np.mean(X_c, axis=0)
        var = np.var(X_c, axis=0, ddof=0) + eps
        
        # Vectorized log-likelihood across all test samples and features
        # Formula: -0.5 * sum(log(2 * pi * var) + ((x - mean)^2) / var)
        log_likelihood = -0.5 * np.sum(
            np.log(2.0 * np.pi * var) + ((X_test - mean) ** 2) / var,
            axis=1
        )
        
        log_posteriors.append(log_prior + log_likelihood)
        
    # Stack into shape (n_classes, n_test) and find index of max log posterior per sample
    log_posteriors = np.vstack(log_posteriors)
    best_class_indices = np.argmax(log_posteriors, axis=0)
    
    # Map indices back to original class labels and return as a Python list of ints
    predictions = classes[best_class_indices]
    return [int(label) for label in predictions]
