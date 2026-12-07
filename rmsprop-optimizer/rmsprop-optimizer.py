import numpy as np

def rmsprop_step(w, g, s, lr=0.1, beta=0.9, eps=1e-8):
    # Ensure inputs are NumPy float arrays to preserve shapes and prevent integer truncation
    w = np.asarray(w, dtype=float)
    g = np.asarray(g, dtype=float)
    s = np.asarray(s, dtype=float)
    
    # Step 1: Update the running average of squared gradients
    new_s = beta * s + (1.0 - beta) * (g ** 2)
    
    # Step 2: Update the parameters using the adaptive learning rate
    new_w = w - (lr / (np.sqrt(new_s) + eps)) * g
    
    return new_w, new_s


