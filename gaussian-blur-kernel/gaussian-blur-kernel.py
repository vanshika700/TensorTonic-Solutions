import numpy as np

def gaussian_kernel(size: int, sigma: float) -> list[list[float]]:
    # Find the center index
    center = size // 2
    
    # Create a 1D array of offsets from the center: e.g., [-1, 0, 1] for size=3
    offsets = np.arange(size) - center
    
    # Create 2D coordinate grids for x and y offsets
    y, x = np.meshgrid(offsets, offsets, indexing='ij')
    
    # Compute the unnormalized 2D Gaussian weights
    kernel = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    
    # Normalize so the sum of all weights equals 1
    kernel /= np.sum(kernel)
    
    # Return as a standard 2D list of Python floats
    return kernel.tolist()
