import numpy as np


def apply_homogeneous_transform(T, points):
    T = np.asarray(T, dtype=float)
    pts = np.asarray(points, dtype=float)

    # Check if input is a single 1D point (3,) or a 2D batch (N, 3)
    is_single = pts.ndim == 1
    if is_single:
        pts = pts[np.newaxis, :]  # Reshape to (1, 3)

    # Append a column of 1s to make homogeneous coordinates of shape (N, 4)
    ones = np.ones((pts.shape[0], 1), dtype=float)
    pts_h = np.hstack((pts, ones))

    # Apply transformation: (N, 4) @ (4, 4).T -> (N, 4)
    # Using T.T because points are stored as row vectors rather than column vectors
    transformed_h = pts_h @ T.T

    # Slice the first 3 coordinates
    result = transformed_h[:, :3]

    # Return shape (3,) for single point, or (N, 3) for a batch
    return result[0] if is_single else result
