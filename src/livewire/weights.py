"""Bhattacharyya similarities for equal-sized samples on either side of a path."""

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.special import gammaln


def _cost(image, model, sigma, radius):
    # For a horizontal path, compare rectangles above and below each edge.
    # Both samples span the two endpoints and extend along the path.
    width = 2 * radius
    n = radius * width

    def sides(values):
        padded = np.pad(values, radius, mode="symmetric")
        averages = uniform_filter(padded, (radius, width))
        middle = radius + radius // 2
        cols = slice(radius + 1, radius + image.shape[1])
        return (averages[middle - radius:middle - radius + len(image), cols],
                averages[middle + 1:middle + 1 + len(image), cols])

    x, y = sides(image)
    if model == "gaussian":
        log_bc = -n * (x - y) ** 2 / (8 * sigma ** 2)
    elif model == "poisson":
        a, b = np.rint(n * x), np.rint(n * y)
        log_bc = gammaln((a + b) / 2 + 1) - (gammaln(a + 1) + gammaln(b + 1)) / 2
    else:
        xx, yy = sides(image ** 2)
        vx = np.maximum(xx - x ** 2, 1e-12)
        vy = np.maximum(yy - y ** 2, 1e-12)
        pooled = (vx + vy) / 2 + (x - y) ** 2 / 4
        log_bc = (n - 3) / 2 * (np.log(vx * vy) / 2 - np.log(pooled))
    return np.exp(np.clip(log_bc, -30, 0))


def weights(image, model="gaussian", sigma=0.3, radius=3):
    """Return vertical (H-1, W) and horizontal (H, W-1) traversal costs."""
    image = np.asarray(image, dtype=float)
    if image.ndim != 2 or min(image.shape) < 2 or not np.isfinite(image).all():
        raise ValueError("Expected a finite 2D grayscale image of at least 2 x 2 pixels")
    if model not in ("gaussian", "poisson", "variable"):
        raise ValueError("Unknown noise model")
    if not isinstance(radius, int) or radius < 2:
        raise ValueError("radius must be an integer >= 2")
    if model == "gaussian" and (not np.isfinite(sigma) or sigma <= 0):
        raise ValueError("sigma must be positive and finite")
    if model == "poisson" and (np.any(image < 0) or np.any(image != np.rint(image))):
        raise ValueError("Expected non-negative integer counts")
    return _cost(image.T, model, sigma, radius).T, _cost(image, model, sigma, radius)
