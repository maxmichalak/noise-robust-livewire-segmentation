"""Trace a closed path and fill its interior, excluding the path pixels."""

import numpy as np
from scipy.ndimage import binary_fill_holes
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


def segment(vertical, horizontal, anchors):
    """Connect ordered (row, column) anchors. Return boolean mask and path."""
    vertical, horizontal = np.asarray(vertical), np.asarray(horizontal)
    rows, cols = horizontal.shape[0], vertical.shape[1]
    if vertical.shape != (rows - 1, cols) or horizontal.shape != (rows, cols - 1):
        raise ValueError("Incompatible edge grid dimensions")
    costs = np.concatenate((vertical.ravel(), horizontal.ravel()))
    if np.any(costs < 0) or not np.isfinite(costs).all():
        raise ValueError("Costs must be finite and non-negative")

    grid = np.arange(rows * cols).reshape(rows, cols)
    starts = np.concatenate((grid[:-1].ravel(), grid[:, :-1].ravel()))
    ends = np.concatenate((grid[1:].ravel(), grid[:, 1:].ravel()))
    graph = csr_matrix((costs, (starts, ends)), shape=(grid.size, grid.size))
    points = np.asarray(anchors)
    if (points.ndim != 2 or points.shape[1] != 2 or points.dtype.kind not in "iu"
            or len(np.unique(points, axis=0)) < 3 or np.any(points < 0)
            or np.any(points >= (rows, cols))):
        raise ValueError("Provide at least three distinct pixel coordinates inside the image")

    indices = grid[tuple(points.T)]
    path = np.zeros(grid.size, dtype=bool)
    for source, target in zip(np.roll(indices, 1), indices):
        _, previous = dijkstra(graph, directed=False, indices=source, return_predecessors=True)
        while target != source:
            path[target] = True
            target = previous[target]
            if target < 0:
                raise ValueError("No path between anchors")
    path = path.reshape(grid.shape)
    return binary_fill_holes(path) & ~path, path
