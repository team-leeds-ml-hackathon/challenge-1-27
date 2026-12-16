"""True harmonic fill with natural (zero-flux) image boundaries.

The missing pixels solve a five-point Laplace equation with the observed
pixels as Dirichlet values. Pixels outside the image are treated as
zero-flux boundaries. This gives a smooth, continuous fill without using
texture or learned features.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


def harmonic_fill(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Fill ``mask`` by solving Laplace's equation inside the missing region."""

    values = np.asarray(image, dtype=float)
    missing = np.asarray(mask, dtype=bool)
    if values.ndim != 2 or values.shape != missing.shape:
        raise ValueError("image and mask must be 2-D arrays with the same shape")
    if not np.isfinite(values[~missing]).all():
        raise ValueError("observed pixels must be finite")
    if not missing.any():
        return values.copy()

    height, width = values.shape
    missing_flat = np.flatnonzero(missing.ravel())
    index = np.full(height * width, -1, dtype=np.int64)
    index[missing_flat] = np.arange(missing_flat.size, dtype=np.int64)

    rows: list[int] = []
    columns: list[int] = []
    entries: list[float] = []
    rhs = np.zeros(missing_flat.size, dtype=float)
    for unknown, flat in enumerate(missing_flat):
        row, column = divmod(int(flat), width)
        diagonal = 0
        for delta_row, delta_column in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            neighbour_row = row + delta_row
            neighbour_column = column + delta_column
            if not (0 <= neighbour_row < height and 0 <= neighbour_column < width):
                continue
            diagonal += 1
            neighbour_flat = neighbour_row * width + neighbour_column
            if missing[neighbour_row, neighbour_column]:
                rows.append(unknown)
                columns.append(int(index[neighbour_flat]))
                entries.append(-1.0)
            else:
                rhs[unknown] += values[neighbour_row, neighbour_column]
        rows.append(unknown)
        columns.append(unknown)
        entries.append(float(diagonal))

    matrix = coo_matrix(
        (entries, (rows, columns)),
        shape=(missing_flat.size, missing_flat.size),
    ).tocsr()
    solved = spsolve(matrix, rhs)
    if not np.isfinite(solved).all():
        raise FloatingPointError("harmonic fill produced a non-finite value")
    result = values.copy()
    result[missing] = solved
    return result
