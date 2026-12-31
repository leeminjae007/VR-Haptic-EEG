"""Two fixed configurations of informative multiset CCA.

The study used mvlearn's MCCA. This implementation follows its SUMCORR-AVGVAR
generalized eigenproblem, including the score scaling and within-fit sign rule.
See https://github.com/mvlearn/mvlearn and THIRD_PARTY_NOTICES.md.
"""

import numpy as np
from scipy.linalg import block_diag, eigh, svd
from sklearn.covariance import ledoit_wolf
from threadpoolctl import threadpool_limits

N_COMPONENTS = 3


def _fit(views, *, rank, shrink):
    """Return scores and channel weights for equally shaped, real-valued views."""
    x = np.asarray(views, dtype=np.float64)
    if x.ndim != 3 or len(x) < 2 or min(x.shape[1:]) < rank:
        raise ValueError(
            f"Expected at least two samples-by-channels matrices of rank size {rank}"
        )
    if not np.isfinite(x).all():
        raise ValueError("MCCA inputs must be finite")

    x = x - x.mean(axis=1, keepdims=True)
    bases, transforms, blocks = [], [], []
    for view in x:
        # These matrices have just 19 columns. A dense SVD avoids a random
        # initialization for the original partial rank-five decomposition.
        u, s, vt = svd(view, full_matrices=False)
        u, s, v = u[:, :rank], s[:rank], vt[:rank].T
        if shrink:
            basis = u * s
            transform = v
            covariance, _ = ledoit_wolf(basis)
            block = len(view) * covariance
        else:
            if s[-1] <= s[0] * np.finfo(s.dtype).eps * max(view.shape):
                raise ValueError(
                    "Trial ERSP is rank deficient. Check for duplicate or flat channels."
                )
            basis = u
            transform = v / s
            block = basis.T @ basis
        bases.append(basis)
        transforms.append(transform)
        blocks.append(block)

    # Only the diagonal blocks are regularized. Off-diagonal blocks are
    # cross-products, so the within-view covariances use the same sample scale.
    stacked = np.hstack(bases)
    lhs = stacked.T @ stacked
    rhs = block_diag(*blocks)
    for index, block in enumerate(blocks):
        part = slice(index * rank, (index + 1) * rank)
        lhs[part, part] = block
    size = len(lhs)
    _, vectors = eigh(lhs, rhs, subset_by_index=[size - N_COMPONENTS, size - 1])
    vectors = vectors[:, ::-1]

    # Apply a common orientation within this fit. Separate conditions are
    # fitted independently and can still have different orientations.
    common = stacked @ vectors
    peak = np.argmax(np.abs(common), axis=0)
    signs = np.sign(common[peak, np.arange(N_COMPONENTS)])
    if np.any(signs == 0):
        raise ValueError("A common MCCA component is zero")
    weights = np.stack(transforms) @ (vectors * signs).reshape(len(x), rank, N_COMPONENTS)
    return x @ weights, weights


def fit_trials(views):
    """Fit all trials together, retaining the full 19-channel basis."""
    with threadpool_limits(limits=1, user_api="blas"):
        return _fit(views, rank=19, shrink=False)


def fit_group(views):
    """Fit one condition's participant reconstructions with Ledoit–Wolf shrinkage.

    Rows of each view index time–frequency points, with time varying fastest.
    The returned P and W have shapes (views, points, 3) and (views, channels, 3).
    """
    with threadpool_limits(limits=1, user_api="blas"):
        return _fit(views, rank=5, shrink=True)
