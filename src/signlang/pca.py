"""PCA features for Stage 2: fit on the training split only, then the same softmax.

The PCA is fitted once with the largest number of components needed (500);
the first k columns of its scores are exactly the k-component features, so
every k in the sweep slices one projection instead of refitting.
"""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from .metrics import accuracy, macro_f1
from .softmax import fit_softmax
from .timing import Timer


def fit_pca(X_train, n_components=500, random_state=42):
    """Fit PCA on the training images only. Returns (pca, fit_seconds)."""
    pca = PCA(n_components=n_components, svd_solver="randomized",
              random_state=random_state)
    with Timer() as t:
        pca.fit(X_train)
    return pca, t.seconds


def cumulative_evr(pca):
    """Cumulative explained variance ratio; entry k-1 is EVR(k)."""
    return np.cumsum(pca.explained_variance_ratio_)


def smallest_k(pca, target):
    """Smallest k whose cumulative explained variance reaches `target`,
    or None if the fitted components never reach it."""
    cum = cumulative_evr(pca)
    hits = np.flatnonzero(cum >= target)
    return int(hits[0]) + 1 if hits.size else None


def project(pca, X, k=None):
    """Scores on the first k components (all fitted components if k is None)."""
    Z = pca.transform(X)
    return Z if k is None else Z[:, :k]


def reconstruct(pca, Z, k):
    """Images rebuilt from the first k scores: mean + sum of z_m * v_m."""
    Z = np.asarray(Z)[:, :k]
    return pca.mean_ + Z @ pca.components_[:k]


def mse(a, b):
    """Mean squared pixel error per image."""
    return np.mean((np.asarray(a) - np.asarray(b)) ** 2, axis=1)


def sweep_k(Z_train, y_train, Z_val, y_val, ks, C, evr=None, **fit_kwargs):
    """Fit the softmax on the first k scores for every k.

    `Z_train` and `Z_val` are the full projections (500 columns); each k uses
    a slice. Returns one row per k with validation accuracy, macro-F1, fit
    time, iterations, convergence and (if `evr` is given) EVR(k), plus a dict
    {k: fitted model}.
    """
    rows, models = [], {}
    for k in ks:
        model, info = fit_softmax(Z_train[:, :k], y_train, C, **fit_kwargs)
        pred = model.predict(Z_val[:, :k])
        row = {"k": k, "val_acc": accuracy(y_val, pred),
               "val_f1": macro_f1(y_val, pred), **info}
        if evr is not None:
            row["evr"] = float(evr[k - 1])
        rows.append(row)
        models[k] = model
    return pd.DataFrame(rows), models


def propose_k(sweep, tolerance=0.005):
    """Decision D-10: smallest k whose validation accuracy is within
    `tolerance` (0.005 = 0.5 percentage points) of the best in the sweep."""
    best = sweep["val_acc"].max()
    ok = sweep.loc[sweep["val_acc"] >= best - tolerance, "k"]
    return int(ok.min())
