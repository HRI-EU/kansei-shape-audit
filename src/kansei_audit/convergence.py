#
#  Copyright (c) 2026
#  Honda Research Institute Europe GmbH
#  Carl-Legien-Str. 30
#  63073 Offenbach/Main
#  Germany
#
#  UNPUBLISHED PROPRIETARY MATERIAL.
#  ALL RIGHTS RESERVED.
#
#  SPDX-License-Identifier: LicenseRef-Proprietary
#
from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.stats import rankdata


def convergence(S: np.ndarray, rows: list[int] | None = None) -> float:
    """Mean pairwise Spearman correlation between the rows of S (encoders x objects)."""
    S = S if rows is None else S[rows]
    R = np.stack([rankdata(s) for s in S])
    C = np.corrcoef(R)
    return float(C[np.triu_indices(len(R), 1)].mean())


def pairwise(S: np.ndarray) -> np.ndarray:
    R = np.stack([rankdata(s) for s in S])
    return np.corrcoef(R)


def bootstrap_ci(S: np.ndarray, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    n = S.shape[1]
    vals = np.array([convergence(S[:, rng.integers(0, n, n)]) for _ in range(n_boot)])
    return np.percentile(vals, [2.5, 97.5])


def split_agreement(S: np.ndarray, k: int) -> float:
    """Mean agreement between rank-averaged rankings of two disjoint groups of k encoders."""
    R = np.stack([rankdata(s) for s in S])
    idx = range(len(S))
    splits = [
        (a, b)
        for a in combinations(idx, k)
        for b in combinations(idx, k)
        if a < b and not set(a) & set(b)
    ]
    vals = [
        np.corrcoef(rankdata(R[list(a)].mean(0)), rankdata(R[list(b)].mean(0)))[0, 1]
        for a, b in splits
    ]
    return float(np.mean(vals))
