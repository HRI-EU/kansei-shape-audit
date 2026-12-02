#
#  BSD 3-Clause License
#
#  Copyright (c) 2026, Honda Research Institute Europe GmbH
#  All rights reserved.
#
#  Redistribution and use in source and binary forms, with or without
#  modification, are permitted provided that the following conditions are met:
#
#  1. Redistributions of source code must retain the above copyright notice, this
#     list of conditions and the following disclaimer.
#
#  2. Redistributions in binary form must reproduce the above copyright notice,
#     this list of conditions and the following disclaimer in the documentation
#     and/or other materials provided with the distribution.
#
#  3. Neither the name of the copyright holder nor the names of its
#     contributors may be used to endorse or promote products derived from
#     this software without specific prior written permission.
#
#  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
#  AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
#  IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
#  DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
#  FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
#  DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
#  SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
#  CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
#  OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
#  OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
#  SPDX-License-Identifier: BSD-3-Clause
#
#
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
