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

import numpy as np

from kansei_audit.config import EMB_DIR, ENCODERS, SCORE_DIR, probes


def unit(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)


def view_embeddings(encoder: str, category: str) -> np.ndarray:
    return np.load(EMB_DIR / f"{encoder}_{category}.npy")


def object_embeddings(encoder: str, category: str) -> np.ndarray:
    return unit(view_embeddings(encoder, category).mean(axis=1))


def directions(encoder: str, category: str) -> dict[str, np.ndarray]:
    matrix = np.load(SCORE_DIR / f"directions_{encoder}_{category}.npy")
    return {p["pair"]: d for p, d in zip(probes(category), matrix, strict=True)}


def scores(category: str) -> dict[str, np.ndarray]:
    mats = {e: np.load(SCORE_DIR / f"projections_{e}_{category}.npy") for e in ENCODERS}
    return {
        p["pair"]: np.stack([mats[e][i] for e in ENCODERS]) for i, p in enumerate(probes(category))
    }
