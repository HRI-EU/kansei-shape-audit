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

import random
from pathlib import Path

from kansei_audit.config import SHAPENET_ROOT, SYNSETS


def obj_path(category: str, model_id: str, root: Path = SHAPENET_ROOT) -> Path:
    return root / SYNSETS[category] / model_id / "models" / "model_normalized.obj"


def list_models(category: str, root: Path = SHAPENET_ROOT) -> list[str]:
    synset_dir = root / SYNSETS[category]
    return [
        d.name
        for d in sorted(synset_dir.iterdir())
        if d.is_dir() and obj_path(category, d.name, root).exists()
    ]


def sample(category: str, n: int, seed: int, root: Path = SHAPENET_ROOT) -> list[str]:
    models = list_models(category, root)
    random.seed(seed)
    return random.sample(models, min(n, len(models)))
