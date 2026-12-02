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

import gc

import numpy as np
import torch

from kansei_audit import data
from kansei_audit.config import CATEGORIES, ENCODERS, SCORE_DIR, probes
from kansei_audit.encoders import get_encoder

SCORE_DIR.mkdir(parents=True, exist_ok=True)
for name in ENCODERS:
    enc = get_encoder(name)
    words = sorted({w for c in CATEGORIES for p in probes(c) for w in (p["word"], p["antonym"])})
    emb = dict(zip(words, enc.text(words), strict=True))
    for cat in CATEGORIES:
        D = np.stack([data.unit(emb[p["word"]] - emb[p["antonym"]]) for p in probes(cat)])
        X = data.object_embeddings(name, cat)
        np.save(SCORE_DIR / f"directions_{name}_{cat}.npy", D)
        np.save(SCORE_DIR / f"projections_{name}_{cat}.npy", D @ X.T)
    print(f"{name}: done")
    del enc
    gc.collect()
    torch.cuda.empty_cache()
