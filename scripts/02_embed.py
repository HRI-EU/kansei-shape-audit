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
from PIL import Image

from kansei_audit.config import CATEGORIES, EMB_DIR, ENCODERS, N_VIEWS, RENDER_DIR, object_ids
from kansei_audit.encoders import get_encoder

EMB_DIR.mkdir(parents=True, exist_ok=True)
for name in ENCODERS:
    enc = get_encoder(name)
    for cat in CATEGORIES:
        out = EMB_DIR / f"{name}_{cat}.npy"
        if out.exists():
            continue
        ids = object_ids(cat)
        paths = [RENDER_DIR / cat / m / f"{m}_view{i}.png" for m in ids for i in range(N_VIEWS)]
        images = [Image.open(p).convert("RGB") for p in paths]
        emb = enc.images(images).reshape(len(ids), N_VIEWS, -1).astype(np.float32)
        np.save(out, emb)
        print(f"{name} {cat}: {emb.shape}")
    del enc
    gc.collect()
    torch.cuda.empty_cache()
