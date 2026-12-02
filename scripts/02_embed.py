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
