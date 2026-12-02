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
"""Table 5: bipolar pair vs single pole vs sentence template."""

from __future__ import annotations

import gc

import numpy as np
import pandas as pd
import torch

from kansei_audit import data
from kansei_audit.config import CATEGORIES, ENCODERS, RESULTS_DIR, TIERS, probes
from kansei_audit.convergence import convergence
from kansei_audit.encoders import get_encoder


def sentence(word: str, category: str) -> str:
    article = "an" if word[0].lower() in "aeiou" else "a"
    return f"{article} {word} {category}"


projections = {}
for name in ENCODERS:
    enc = get_encoder(name)
    for cat in CATEGORIES:
        X = data.object_embeddings(name, cat)
        for p in probes(cat):
            w, a = p["word"], p["antonym"]
            tw, ta = enc.text([w, a])
            sw, sa = enc.text([sentence(w, cat), sentence(a, cat)])
            dirs = {
                "bipolar": data.unit(tw - ta),
                "single_pole": data.unit(tw),
                "sentence": data.unit(sw - sa),
            }
            for variant, d in dirs.items():
                projections.setdefault((variant, cat, p["pair"], p["tier"]), {})[name] = X @ d
    print(f"{name}: done")
    del enc
    gc.collect()
    torch.cuda.empty_cache()

rows = [
    {
        "variant": v,
        "category": c,
        "pair": p,
        "tier": t,
        "conv": convergence(np.stack([s[e] for e in ENCODERS])),
    }
    for (v, c, p, t), s in projections.items()
]
res = pd.DataFrame(rows)
res.to_csv(RESULTS_DIR / "prompt_ablation.csv", index=False)
table = res.groupby(["variant", "tier"]).conv.mean().unstack()[TIERS]
table["affective_minus_null"] = table.affective - table.irrelevant
print(table.round(2).to_string())
