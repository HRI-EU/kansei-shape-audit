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
"""Figure 1: the 3 lowest and 3 highest scoring chairs on one axis per tier (Qwen3-VL-Embedding)."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from kansei_audit import data
from kansei_audit.config import ARROW, ENCODERS, FIG_DIR, RENDER_DIR, object_ids

CATEGORY = "chair"
ENCODER = "qwen"
VIEW = int(sys.argv[2]) if len(sys.argv) > 2 else 5
ROWS = [
    ("boxy→curvy", "#2F6FB5"),
    ("modern→traditional", "#C2661C"),
    ("sweet→sour", "#5F6B7A"),
]
K = 3
WIDTH = 3.33

render_root = Path(sys.argv[1]) if len(sys.argv) > 1 else RENDER_DIR / CATEGORY


def find_render(model_id: str) -> Path:
    hits = sorted(render_root.rglob(f"{model_id}*view{VIEW}*.png"))
    if not hits:
        raise FileNotFoundError(f"no render for {model_id} in {render_root}")
    return hits[0]


def crop(path: Path, pad: int = 6) -> Image.Image:
    img = np.asarray(Image.open(path).convert("RGB")).astype(int)
    mask = np.abs(img - img[0, 0]).sum(axis=2) > 12
    ys, xs = np.where(mask)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    side = max(y1 - y0, x1 - x0) + 2 * pad
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    canvas = np.full((side, side, 3), img[0, 0], dtype=np.uint8)
    part = img[y0 : y1 + 1, x0 : x1 + 1]
    oy, ox = side // 2 - (cy - y0), side // 2 - (cx - x0)
    canvas[oy : oy + part.shape[0], ox : ox + part.shape[1]] = part
    return Image.fromarray(canvas).convert("RGBA")


def transparent(img: Image.Image) -> np.ndarray:
    arr = np.asarray(img).copy()
    bg = arr[0, 0, :3].astype(int)
    arr[np.abs(arr[..., :3].astype(int) - bg).sum(axis=2) <= 12, 3] = 0
    return arr


ids = object_ids(CATEGORY)
S = data.scores(CATEGORY)
e = ENCODERS.index(ENCODER)

plt.rcParams.update({"font.family": "serif", "pdf.fonttype": 42})
fig = plt.figure(figsize=(WIDTH, 2.05))
n_slots = 2 * K + 1
row_h = 1 / len(ROWS)
label_h = 0.30 * row_h

for r, (pair, color) in enumerate(ROWS):
    high, low = pair.split(ARROW)
    order = np.argsort(S[pair][e])
    picks = [ids[i] for i in order[:K]] + [None] + [ids[i] for i in order[-K:]]
    top = 1 - r * row_h

    ax = fig.add_axes([0, top - label_h, 1, label_h])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    kw = {"color": color, "fontsize": 7, "fontweight": "bold", "va": "center"}
    ax.text(0.01, 0.45, low.upper(), ha="left", **kw)
    ax.text(0.99, 0.45, high.upper(), ha="right", **kw)
    ax.annotate(
        "",
        xy=(0.70, 0.45),
        xytext=(0.30, 0.45),
        arrowprops={"arrowstyle": "<->", "color": color, "lw": 0.9},
    )

    img_h = row_h - label_h
    slot_w = 1 / n_slots
    for s, model_id in enumerate(picks):
        gap = 0.06 * slot_w
        ax = fig.add_axes([s * slot_w + gap, top - label_h - img_h, slot_w - 2 * gap, img_h])
        ax.set_axis_off()
        if model_id is None:
            ax.text(0.5, 0.5, "···", ha="center", va="center", fontsize=10, color=color)
            continue
        ax.imshow(transparent(crop(find_render(model_id))))

FIG_DIR.mkdir(parents=True, exist_ok=True)
out = FIG_DIR / "fig_axes_per_tier.pdf"
fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.02)
print(f"wrote {out}")
