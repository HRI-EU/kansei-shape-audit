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

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
WORK_DIR = Path(os.environ.get("KANSEI_WORK", ROOT / "work"))
RENDER_DIR = WORK_DIR / "renders"
EMB_DIR = WORK_DIR / "embeddings"
SCORE_DIR = WORK_DIR / "scores"
FIG_DIR = WORK_DIR / "figures"

SHAPENET_ROOT = Path(os.environ.get("SHAPENET_ROOT", "ShapeNetCore.v2"))
SYNSETS = {
    "chair": "03001627",
    "lamp": "03636649",
    "bottle": "02876657",
    "table": "04379243",
    "sofa": "04256520",
    "jar": "03593526",
    "clock": "03046257",
    "car": "02958343",
    "cabinet": "02933112",
    "bookshelf": "02871439",
}
CATEGORIES = list(SYNSETS)
ENCODERS = ["clip", "openclip", "siglip2", "align", "flava", "qwen"]
TIERS = ["geometric", "affective", "irrelevant"]

N_SHAPES = 500
SEED = 42
N_VIEWS = 8
RESOLUTION = 512
ARROW = "→"


def pair_name(word: str, antonym: str) -> str:
    return f"{word}{ARROW}{antonym}"


def vocabulary() -> dict:
    return json.loads((DATA_DIR / "vocabulary.json").read_text())


CORE = [pair_name(w, a) for w, a in vocabulary()["core"]]


def probes(category: str) -> list[dict]:
    voc = vocabulary()
    lists = {
        "geometric": voc["geometric"],
        "affective": voc["affective"][category],
        "irrelevant": voc["irrelevant"],
    }
    return [
        {"pair": pair_name(w, a), "word": w, "antonym": a, "tier": tier}
        for tier in TIERS
        for w, a in lists[tier]
    ]


def object_ids(category: str) -> list[str]:
    return json.loads((DATA_DIR / "object_ids" / f"{category}.json").read_text())
