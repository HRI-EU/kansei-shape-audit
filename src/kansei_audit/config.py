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
