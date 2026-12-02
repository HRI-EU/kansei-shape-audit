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
"""Draw the ShapeNet sample (500 per category, seed 42).

The object IDs used in the paper are already in data/object_ids/. Objects that failed to
render were dropped there, so this script is only needed to see how the sample was drawn.
"""

from __future__ import annotations

import json

from kansei_audit.config import CATEGORIES, N_SHAPES, SEED, WORK_DIR
from kansei_audit.shapenet import sample

out = WORK_DIR / "sample"
out.mkdir(parents=True, exist_ok=True)
for cat in CATEGORIES:
    ids = sample(cat, N_SHAPES, SEED)
    (out / f"{cat}.json").write_text(json.dumps(sorted(ids), indent=1))
    print(f"{cat}: {len(ids)}")
