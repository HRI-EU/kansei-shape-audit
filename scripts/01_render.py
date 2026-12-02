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

from kansei_audit.config import CATEGORIES, RENDER_DIR, RESOLUTION, object_ids
from kansei_audit.rendering import RenderConfig, Renderer
from kansei_audit.shapenet import obj_path

renderer = Renderer(RenderConfig(resolution=RESOLUTION))
for cat in CATEGORIES:
    ids = object_ids(cat)
    failed = [m for m in ids if renderer.render(obj_path(cat, m), RENDER_DIR / cat / m, m) == 0]
    print(
        f"{cat}: {len(ids) - len(failed)}/{len(ids)} rendered",
        f"failed: {failed}" if failed else "",
    )
renderer.close()
