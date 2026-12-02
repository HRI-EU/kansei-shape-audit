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

from kansei_audit.analyses import admission, load_table, tier_means
from kansei_audit.config import RESULTS_DIR

RESULTS_DIR.mkdir(exist_ok=True)
df = load_table()
df.drop(columns="S").to_csv(RESULTS_DIR / "convergence.csv", index=False)
print(df.groupby("tier").conv.agg(["mean", "size"]).round(3).to_string())

ranked, thresholds = admission(df)
ranked.to_csv(RESULTS_DIR / "affective_controls.csv", index=False)
print("thresholds:", {k: round(v, 3) for k, v in thresholds.items()})
for name in thresholds:
    print(name, ranked[f"status_{name}"].value_counts().to_dict())
print(tier_means(df).round(3).to_dict())
