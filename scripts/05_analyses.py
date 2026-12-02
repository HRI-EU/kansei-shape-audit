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
"""Compute every number reported in Sections 4 and 5 and compare it with the paper."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from kansei_audit import analyses as an
from kansei_audit.config import CATEGORIES, RESULTS_DIR

lines = []
checks = []


def out(text: str = "") -> None:
    print(text)
    lines.append(text)


def check(name: str, value: float, paper: float, decimals: int) -> None:
    ok = abs(round(value, decimals) - paper) < 10**-decimals / 2 + 1e-12
    checks.append((name, value, paper, ok))


df = an.load_table()
tm = an.tier_means(df)
out("[4.1] tier means")
out(tm.round(3).to_string())
for t, v in [("geometric", 0.441), ("affective", 0.364), ("irrelevant", 0.135)]:
    check(f"tier mean {t}", tm[t], v, 3)

cmp = an.tier_comparisons(df)
out("\n[4.1] tier comparisons")
out(cmp.round(3).to_string(index=False))
for i, (cl, ks) in enumerate([(0.906, 0.70), (0.949, 0.81), (0.658, 0.33)]):
    check(f"CL {cmp.comparison[i]}", cmp.CL[i], cl, 3)
    check(f"KS {cmp.comparison[i]}", cmp.KS_D[i], ks, 2)

geo_axes = df[df.tier == "geometric"].groupby("pair").conv.mean().sort_values()
out(f"\nweakest geometric axis: {geo_axes.index[0]} {geo_axes.iloc[0]:.3f}")

mat = an.encoder_matrix(df)
out("\n[App. A] encoder agreement, affective axes")
out(mat.round(2).to_string())
off = mat.values[np.triu_indices(len(mat), 1)]
out(f"mean {off.mean():.3f}")
without = an.subset_convergence(df, [e for e in mat.index if e != "openclip"])
out(f"affective mean without OpenCLIP: {without['affective']:.3f}")
check("CLIP-OpenCLIP", mat.loc["clip", "openclip"], 0.34, 2)
check("SigLIP2-Qwen", mat.loc["siglip2", "qwen"], 0.47, 2)
check("affective without OpenCLIP", without["affective"], 0.38, 2)

out("\n[4.1] encoder subsets")
for label, sub in [
    ("SigLIP2 + Qwen", ["siglip2", "qwen"]),
    ("CLIP, OpenCLIP, FLAVA", ["clip", "openclip", "flava"]),
]:
    out(f"{label}: {an.subset_convergence(df, sub).round(3).to_dict()}")
row_means = (mat.sum(1) - 1) / (len(mat) - 1)
out(f"mean agreement with the other five: {row_means.round(3).to_dict()}")
an.k_subsets(df).to_csv(RESULTS_DIR / "k_subsets.csv", index=False)

cats = an.categories(df)
cats.to_csv(RESULTS_DIR / "categories.csv", index=False)
out("\n[4.2] categories (Fig. 3)")
out(cats.round(3).to_string(index=False))
r = spearmanr(cats.shared_core, cats.full_vocab).correlation
out(f"shared core vs full vocabulary: rho = {r:.2f}")
check("shared core min (bookshelf)", cats.shared_core.min(), 0.21, 2)
check("shared core max (jar)", cats.shared_core.max(), 0.51, 2)
check("full vocabulary min", cats.full_vocab.min(), 0.26, 2)
check("full vocabulary max", cats.full_vocab.max(), 0.53, 2)
check("shared core vs full rho", r, 0.71, 2)

aff = df[df.tier == "affective"]
per_axis = aff.groupby("pair").conv.agg(["mean", "size"]).sort_values("mean", ascending=False)
per_axis.to_csv(RESULTS_DIR / "affective_axes.csv")
out("\n[4.2] affective axes, mean over categories")
out(per_axis.round(3).to_string())
for pair, v in [
    ("minimalist→ornate", 0.53),
    ("elegant→messy", 0.39),
    ("luxurious→cheap", 0.30),
    ("masculine→feminine", 0.24),
    ("natural→artificial", 0.14),
]:
    check(f"axis {pair}", per_axis.loc[pair, "mean"], v, 2)

rel = an.reliability()
df["conv_dis"] = an.disattenuated(df, rel)
rc = an.reliability_by_category(df, rel)
out("\n[4.2] split-half reliability")
out(rc.round(3).to_string())
r_raw = spearmanr(rc.reliability, rc.conv).correlation
r_dis = spearmanr(rc.reliability, rc.conv_dis).correlation
out(f"reliability vs raw {r_raw:.2f}, vs corrected {r_dis:.2f}")
check("mean reliability", rc.reliability.mean(), 0.76, 2)
check("reliability bookshelf", rc.reliability["bookshelf"], 0.62, 2)
check("reliability jar", rc.reliability["jar"], 0.89, 2)
check("reliability vs raw", r_raw, 0.47, 2)
check("reliability vs corrected", r_dis, 0.10, 2)
check("corrected min", rc.conv_dis.min(), 0.31, 2)
check("corrected max", rc.conv_dis.max(), 0.58, 2)
t2 = (
    df.groupby("tier")[["conv", "conv_dis"]]
    .mean()
    .reindex(["geometric", "affective", "irrelevant"])
)
out("\n[Table 2] disattenuated convergence")
out(t2.round(3).to_string())
for t, v in [("geometric", 0.548), ("affective", 0.464), ("irrelevant", 0.184)]:
    check(f"Table 2 corrected {t}", t2.loc[t, "conv_dis"], v, 3)

al = an.alignment(df)
al.drop(columns="S").to_csv(RESULTS_DIR / "alignment.csv", index=False)
out("\n[4.3] alignment")
for t, v in [("geometric", 0.78), ("affective", 0.72), ("irrelevant", 0.24)]:
    s = al[al.tier == t]
    rho, p = spearmanr(s.A_p, s.conv)
    r_var = spearmanr(s.proj_var, s.conv).correlation
    r_ap_var = spearmanr(s.A_p, s.proj_var).correlation
    out(f"{t}: rho = {rho:.3f} (p = {p:.1e}), var ~ conv {r_var:.3f}, A_p ~ var {r_ap_var:.3f}")
    check(f"alignment {t}", rho, v, 2)
out(f"affective A_p max {al[al.tier == 'affective'].A_p.max():.2e}")

axis_rel = an.axis_reliability(rel)
al["conv_axis_dis"] = [
    min(c / axis_rel.get((cat, p), np.nan), 1.0)
    for c, cat, p in zip(al.conv, al.category, al.pair, strict=True)
]
for t, v in [("affective", 0.47), ("geometric", 0.53), ("irrelevant", 0.15)]:
    s = al[al.tier == t].dropna(subset=["conv_axis_dis"])
    pr, pp = an.partial_spearman(s.A_p.values, s.conv_axis_dis.values, s.proj_var.values)
    out(f"partial {t}: rho = {pr:.3f} (p = {pp:.1e})")
    check(f"partial alignment {t}", pr, v, 2)

within = []
for cat in CATEGORIES:
    s = al[al.category == cat]
    a = s[s.tier == "affective"]
    within.append(
        {
            "category": cat,
            "all_tiers": spearmanr(s.A_p, s.conv).correlation,
            "affective": spearmanr(a.A_p, a.conv).correlation,
            "affective_p": spearmanr(a.A_p, a.conv).pvalue,
        }
    )
within = pd.DataFrame(within)
out(within.round(3).to_string(index=False))
check("within-category min (all tiers)", within.all_tiers.min(), 0.66, 2)
check("within-category max (all tiers)", within.all_tiers.max(), 0.87, 2)
check("within-category affective median", within.affective.median(), 0.79, 2)

n_aff = aff.groupby("category").size().to_dict()
rnd = an.random_directions(n_aff)
rho, p = spearmanr(rnd.A_p, rnd.conv)
out(
    f"\nrandom directions (n = {len(rnd)}): A_p mean {rnd.A_p.mean():.1e}, "
    f"rho {rho:.2f} (p = {p:.2f}), convergence {rnd.conv.mean():.3f}"
)
check("random rho", rho, -0.05, 2)
check("random p", p, 0.65, 2)
check("random convergence", rnd.conv.mean(), 0.002, 3)

gv = cats.set_index("category")[["geometric", "full_vocab"]]
out("\n[4.3] geometric vs affective per category")
out(gv.round(2).to_string())

ortho, overlap = an.orthogonality()
out("\n[Table 3] direction orthogonality")
out(ortho.round(2).to_string())
out(f"simple-complex x minimalist-ornate: mean {overlap['mean']:.2f}, max {overlap['max']:.2f}")
check("simple x minimalist mean", overlap["mean"], 0.24, 2)
check("simple x minimalist max", overlap["max"], 0.42, 2)

overall, per = an.sixth_encoder(df)
out("\n[Table 4] sixth-encoder prediction")
out(per.round(2).to_string())
out(f"overall {overall:.2f}")
check("sixth encoder overall", overall, 0.72, 2)
for enc, v in [
    ("flava", 0.67),
    ("openclip", 0.69),
    ("qwen", 0.74),
    ("clip", 0.75),
    ("align", 0.76),
    ("siglip2", 0.80),
]:
    check(f"sixth encoder {enc}", per[enc], v, 2)

out("\n[4.4] object specificity")
spec = an.specificity()
for rule, table in spec.items():
    out(f"{rule}:\n{table.round(3).to_string(index=False)}")
s = spec["own_home"].iloc[0]
check("specificity own", s.own_mean, 0.35, 2)
check("specificity foreign", s.foreign_mean, 0.28, 2)
check("specificity CL", s.CL, 0.63, 2)

ens = an.ensembles(df)
ens.to_csv(RESULTS_DIR / "ensembles.csv", index=False)
out("\n[4.4] encoder ensembles")
out(ens.round(3).to_string(index=False))
e3 = ens[ens.k == 3].set_index("tier")
check("ensemble affective", e3.loc["affective", "split_agreement"], 0.598, 3)
check("ensemble irrelevant", e3.loc["irrelevant", "split_agreement"], 0.294, 3)
check("ensemble geometric", e3.loc["geometric", "split_agreement"], 0.671, 3)

loo = an.leave_one_out(df)
out("\n[4.4] leave-one-out")
out(loo.round(3).to_string(index=False))
la = loo.set_index("tier")
check("LOO pair min", la.loc["affective", "pair_min"], 0.345, 3)
check("LOO pair max", la.loc["affective", "pair_max"], 0.373, 3)
check("LOO category min", la.loc["affective", "cat_min"], 0.345, 3)
check("LOO category max", la.loc["affective", "cat_max"], 0.376, 3)

ranked = pd.read_csv(RESULTS_DIR / "affective_controls.csv")
counts = ranked.status_null_p95.value_counts()
out(f"\n[5.1] admission rule: {counts.to_dict()}")
for k, v in [("suitable", 42), ("provisional", 13), ("withheld", 23)]:
    check(f"admission {k}", counts.get(k, 0), v, 0)

(RESULTS_DIR / "paper_numbers.txt").write_text("\n".join(lines) + "\n")

print("\n[check] code vs paper")
print(f"{'':<36} {'code':>8} {'paper':>8}")
for name, value, paper, ok in checks:
    print(f"{name:<36} {value:>8.4g} {paper:>8} {'' if ok else 'DIFF'}".rstrip())
print(f"\n{sum(c[3] for c in checks)}/{len(checks)} match")
