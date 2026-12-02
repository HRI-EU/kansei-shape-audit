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
"""Figures 2-4 and the 78-control table (Table 6) from the files in results/."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm, to_rgb
from matplotlib.lines import Line2D

from kansei_audit.config import ARROW, CORE, FIG_DIR, RESULTS_DIR

FIG_DIR.mkdir(parents=True, exist_ok=True)
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8.5,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "axes.linewidth": 0.8,
    }
)
COLORS = {"geometric": "#2F6FB5", "affective": "#C2661C", "irrelevant": "#8E8E96"}
NULL = "#C44E52"
rng = np.random.default_rng(0)

conv = pd.read_csv(RESULTS_DIR / "convergence.csv")
null_mean = conv[conv.tier == "irrelevant"].conv.mean()


def lighten(c, amount=0.85):
    return tuple(x + (1 - x) * amount for x in to_rgb(c))


# Figure 2: convergence by tier
fig, ax = plt.subplots(figsize=(3.4, 3.0))
ax.axhline(0, color="#cccccc", lw=0.7, zorder=1)
data = [conv[conv.tier == t].conv.values for t in COLORS]
bp = ax.boxplot(
    data,
    positions=range(3),
    widths=0.48,
    showfliers=False,
    whis=(5, 95),
    patch_artist=True,
    zorder=3,
)
for i, col in enumerate(COLORS.values()):
    bp["boxes"][i].set(facecolor=lighten(col), edgecolor=col, linewidth=1.2)
    bp["medians"][i].set(color=col, linewidth=2.0)
    for item in bp["whiskers"][2 * i : 2 * i + 2] + bp["caps"][2 * i : 2 * i + 2]:
        item.set(color=col, linewidth=1.1)
for i, (v, col) in enumerate(zip(data, COLORS.values(), strict=True)):
    ax.scatter(rng.normal(i, 0.065, len(v)), v, s=11, color=col, alpha=0.38, edgecolors="none")
    ax.scatter([i], [v.mean()], marker="D", s=20, facecolor="white", edgecolor=col, zorder=5)
    ax.text(i + 0.27, v.mean(), f"{v.mean():.2f}", fontsize=7.5, color=col, va="center")
ax.set_xticks(range(3))
ax.set_xticklabels([f"{t.capitalize()}\nn={len(v)}" for t, v in zip(COLORS, data, strict=True)])
ax.set_ylabel(r"Convergence $\bar{\rho}_p$")
ax.spines[["top", "right"]].set_visible(False)
fig.savefig(FIG_DIR / "fig_tier_distributions.pdf")

# Figure 3: shared-core convergence by category
cats = pd.read_csv(RESULTS_DIR / "categories.csv")
labels = [p.replace(ARROW, "\u2013") for p in CORE]
fig = plt.figure(figsize=(6.2, 4.0))
gs = fig.add_gridspec(
    2, 2, width_ratios=[1.15, 1.0], height_ratios=[1.0, 0.18], wspace=0.14, hspace=0.42
)
ax1, ax2, cax = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0])
heat = cats[CORE].values
im = ax1.imshow(
    heat, cmap="RdYlBu_r", norm=TwoSlopeNorm(vmin=0, vcenter=null_mean, vmax=0.7), aspect="auto"
)
for i, j in np.ndindex(heat.shape):
    v = heat[i, j]
    ax1.text(
        j,
        i,
        f"{v:.2f}",
        ha="center",
        va="center",
        fontsize=7,
        color="white" if v > 0.48 or v < 0.05 else "#1a1a1a",
    )
ax1.set_xticks(range(3))
ax1.set_xticklabels(labels, rotation=25, ha="right", rotation_mode="anchor")
ax1.set_yticks(range(len(cats)))
ax1.set_yticklabels(cats.category.str.capitalize())
ax1.tick_params(length=0)
cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[0, null_mean, 0.35, 0.7])
cb.ax.set_xticklabels(["0", f"null\n{null_mean:.2f}", "0.35", "0.70"], fontsize=7)
cb.set_label(r"Core-pair convergence $\bar{\rho}_p$", fontsize=8)
y = np.arange(len(cats))
ax2.axvspan(0, null_mean, color=NULL, alpha=0.08, lw=0)
ax2.axvline(null_mean, color=NULL, ls="--", lw=1.0)
ax2.barh(y, cats.shared_core, height=0.42, color=COLORS["affective"], alpha=0.88)
ax2.errorbar(
    cats.shared_core,
    y,
    xerr=[cats.shared_core - cats.lo, cats.hi - cats.shared_core],
    fmt="none",
    ecolor="#2b2b2b",
    elinewidth=1.0,
    capsize=2.2,
)
ax2.scatter(cats.full_vocab, y, s=18, facecolors="white", edgecolors="#2b2b2b", zorder=5)
ax2.set_yticks(y)
ax2.set_yticklabels([])
ax2.set_ylim(len(cats) - 0.5, -0.5)
ax2.set_xlim(0, 0.6)
ax2.set_xlabel(r"Category mean $\bar{\rho}$")
ax2.legend(
    handles=[
        Line2D([], [], color=NULL, ls="--", lw=1.0, label="irrelevant null"),
        Line2D(
            [],
            [],
            marker="o",
            ls="none",
            markerfacecolor="white",
            markeredgecolor="#2b2b2b",
            label="full-vocabulary",
        ),
    ],
    loc="upper center",
    bbox_to_anchor=(0.5, -0.2),
    frameon=False,
)
ax2.spines[["top", "right"]].set_visible(False)
fig.savefig(FIG_DIR / "fig_audit_marginal_combined.pdf")

# Figure 4: alignment vs convergence
al = pd.read_csv(RESULTS_DIR / "alignment.csv")
fig, ax = plt.subplots(figsize=(3.4, 2.9))
handles = []
for tier, col in COLORS.items():
    s = al[al.tier == tier]
    x, yv = s.A_p.values * 1e3, s.conv.values
    xs = np.linspace(x.min(), x.max(), 60)
    boot = np.empty((400, len(xs)))
    for b in range(400):
        idx = rng.integers(0, len(x), len(x))
        m, c = np.polyfit(x[idx], yv[idx], 1)
        boot[b] = c + m * xs
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    m, c = np.polyfit(x, yv, 1)
    ax.fill_between(xs, lo, hi, color=col, alpha=0.13, lw=0)
    ax.plot(xs, c + m * xs, color=col, lw=1.5)
    ax.scatter(x, yv, s=9, color=col, alpha=0.55, edgecolors="none")
    rho = pd.Series(s.A_p.values).corr(pd.Series(yv), method="spearman")
    handles.append(
        Line2D(
            [],
            [],
            color=col,
            marker="o",
            lw=1.5,
            ms=4,
            label=f"{tier.capitalize()} ($\\rho$={rho:.2f})",
        )
    )
ax.set_xlabel(r"Variation-subspace alignment $A_p$ ($\times 10^{-3}$)")
ax.set_ylabel(r"Convergence $\bar{\rho}_p$")
ax.legend(handles=handles, frameon=False, loc="upper left")
ax.spines[["top", "right"]].set_visible(False)
fig.savefig(FIG_DIR / "fig_alignment_scatter.pdf")

# Table 6: all affective controls
ranked = pd.read_csv(RESULTS_DIR / "affective_controls.csv").sort_values("conv", ascending=False)


def block(part: pd.DataFrame) -> str:
    rows = [
        f"{r.category.capitalize()} & {r.pair.replace(ARROW, '--')}{'$^*$' if r.core else ''} & "
        f"{r.conv:.2f} & [{r.ci_lo:.2f}, {r.ci_hi:.2f}] & {r.status_null_p95} \\\\"
        for r in part.itertuples()
    ]
    head = (
        "\\begin{tabular}{llccl}\n\\toprule\n"
        "Category & Axis & $\\bar\\rho$ & 95\\% CI & Status \\\\\n\\midrule"
    )
    return "\n".join([head, *rows, "\\bottomrule\n\\end{tabular}"])


half = (len(ranked) + 1) // 2
(FIG_DIR / "table_affective_controls.tex").write_text(
    block(ranked.iloc[:half]) + "\n\\hspace{2em}\n" + block(ranked.iloc[half:]) + "\n"
)
print(f"wrote {FIG_DIR}")
