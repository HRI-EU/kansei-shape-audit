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

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, mannwhitneyu, rankdata, spearmanr
from sklearn.decomposition import PCA

from kansei_audit import data
from kansei_audit.config import CATEGORIES, CORE, ENCODERS, TIERS, probes
from kansei_audit.convergence import bootstrap_ci, convergence, pairwise, split_agreement

K_PCS = 20


def load_table() -> pd.DataFrame:
    rows = []
    for cat in CATEGORIES:
        S_of = data.scores(cat)
        for p in probes(cat):
            S = S_of[p["pair"]]
            rows.append(
                {
                    "category": cat,
                    "pair": p["pair"],
                    "tier": p["tier"],
                    "core": p["pair"] in CORE,
                    "conv": convergence(S),
                    "S": S,
                }
            )
    return pd.DataFrame(rows)


def tier_means(df: pd.DataFrame, col: str = "conv") -> pd.Series:
    return df.groupby("tier")[col].mean().reindex(TIERS)


def cl_ks(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    u, _ = mannwhitneyu(a, b, alternative="greater")
    return u / (len(a) * len(b)), ks_2samp(a, b).statistic


def tier_comparisons(df: pd.DataFrame) -> pd.DataFrame:
    v = {t: df[df.tier == t].conv.values for t in TIERS}
    rows = []
    for a, b in [
        ("affective", "irrelevant"),
        ("geometric", "irrelevant"),
        ("geometric", "affective"),
    ]:
        cl, ks = cl_ks(v[a], v[b])
        rows.append({"comparison": f"{a} > {b}", "CL": cl, "KS_D": ks})
    return pd.DataFrame(rows)


def encoder_matrix(df: pd.DataFrame) -> pd.DataFrame:
    mats = [pairwise(S) for S in df[df.tier == "affective"].S]
    return pd.DataFrame(np.mean(mats, axis=0), index=ENCODERS, columns=ENCODERS)


def subset_convergence(df: pd.DataFrame, encoders: list[str]) -> pd.Series:
    idx = [ENCODERS.index(e) for e in encoders]
    c = [convergence(S, idx) for S in df.S]
    return tier_means(df.assign(c=c), "c")


def k_subsets(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for k in range(2, len(ENCODERS) + 1):
        means = pd.DataFrame(
            [subset_convergence(df, list(sub)) for sub in combinations(ENCODERS, k)]
        )
        for t in TIERS:
            rows.append(
                {
                    "k": k,
                    "tier": t,
                    "min": means[t].min(),
                    "max": means[t].max(),
                    "n_subsets": len(means),
                }
            )
    return pd.DataFrame(rows)


def ensembles(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for k in (1, 2, 3):
        m = tier_means(df.assign(c=[split_agreement(S, k) for S in df.S]), "c")
        rows += [{"k": k, "tier": t, "split_agreement": m[t]} for t in TIERS]
    out = pd.DataFrame(rows)
    base = out[out.k == 1].set_index("tier").split_agreement
    out["spearman_brown"] = [
        k * base[t] / (1 + (k - 1) * base[t]) for k, t in zip(out.k, out.tier, strict=True)
    ]
    return out


def leave_one_out(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for t in TIERS:
        sub = df[df.tier == t]
        by_pair = [sub[sub.pair != p].conv.mean() for p in sub.pair.unique()]
        by_cat = [sub[sub.category != c].conv.mean() for c in CATEGORIES]
        rows.append(
            {
                "tier": t,
                "full": sub.conv.mean(),
                "pair_min": min(by_pair),
                "pair_max": max(by_pair),
                "n_pairs": sub.pair.nunique(),
                "cat_min": min(by_cat),
                "cat_max": max(by_cat),
            }
        )
    return pd.DataFrame(rows)


def classify(est: float, lo: float, threshold: float) -> str:
    if est <= threshold:
        return "withheld"
    return "suitable" if lo > threshold else "provisional"


def admission(df: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(seed)
    null = df[df.tier == "irrelevant"].conv.values
    null_boot = [rng.choice(null, len(null)).mean() for _ in range(2000)]
    thresholds = {
        "null_mean": float(null.mean()),
        "null_mean_upper_ci": float(np.percentile(null_boot, 97.5)),
        "null_p95": float(np.percentile(null, 95)),
    }
    aff = df[df.tier == "affective"].copy()
    cis = [bootstrap_ci(S, n_boot, rng) for S in aff.S]
    aff["ci_lo"] = [c[0] for c in cis]
    aff["ci_hi"] = [c[1] for c in cis]
    for name, thr in thresholds.items():
        aff[f"status_{name}"] = [
            classify(e, lo, thr) for e, lo in zip(aff.conv, aff.ci_lo, strict=True)
        ]
    aff = aff.drop(columns="S").sort_values("conv", ascending=False)
    return aff, thresholds


def categories(df: pd.DataFrame, n_boot: int = 1000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for cat in CATEGORIES:
        sub = df[(df.category == cat) & (df.tier == "affective")]
        core = [sub[sub.pair == p].S.iloc[0] for p in CORE]
        n = core[0].shape[1]
        boot = [
            np.mean([convergence(S[:, idx]) for S in core])
            for idx in (rng.integers(0, n, n) for _ in range(n_boot))
        ]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        geo = df[(df.category == cat) & (df.tier == "geometric")].conv.mean()
        rows.append(
            {
                "category": cat,
                "shared_core": np.mean([convergence(S) for S in core]),
                "lo": lo,
                "hi": hi,
                "full_vocab": sub.conv.mean(),
                "geometric": geo,
                **{p: sub[sub.pair == p].conv.iloc[0] for p in CORE},
            }
        )
    out = pd.DataFrame(rows).sort_values("shared_core", ascending=False)
    out["core_rank"] = out.shared_core.rank(ascending=False).astype(int)
    out["full_rank"] = out.full_vocab.rank(ascending=False).astype(int)
    return out


def reliability() -> pd.DataFrame:
    rows = []
    for cat in CATEGORIES:
        for enc in ENCODERS:
            V = data.view_embeddings(enc, cat)
            A, B = data.unit(V[:, :4].mean(1)), data.unit(V[:, 4:].mean(1))
            for pair, d in data.directions(enc, cat).items():
                d = d / np.linalg.norm(d)
                r = spearmanr(A @ d, B @ d).correlation
                if np.isnan(r) or r <= 0:
                    continue
                rows.append(
                    {
                        "category": cat,
                        "encoder": enc,
                        "pair": pair,
                        "reliability": min(2 * r / (1 + r), 1.0),
                    }
                )
    return pd.DataFrame(rows)


def disattenuated(df: pd.DataFrame, rel: pd.DataFrame) -> pd.Series:
    relmap = rel.set_index(["category", "encoder", "pair"]).reliability.to_dict()
    out = []
    for cat, pair, S in zip(df.category, df.pair, df.S, strict=True):
        C = pairwise(S)
        vals = []
        for i, j in combinations(range(len(ENCODERS)), 2):
            ri, rj = relmap.get((cat, ENCODERS[i], pair)), relmap.get((cat, ENCODERS[j], pair))
            if ri and rj:
                vals.append(min(C[i, j] / np.sqrt(ri * rj), 1.0))
        out.append(np.mean(vals) if vals else np.nan)
    return pd.Series(out, index=df.index)


def reliability_by_category(df: pd.DataFrame, rel: pd.DataFrame) -> pd.DataFrame:
    aff = df[df.tier == "affective"]
    out = aff.groupby("category")[["conv", "conv_dis"]].mean()
    out = out.join(rel.groupby("category").reliability.mean())
    return out.sort_values("reliability")


def alignment(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cat in CATEGORIES:
        per_enc = {}
        for enc in ENCODERS:
            X = data.object_embeddings(enc, cat)
            pca = PCA(n_components=K_PCS, svd_solver="full").fit(X - X.mean(0))
            dirs = data.directions(enc, cat)
            per_enc[enc] = (X, pca.components_, pca.explained_variance_ratio_, dirs)
        for pair in df[df.category == cat].pair:
            aps, variances = [], []
            for X, pcs, evr, dirs in per_enc.values():
                d = dirs[pair] / np.linalg.norm(dirs[pair])
                aps.append(float(np.sum((pcs @ d) ** 2 * evr)))
                variances.append(float(np.var(X @ d)))
            rows.append(
                {"category": cat, "pair": pair, "A_p": np.mean(aps), "proj_var": np.mean(variances)}
            )
    return df.merge(pd.DataFrame(rows), on=["category", "pair"])


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[float, float]:
    def resid(a, b):
        b1 = np.c_[np.ones_like(b), b]
        beta, *_ = np.linalg.lstsq(b1, a, rcond=None)
        return a - b1 @ beta

    zr = rankdata(z)
    r, p = spearmanr(resid(rankdata(x), zr), resid(rankdata(y), zr))
    return float(r), float(p)


def axis_reliability(rel: pd.DataFrame) -> pd.Series:
    return rel.groupby(["category", "pair"]).reliability.mean().clip(upper=1.0)


def random_directions(n_per_category: dict[str, int], seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for cat in CATEGORIES:
        X = {e: data.object_embeddings(e, cat) for e in ENCODERS}
        pca = {
            e: PCA(n_components=K_PCS, svd_solver="full").fit(X[e] - X[e].mean(0)) for e in ENCODERS
        }
        for _ in range(n_per_category[cat]):
            d = {e: data.unit(rng.normal(size=X[e].shape[1])) for e in ENCODERS}
            ap = np.mean(
                [
                    np.sum((pca[e].components_ @ d[e]) ** 2 * pca[e].explained_variance_ratio_)
                    for e in ENCODERS
                ]
            )
            S = np.stack([X[e] @ d[e] for e in ENCODERS])
            rows.append({"category": cat, "A_p": ap, "conv": convergence(S)})
    return pd.DataFrame(rows)


def orthogonality() -> tuple[pd.DataFrame, pd.Series]:
    rows, overlap = [], []
    simple, minimalist = "simple→complex", "minimalist→ornate"
    for cat in CATEGORIES:
        tier_of = {p["pair"]: p["tier"] for p in probes(cat)}
        for enc in ENCODERS:
            dirs = {k: v / np.linalg.norm(v) for k, v in data.directions(enc, cat).items()}
            V = {t: np.stack([d for k, d in dirs.items() if tier_of[k] == t]) for t in TIERS}
            within = np.abs(V["affective"] @ V["affective"].T)
            between = np.abs(V["affective"] @ V["geometric"].T)
            rows.append(
                {
                    "category": cat,
                    "encoder": enc,
                    "affective_within": within[np.triu_indices(len(within), 1)].mean(),
                    "affective_x_geometric": between.mean(),
                }
            )
            if minimalist in dirs:
                overlap.append(abs(float(dirs[simple] @ dirs[minimalist])))
    table = (
        pd.DataFrame(rows).groupby("encoder")[["affective_within", "affective_x_geometric"]].mean()
    )
    return table, pd.Series({"mean": np.mean(overlap), "max": np.max(overlap), "n": len(overlap)})


def sixth_encoder(df: pd.DataFrame) -> tuple[float, pd.Series]:
    rows = []
    for S in df.S:
        C = pairwise(S)
        for h in range(len(ENCODERS)):
            others = [i for i in range(len(ENCODERS)) if i != h]
            five = np.mean([C[a, b] for a, b in combinations(others, 2)])
            rows.append({"held_out": ENCODERS[h], "five": five, "held": C[h, others].mean()})
    loo = pd.DataFrame(rows)
    overall = spearmanr(loo.five, loo.held).correlation
    per = loo.groupby("held_out")[["five", "held"]].apply(
        lambda g: spearmanr(g.five, g.held).correlation
    )
    return float(overall), per.sort_values()


def specificity() -> dict[str, pd.DataFrame]:
    """Category-specific affective axes applied to their own and to every other category."""
    own_axes = {
        c: {p["pair"] for p in probes(c) if p["tier"] == "affective"} - set(CORE)
        for c in CATEGORIES
    }
    home = {}
    for c in CATEGORIES:
        for p in sorted(own_axes[c], key=[q["pair"] for q in probes(c)].index):
            home.setdefault(p, c)
    word_dirs = {}
    for c in CATEGORIES:
        for e in ENCODERS:
            for p, d in data.directions(e, c).items():
                word_dirs.setdefault((e, p), d / np.linalg.norm(d))
    rows = []
    for c in CATEGORIES:
        X = {e: data.object_embeddings(e, c) for e in ENCODERS}
        for p in home:
            S = np.stack([X[e] @ word_dirs[(e, p)] for e in ENCODERS])
            rows.append(
                {
                    "applied": c,
                    "pair": p,
                    "home": home[p],
                    "conv": convergence(S),
                    "own_home": c == home[p],
                    "own_vocab": p in own_axes[c],
                }
            )
    sp = pd.DataFrame(rows)
    out = {}
    for rule in ("own_vocab", "own_home"):
        own, foreign = sp[sp[rule]].conv, sp[~sp[rule]].conv
        u, pval = mannwhitneyu(own, foreign, alternative="greater")
        key = "applied" if rule == "own_vocab" else "home"
        per = sp.groupby([key, rule]).conv.mean().unstack()
        out[rule] = pd.DataFrame(
            [
                {
                    "own_mean": own.mean(),
                    "foreign_mean": foreign.mean(),
                    "n_own": len(own),
                    "n_foreign": len(foreign),
                    "CL": u / (len(own) * len(foreign)),
                    "p": pval,
                    "own_gt_foreign": int((per[True] > per[False]).sum()),
                    "reversed": ", ".join(per.index[per[True] <= per[False]]),
                }
            ]
        )
    return out
