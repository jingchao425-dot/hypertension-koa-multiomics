#!/usr/bin/env python3
"""
02_bulk_meta_and_cv.py
======================
Manuscript mapping: Methods 2.3 / Results 3.2; Tables S4-S5; Fig 2, Fig S2.

Implements:
1. Three-tissue KOA bulk transcriptomic meta-analysis across ~11,802 shared genes:
   - GSE51588 (subchondral bone [SCB], 40 OA vs 10 Ctrl; paired MT/LT regions)
   - GSE114007 (cartilage RNA-seq, 20 OA vs 18 Ctrl; log2(CPM + 1))
   - GSE55235 (synovium microarray, 10 OA vs 10 Ctrl; log2(max(x, 0) + 1))
   Probe collapsing by maximum mean expression across samples.
2. Per-cohort Welch's t-test, Hedges' g with exact Hedges-Olkin variance,
   DerSimonian-Laird (DL) random-effects meta-analysis, I^2 heterogeneity,
   BH-FDR, Stouffer Z, and Fisher combined P.
3. Donor-averaged sensitivity analysis for GSE51588 paired MT/LT regions
   (20 OA vs 5 Ctrl donors).
4. Four-target L2-regularized logistic regression benchmark (EDNRA, AVPR1A,
   ACE, NR3C2; C=1.0) across GSE51588, GSE114007, GSE55235, GSE75360, GSE74144:
   - 5-fold stratified CV (seed=42)
   - Donor-level GroupKFold for GSE51588
   - Analytical DeLong 95% CI for AUC
   - Brier score, calibration curve, and Decision Curve Analysis (DCA)

Conventions:
- Global random seed: 42
- Two-sided alpha: 0.05
- Confirmatory: BH-FDR < 0.05; Exploratory: nominal P < 0.05
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

SEED = 42
ALPHA = 0.05
FOUR_TARGETS = ["EDNRA", "AVPR1A", "ACE", "NR3C2"]


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    q = np.full_like(p, np.nan)
    mask = np.isfinite(p)
    if mask.any():
        _, q[mask], _, _ = multipletests(p[mask], alpha=ALPHA, method="fdr_bh")
    return q


def collapse_probes_max_mean(expr: pd.DataFrame, gene_col: str = "SYMBOL") -> pd.DataFrame:
    """Collapse duplicate gene probes/transcripts by retaining max mean expression."""
    df = expr.copy()
    num_cols = [c for c in df.columns if c != gene_col]
    df["_mean"] = df[num_cols].mean(axis=1)
    df = df.sort_values("_mean", ascending=False).drop_duplicates(subset=[gene_col], keep="first")
    df = df.drop(columns=["_mean"]).set_index(gene_col)
    return df


def log2_cpm_plus_1(counts: pd.DataFrame) -> pd.DataFrame:
    """Compute log2(CPM + 1) transform for RNA-seq count matrices."""
    arr = np.maximum(counts.to_numpy(dtype=float), 0.0)
    lib_sizes = np.sum(arr, axis=0, keepdims=True)
    lib_sizes[lib_sizes == 0] = 1.0
    cpm = (arr / lib_sizes) * 1e6
    return pd.DataFrame(np.log2(cpm + 1.0), index=counts.index, columns=counts.columns)


def log2_clipped_plus_1(expr: pd.DataFrame) -> pd.DataFrame:
    """Compute log2(max(x, 0) + 1) transform for microarray intensities."""
    arr = np.log2(np.maximum(expr.to_numpy(dtype=float), 0.0) + 1.0)
    return pd.DataFrame(arr, index=expr.index, columns=expr.columns)


def hedges_g_welch(oa: np.ndarray, ctrl: np.ndarray) -> Tuple[float, float, float, float]:
    """Compute Welch's t-test p-value, Hedges' g, exact Hedges-Olkin variance, and signed z."""
    oa = oa[np.isfinite(oa)]
    ctrl = ctrl[np.isfinite(ctrl)]
    n1, n0 = len(oa), len(ctrl)
    if n1 < 2 or n0 < 2:
        return np.nan, np.nan, np.nan, np.nan

    t_stat, p_val = stats.ttest_ind(oa, ctrl, equal_var=False)
    m1, m0 = np.mean(oa), np.mean(ctrl)
    v1, v0 = np.var(oa, ddof=1), np.var(ctrl, ddof=1)
    df = n1 + n0 - 2
    s_pool = math.sqrt(((n1 - 1) * v1 + (n0 - 1) * v0) / df)
    if s_pool == 0:
        return 0.0, 0.0, np.nan, 0.0

    d = (m1 - m0) / s_pool
    J = 1.0 - (3.0 / (4.0 * df - 1.0))  # exact small-sample correction approximation
    g = J * d
    # Hedges-Olkin unbiased variance
    var_g = (n1 + n0) / (n1 * n0) + (g ** 2) / (2.0 * (n1 + n0))
    # Signed Stouffer z from two-sided p
    z_abs = stats.norm.isf(max(p_val, 1e-300) / 2.0)
    z_signed = float(math.copysign(z_abs, m1 - m0))
    return float(g), float(var_g), float(p_val), z_signed


def dersimonian_laird_meta(effects: np.ndarray, variances: np.ndarray) -> Dict[str, float]:
    """DerSimonian-Laird random-effects meta-analysis with I^2 heterogeneity."""
    mask = np.isfinite(effects) & np.isfinite(variances) & (variances > 0)
    y = effects[mask]
    v = variances[mask]
    k = len(y)
    if k == 0:
        return {"g_dl": np.nan, "se_dl": np.nan, "p_dl": np.nan, "tau2": np.nan, "Q": np.nan, "I2_pct": np.nan}
    if k == 1:
        se = math.sqrt(v[0])
        p = float(2.0 * stats.norm.sf(abs(y[0] / se)))
        return {"g_dl": float(y[0]), "se_dl": se, "p_dl": p, "tau2": 0.0, "Q": 0.0, "I2_pct": 0.0}

    w_fe = 1.0 / v
    mu_fe = np.sum(w_fe * y) / np.sum(w_fe)
    Q = float(np.sum(w_fe * (y - mu_fe) ** 2))
    C = float(np.sum(w_fe) - np.sum(w_fe ** 2) / np.sum(w_fe))
    tau2 = max(0.0, (Q - (k - 1)) / C) if C > 0 else 0.0
    w_re = 1.0 / (v + tau2)
    mu_re = float(np.sum(w_re * y) / np.sum(w_re))
    se_re = float(math.sqrt(1.0 / np.sum(w_re)))
    z = mu_re / se_re if se_re > 0 else np.nan
    p = float(2.0 * stats.norm.sf(abs(z))) if np.isfinite(z) else np.nan
    I2 = max(0.0, (Q - (k - 1)) / Q) * 100.0 if Q > 0 else 0.0
    return {"g_dl": mu_re, "se_dl": se_re, "p_dl": p, "tau2": tau2, "Q": Q, "I2_pct": I2}


def stouffer_fisher_combined(z_scores: np.ndarray, p_values: np.ndarray) -> Tuple[float, float, float]:
    """Compute Stouffer Z, Stouffer two-sided P, and Fisher combined P."""
    zm = z_scores[np.isfinite(z_scores)]
    pm = p_values[np.isfinite(p_values)]
    if len(zm) > 0:
        z_stouffer = float(np.sum(zm) / math.sqrt(len(zm)))
        p_stouffer = float(2.0 * stats.norm.sf(abs(z_stouffer)))
    else:
        z_stouffer, p_stouffer = np.nan, np.nan
    if len(pm) > 0:
        stat_f = float(-2.0 * np.sum(np.log(np.clip(pm, 1e-300, 1.0))))
        p_fisher = float(stats.chi2.sf(stat_f, df=2 * len(pm)))
    else:
        p_fisher = np.nan
    return z_stouffer, p_stouffer, p_fisher


def delong_auc_ci(y_true: np.ndarray, y_score: np.ndarray, alpha: float = ALPHA) -> Tuple[float, float, float]:
    """Fast DeLong algorithm (Sun & Xu, 2014) for ROC AUC and asymptotic 95% CI."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    m, n = len(pos), len(neg)
    if m == 0 or n == 0:
        return np.nan, np.nan, np.nan

    # Structural components V10 and V01
    v10 = np.array([np.mean((p > neg) + 0.5 * (p == neg)) for p in pos])
    v01 = np.array([np.mean((pos > q) + 0.5 * (pos == q)) for q in neg])
    auc = float(np.mean(v10))
    s10 = float(np.var(v10, ddof=1)) if m > 1 else 0.0
    s01 = float(np.var(v01, ddof=1)) if n > 1 else 0.0
    var_auc = s10 / m + s01 / n
    se = math.sqrt(max(var_auc, 0.0))
    z = stats.norm.ppf(1.0 - alpha / 2.0)
    return auc, max(0.0, auc - z * se), min(1.0, auc + z * se)


def decision_curve_analysis(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray = np.linspace(0.05, 0.90, 18),
) -> pd.DataFrame:
    """Compute Net Benefit for model, treat-all, and treat-none strategies."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    n = len(y_true)
    prev = float(np.mean(y_true))
    rows = []
    for pt in thresholds:
        pred = (y_prob >= pt).astype(int)
        tp = float(np.sum((pred == 1) & (y_true == 1)))
        fp = float(np.sum((pred == 1) & (y_true == 0)))
        w = pt / (1.0 - pt)
        nb_model = (tp / n) - (fp / n) * w
        nb_all = prev - (1.0 - prev) * w
        rows.append({"threshold": float(pt), "nb_model": nb_model, "nb_treat_all": nb_all, "nb_treat_none": 0.0})
    return pd.DataFrame(rows)


def run_cv_benchmark(
    expr_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    cohort_name: str,
    group_col: str | None = None,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    """Run 5-fold StratifiedKFold (or donor GroupKFold) L2 logistic regression (C=1.0)."""
    avail = [g for g in FOUR_TARGETS if g in expr_df.index]
    if len(avail) < 2:
        return {}, np.array([]), np.array([])

    samples = [s for s in meta_df["sample_id"] if s in expr_df.columns]
    sub_meta = meta_df.set_index("sample_id").loc[samples].reset_index()
    X = expr_df.loc[avail, samples].T.to_numpy(dtype=float)
    y = sub_meta["status"].map({"OA": 1, "Control": 0, "Ctrl": 0, 1: 1, 0: 0}).to_numpy(dtype=int)

    if group_col and group_col in sub_meta.columns:
        splitter = GroupKFold(n_splits=5)
        splits = list(splitter.split(X, y, groups=sub_meta[group_col].to_numpy()))
        cv_type = "GroupKFold_donor"
    else:
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        splits = list(splitter.split(X, y))
        cv_type = "StratifiedKFold"

    oof_prob = np.zeros(len(y), dtype=float)
    for tr, va in splits:
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[tr])
        X_va = scaler.transform(X[va])
        clf = LogisticRegression(penalty="l2", C=1.0, random_state=SEED, max_iter=1000)
        clf.fit(X_tr, y[tr])
        oof_prob[va] = clf.predict_proba(X_va)[:, 1]

    auc, ci_lo, ci_hi = delong_auc_ci(y, oof_prob)
    brier = float(brier_score_loss(y, oof_prob))
    metrics = {
        "cohort": cohort_name,
        "cv_scheme": cv_type,
        "n_samples": int(len(y)),
        "n_oa": int(np.sum(y == 1)),
        "n_ctrl": int(np.sum(y == 0)),
        "n_targets": len(avail),
        "auc": auc,
        "auc_ci_lo": ci_lo,
        "auc_ci_hi": ci_hi,
        "brier": brier,
    }
    return metrics, y, oof_prob


def main() -> None:
    parser = argparse.ArgumentParser(description="3-tissue KOA bulk meta-analysis and 4-target CV benchmark.")
    parser.add_argument("--data-dir", type=Path, default=Path("./data"), help="Root data directory.")
    parser.add_argument("--out-dir", type=Path, default=Path("./results/02_bulk_meta_cv"), help="Output directory.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    bulk_dir = args.data_dir / "bulk"
    primary_cohorts = ["GSE51588", "GSE114007", "GSE55235"]
    missing = [c for c in primary_cohorts if not (bulk_dir / c).exists()]
    if missing:
        print(f"[INFO] Missing bulk cohort directories under {bulk_dir}: {', '.join(missing)}")
        print("[INFO] Place expression.tsv (or counts.tsv for GSE114007) and metadata.tsv (sample_id, status[, donor_id]) in each.")
        return

    loaded_expr: Dict[str, pd.DataFrame] = {}
    loaded_meta: Dict[str, pd.DataFrame] = {}

    for c in ["GSE51588", "GSE114007", "GSE55235", "GSE75360", "GSE74144"]:
        cdir = bulk_dir / c
        if not cdir.exists():
            continue
        efile = cdir / ("counts.tsv" if c == "GSE114007" else "expression.tsv")
        mfile = cdir / "metadata.tsv"
        if not (efile.exists() and mfile.exists()):
            continue
        raw = pd.read_csv(efile, sep="\t")
        if "SYMBOL" in raw.columns:
            mat = collapse_probes_max_mean(raw, "SYMBOL")
        else:
            mat = raw.set_index(raw.columns[0])
        if c == "GSE114007":
            mat = log2_cpm_plus_1(mat)
        elif c == "GSE55235":
            mat = log2_clipped_plus_1(mat)
        loaded_expr[c] = mat
        loaded_meta[c] = pd.read_csv(mfile, sep="\t")

    # 1. Three-tissue meta-analysis across shared genes
    shared_genes = sorted(set.intersection(*(set(loaded_expr[c].index) for c in primary_cohorts)))
    print(f"[INFO] Shared genes across {primary_cohorts}: {len(shared_genes)}")

    meta_rows = []
    for g in shared_genes:
        gs, vs, ps, zs = [], [], [], []
        rec: Dict[str, float | str] = {"gene": g}
        for c in primary_cohorts:
            mdf = loaded_meta[c]
            oa_ids = [s for s in mdf.loc[mdf["status"].isin(["OA", 1]), "sample_id"] if s in loaded_expr[c].columns]
            ct_ids = [s for s in mdf.loc[mdf["status"].isin(["Control", "Ctrl", 0]), "sample_id"] if s in loaded_expr[c].columns]
            g_val, v_val, p_val, z_val = hedges_g_welch(
                loaded_expr[c].loc[g, oa_ids].to_numpy(dtype=float),
                loaded_expr[c].loc[g, ct_ids].to_numpy(dtype=float),
            )
            rec[f"{c}_g"], rec[f"{c}_p"] = g_val, p_val
            gs.append(g_val); vs.append(v_val); ps.append(p_val); zs.append(z_val)

        dl = dersimonian_laird_meta(np.array(gs), np.array(vs))
        z_st, p_st, p_fi = stouffer_fisher_combined(np.array(zs), np.array(ps))
        rec.update(dl)
        rec["stouffer_Z"], rec["stouffer_p"], rec["fisher_p"] = z_st, p_st, p_fi
        meta_rows.append(rec)

    meta_df = pd.DataFrame(meta_rows)
    meta_df["fdr_dl"] = bh_fdr(meta_df["p_dl"].to_numpy())
    meta_df["concordant_3of3"] = (
        (np.sign(meta_df["GSE51588_g"]) == np.sign(meta_df["GSE114007_g"]))
        & (np.sign(meta_df["GSE114007_g"]) == np.sign(meta_df["GSE55235_g"]))
    )
    meta_df.to_csv(args.out_dir / "table_s4_bulk_meta_analysis.tsv", sep="\t", index=False)

    # 2. Donor-averaged sensitivity analysis for GSE51588 paired MT/LT regions
    if "donor_id" in loaded_meta["GSE51588"].columns:
        m51 = loaded_meta["GSE51588"]
        e51 = loaded_expr["GSE51588"]
        donor_cols = {}
        donor_status = {}
        for donor, grp in m51.groupby("donor_id"):
            s_ids = [s for s in grp["sample_id"] if s in e51.columns]
            if s_ids:
                donor_cols[donor] = e51[s_ids].mean(axis=1)
                donor_status[donor] = grp["status"].iloc[0]
        e51_d = pd.DataFrame(donor_cols)
        oa_d = [d for d, st in donor_status.items() if st in ("OA", 1)]
        ct_d = [d for d, st in donor_status.items() if st in ("Control", "Ctrl", 0)]
        sens_rows = []
        for g in shared_genes:
            gv, vv, pv, _ = hedges_g_welch(e51_d.loc[g, oa_d].to_numpy(float), e51_d.loc[g, ct_d].to_numpy(float))
            sens_rows.append({"gene": g, "g_donor_avg": gv, "var_g": vv, "p_donor_avg": pv})
        sdf = pd.DataFrame(sens_rows)
        sdf["fdr_donor_avg"] = bh_fdr(sdf["p_donor_avg"].to_numpy())
        sdf.to_csv(args.out_dir / "table_s4_gse51588_donor_averaged_sensitivity.tsv", sep="\t", index=False)

    # 3. Four-target L2 logistic regression CV benchmark
    cv_rows = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for c in loaded_expr:
        gcol = "donor_id" if (c == "GSE51588" and "donor_id" in loaded_meta[c].columns) else None
        metrics, y_true, y_prob = run_cv_benchmark(loaded_expr[c], loaded_meta[c], c, group_col=gcol)
        if not metrics:
            continue
        cv_rows.append(metrics)
        # Calibration curve
        prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=5, strategy="quantile")
        axes[0].plot(prob_pred, prob_true, marker="o", label=f"{c} (Brier={metrics['brier']:.2f})")
        # DCA
        dca = decision_curve_analysis(y_true, y_prob)
        dca.to_csv(args.out_dir / f"dca_{c}.tsv", sep="\t", index=False)
        axes[1].plot(dca["threshold"], dca["nb_model"], label=f"{c} (AUC={metrics['auc']:.2f})")

    if cv_rows:
        pd.DataFrame(cv_rows).to_csv(args.out_dir / "table_s5_four_target_cv_benchmark.tsv", sep="\t", index=False)
        axes[0].plot([0, 1], [0, 1], "k--", linewidth=1)
        axes[0].set_title("Calibration Curves (4-Target L2-LogReg)")
        axes[0].set_xlabel("Mean Predicted Probability")
        axes[0].set_ylabel("Observed Fraction OA")
        axes[0].legend(fontsize=8)
        axes[1].axhline(0, color="gray", linestyle=":", linewidth=1)
        axes[1].set_title("Decision Curve Analysis")
        axes[1].set_xlabel("Threshold Probability")
        axes[1].set_ylabel("Net Benefit")
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(args.out_dir / "fig_s2_calibration_and_dca.png", dpi=300)
    plt.close(fig)

    print(f"[DONE] Script 02 outputs written to {args.out_dir}")


if __name__ == "__main__":
    main()
