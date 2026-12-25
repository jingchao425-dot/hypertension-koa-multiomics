#!/usr/bin/env python3
"""
01_mr_coloc_phewas_ld.py
========================
Manuscript mapping: Methods 2.2 / Results 3.1; Tables S1-S3, S2B; Fig 1, Fig S1.

Implements:
1. Univariable IVW (random-effects / fixed-effects) and Weighted Median MR
   (UKB SBP 245 SNPs / DBP 206 SNPs, GIANT GCST006900 BMI 715 SNPs -> FinnGen R11 KOA,
   1 Mb physical clumping, P < 5e-8, European-ancestry GRCh37/hg19).
2. BMI-adjusted multivariable MR (MVMR; target ~88 SNPs SBP+BMI, ~80 SNPs DBP+BMI).
3. Drug-target cis-MR across 12 antihypertensive loci (prioritizing 8 genetic loci:
   ACE, SLC12A2, EDNRA, AVPR1A, EDNRB, NR3C2, CACNB2, AGTR1; +/-100 kb window,
   25 kb physical clumping, strict P < 1e-4 / relaxed P < 5e-3), including F-statistic,
   analytical Wald power at OR=0.50, 80% minimum detectable effect (MDE), Cochran's Q,
   I^2, and MR-Egger intercept.
4. Wakefield approximate Bayes factor colocalization (coloc.abf; p1=1e-4, p2=1e-4,
   p12=1e-5; W1=0.15^2, W2=0.20^2; reporting PP.H0-PP.H4 and PP.H4_cond).
5. Cross-cohort replication meta-analysis (FinnGen R11 + GO v1/v2) and FinnGen R11
   safety PheWAS (gout, osteoporosis, hypokalemia).
6. Ensembl REST API 1000 Genomes Phase 3 EUR LD-proxy audit (+/-100 kb) and
   analytical correlated-IVW variance-inflation bounds (rho_bar = 0.2, 0.4).

Conventions:
- Global random seed: 42
- Two-sided alpha: 0.05
- Confirmatory threshold: BH-FDR < 0.05; Exploratory: nominal P < 0.05
- Genome build: GRCh37/hg19
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from scipy import stats
from statsmodels.stats.multitest import multipletests

SEED = 42
ALPHA = 0.05
RNG = np.random.default_rng(SEED)

# GRCh37/hg19 gene coordinates for the 12 antihypertensive drug-target loci
# (first 8 are the prioritized genetic loci)
DRUG_TARGET_LOCI: Dict[str, Tuple[str, int, int, bool]] = {
    "ACE":     ("17", 61554422, 61599205, True),
    "SLC12A2": ("5",  127419483, 127525368, True),
    "EDNRA":   ("4",  148402069, 148466097, True),
    "AVPR1A":  ("12", 63538641, 63546590, True),
    "EDNRB":   ("13", 78469616, 78493903, True),
    "NR3C2":   ("4",  149000501, 149365850, True),
    "CACNB2":  ("10", 18429606, 18830798, True),
    "AGTR1":   ("3",  148415571, 148460700, True),
    "CACNA1C": ("12", 2162416,  2807115,  False),
    "ADRB1":   ("10", 115803806, 115806667, False),
    "SCNN1A":  ("12", 6456009,  6484908,  False),
    "SLC12A3": ("16", 56899119, 56949762, False),
}

PRIOR_P1 = 1e-4
PRIOR_P2 = 1e-4
PRIOR_P12 = 1e-5
COLOC_W1 = 0.15 ** 2
COLOC_W2 = 0.20 ** 2
ENSEMBL_GRCH37_REST = "https://grch37.rest.ensembl.org"
USER_AGENT = "hypertension-koa-multiomics/1.0 (https://github.com/zenodo-archive)"


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR-adjusted p-values, preserving NaNs."""
    p = np.asarray(pvals, dtype=float)
    q = np.full_like(p, np.nan)
    mask = np.isfinite(p)
    if mask.any():
        _, q[mask], _, _ = multipletests(p[mask], alpha=ALPHA, method="fdr_bh")
    return q


def logsumexp(arr: np.ndarray) -> float:
    """Numerically stable log-sum-exp."""
    a = np.asarray(arr, dtype=float)
    m = np.max(a)
    if not np.isfinite(m):
        return -np.inf
    return float(m + np.log(np.sum(np.exp(a - m))))


def physical_clump(
    df: pd.DataFrame,
    window_bp: int = 1_000_000,
    p_thresh: float = 5e-8,
    chr_col: str = "CHR",
    pos_col: str = "BP",
    p_col: str = "P",
) -> pd.DataFrame:
    """Greedy physical distance clumping by lead p-value (GRCh37/hg19)."""
    sub = df.loc[df[p_col] < p_thresh].copy()
    if sub.empty:
        return sub
    sub = sub.sort_values(p_col, ascending=True).reset_index(drop=True)
    kept_idx: List[int] = []
    kept_pos: Dict[str, List[int]] = {}
    for idx, row in sub.iterrows():
        chrom = str(row[chr_col])
        pos = int(row[pos_col])
        prev = kept_pos.get(chrom, [])
        if all(abs(pos - p0) > window_bp for p0 in prev):
            kept_idx.append(idx)
            kept_pos.setdefault(chrom, []).append(pos)
    return sub.loc[kept_idx].reset_index(drop=True)


def harmonize_exposure_outcome(
    exp: pd.DataFrame,
    out: pd.DataFrame,
    snp_col: str = "SNP",
) -> pd.DataFrame:
    """Harmonize exposure and outcome effect alleles, dropping ambiguous palindromes."""
    merged = exp.merge(out, on=snp_col, suffixes=("_exp", "_out"))
    if merged.empty:
        return merged

    comp = {"A": "T", "T": "A", "C": "G", "G": "C"}
    keep = []
    beta_out_h = []

    for _, r in merged.iterrows():
        ea_e, oa_e = str(r["A1_exp"]).upper(), str(r["A2_exp"]).upper()
        ea_o, oa_o = str(r["A1_out"]).upper(), str(r["A2_out"]).upper()
        # Exclude strand-ambiguous A/T or C/G palindromes without EAF disambiguation
        if comp.get(ea_e) == oa_e:
            eaf_e = r.get("EAF_exp", np.nan)
            eaf_o = r.get("EAF_out", np.nan)
            if not (np.isfinite(eaf_e) and np.isfinite(eaf_o) and abs(eaf_e - 0.5) > 0.08):
                keep.append(False)
                beta_out_h.append(np.nan)
                continue

        if ea_e == ea_o and oa_e == oa_o:
            keep.append(True)
            beta_out_h.append(float(r["BETA_out"]))
        elif ea_e == oa_o and oa_e == ea_o:
            keep.append(True)
            beta_out_h.append(-float(r["BETA_out"]))
        elif comp.get(ea_e) == ea_o and comp.get(oa_e) == oa_o:
            keep.append(True)
            beta_out_h.append(float(r["BETA_out"]))
        elif comp.get(ea_e) == oa_o and comp.get(oa_e) == ea_o:
            keep.append(True)
            beta_out_h.append(-float(r["BETA_out"]))
        else:
            keep.append(False)
            beta_out_h.append(np.nan)

    merged["BETA_out_harm"] = beta_out_h
    return merged.loc[keep].reset_index(drop=True)


def weighted_median_mr(
    b_exp: np.ndarray,
    b_out: np.ndarray,
    se_out: np.ndarray,
    n_boot: int = 2000,
    seed: int = SEED,
) -> Dict[str, float]:
    """Bowden et al. (2016) weighted median MR estimator with parametric bootstrap SE."""
    ratios = b_out / b_exp
    se_ratio = np.abs(se_out / b_exp)
    weights = 1.0 / (se_ratio ** 2)
    weights = weights / np.sum(weights)

    def _wmed(r: np.ndarray, w: np.ndarray) -> float:
        order = np.argsort(r)
        r_s, w_s = r[order], w[order]
        cw = np.cumsum(w_s) - 0.5 * w_s
        return float(np.interp(0.5, cw, r_s))

    est = _wmed(ratios, weights)
    rng = np.random.default_rng(seed)
    boot_ests = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        b_o_sim = rng.normal(b_out, se_out)
        r_sim = b_o_sim / b_exp
        boot_ests[i] = _wmed(r_sim, weights)
    se = float(np.std(boot_ests, ddof=1))
    z = est / se if se > 0 else np.nan
    pval = float(2.0 * stats.norm.sf(abs(z))) if np.isfinite(z) else np.nan
    return {"beta": est, "se": se, "z": z, "p": pval}


def mr_egger(b_exp: np.ndarray, b_out: np.ndarray, se_out: np.ndarray) -> Dict[str, float]:
    """MR-Egger regression oriented to positive exposure associations."""
    k = len(b_exp)
    if k < 3:
        return {"slope": np.nan, "slope_se": np.nan, "slope_p": np.nan,
                "intercept": np.nan, "intercept_se": np.nan, "intercept_p": np.nan}
    sign = np.where(b_exp < 0, -1.0, 1.0)
    x = b_exp * sign
    y = b_out * sign
    w = 1.0 / (se_out ** 2)
    X = np.column_stack([np.ones(k), x])
    XtW = X.T * w
    cov = np.linalg.pinv(XtW @ X)
    coef = cov @ (XtW @ y)
    resid = y - X @ coef
    sigma2 = float(np.sum(w * resid ** 2) / (k - 2))
    # Multiplicative random-effects scaling (lower-bounded at 1.0)
    scale = max(1.0, sigma2)
    se = np.sqrt(np.diag(cov) * scale)
    t_int = coef[0] / se[0] if se[0] > 0 else np.nan
    t_slp = coef[1] / se[1] if se[1] > 0 else np.nan
    p_int = float(2.0 * stats.t.sf(abs(t_int), df=k - 2)) if np.isfinite(t_int) else np.nan
    p_slp = float(2.0 * stats.t.sf(abs(t_slp), df=k - 2)) if np.isfinite(t_slp) else np.nan
    return {
        "slope": float(coef[1]), "slope_se": float(se[1]), "slope_p": p_slp,
        "intercept": float(coef[0]), "intercept_se": float(se[0]), "intercept_p": p_int,
    }


def ivw_mr(b_exp: np.ndarray, b_out: np.ndarray, se_out: np.ndarray, se_exp: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Wald ratio (k=1) or IVW MR (k>=2) with Cochran's Q, I^2, F-stat, and power."""
    b_exp = np.asarray(b_exp, dtype=float)
    b_out = np.asarray(b_out, dtype=float)
    se_out = np.asarray(se_out, dtype=float)
    k = len(b_exp)
    if k == 0:
        return {}

    f_stat = float(np.mean((b_exp / se_exp) ** 2)) if se_exp is not None else np.nan
    w = (b_exp ** 2) / (se_out ** 2)
    beta_fe = float(np.sum(w * (b_out / b_exp)) / np.sum(w))
    se_fe = float(math.sqrt(1.0 / np.sum(w)))

    if k == 1:
        beta, se, Q, Q_p, I2 = beta_fe, se_fe, np.nan, np.nan, np.nan
    else:
        Q = float(np.sum(w * ((b_out / b_exp) - beta_fe) ** 2))
        Q_p = float(stats.chi2.sf(Q, df=k - 1))
        I2 = max(0.0, (Q - (k - 1)) / Q) * 100.0 if Q > 0 else 0.0
        phi = max(1.0, Q / (k - 1))
        beta = beta_fe
        se = se_fe * math.sqrt(phi)

    z = beta / se if se > 0 else np.nan
    pval = float(2.0 * stats.norm.sf(abs(z))) if np.isfinite(z) else np.nan

    # Analytical Wald power at OR = 0.50 (beta_true = log(0.50)) and 80% MDE
    z_alpha = stats.norm.ppf(1.0 - ALPHA / 2.0)
    z_beta = stats.norm.ppf(0.80)
    beta_alt = math.log(0.50)
    power_or050 = float(stats.norm.sf(z_alpha - abs(beta_alt) / se) + stats.norm.cdf(-z_alpha - abs(beta_alt) / se))
    mde_log_or = float((z_alpha + z_beta) * se)

    return {
        "n_snps": k,
        "beta": beta,
        "se": se,
        "or": math.exp(beta),
        "ci_lo": math.exp(beta - 1.96 * se),
        "ci_hi": math.exp(beta + 1.96 * se),
        "p": pval,
        "Q": Q,
        "Q_p": Q_p,
        "I2_pct": I2,
        "mean_F": f_stat,
        "power_OR_0.50": power_or050,
        "MDE_80_logOR": mde_log_or,
        "MDE_80_OR_protective": math.exp(-mde_log_or),
    }


def mvmr_ivw(B_exp: np.ndarray, b_out: np.ndarray, se_out: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """No-intercept weighted least squares multivariable MR (IVW-MVMR)."""
    w = 1.0 / (se_out ** 2)
    XtW = B_exp.T * w
    cov = np.linalg.pinv(XtW @ B_exp)
    beta = cov @ (XtW @ b_out)
    resid = b_out - B_exp @ beta
    df = max(1, len(b_out) - B_exp.shape[1])
    phi = max(1.0, float(np.sum(w * resid ** 2) / df))
    se = np.sqrt(np.diag(cov) * phi)
    z = np.divide(beta, se, out=np.full_like(beta, np.nan), where=se > 0)
    pvals = 2.0 * stats.norm.sf(np.abs(z))
    return beta, se, pvals


def wakefield_coloc_abf(
    beta1: np.ndarray,
    var1: np.ndarray,
    beta2: np.ndarray,
    var2: np.ndarray,
    p1: float = PRIOR_P1,
    p2: float = PRIOR_P2,
    p12: float = PRIOR_P12,
    W1: float = COLOC_W1,
    W2: float = COLOC_W2,
) -> Dict[str, float]:
    """Wakefield (2009) / Giambartolomei et al. (2014) coloc.abf implementation."""
    b1, v1 = np.asarray(beta1, dtype=float), np.asarray(var1, dtype=float)
    b2, v2 = np.asarray(beta2, dtype=float), np.asarray(var2, dtype=float)
    mask = np.isfinite(b1) & np.isfinite(v1) & np.isfinite(b2) & np.isfinite(v2) & (v1 > 0) & (v2 > 0)
    b1, v1, b2, v2 = b1[mask], v1[mask], b2[mask], v2[mask]
    if len(b1) == 0:
        return {"n_snps": 0, "PP.H0": np.nan, "PP.H1": np.nan, "PP.H2": np.nan,
                "PP.H3": np.nan, "PP.H4": np.nan, "PP.H4_cond": np.nan}

    r1 = W1 / (W1 + v1)
    r2 = W2 / (W2 + v2)
    z1 = b1 / np.sqrt(v1)
    z2 = b2 / np.sqrt(v2)
    lbf1 = 0.5 * (np.log(1.0 - r1) + r1 * (z1 ** 2))
    lbf2 = 0.5 * (np.log(1.0 - r2) + r2 * (z2 ** 2))

    lsum1 = logsumexp(lbf1)
    lsum2 = logsumexp(lbf2)
    lsum12 = logsumexp(lbf1 + lbf2)

    lH0 = 0.0
    lH1 = math.log(p1) + lsum1
    lH2 = math.log(p2) + lsum2
    lH3 = math.log(p1) + math.log(p2) + (lsum1 + lsum2 - logsumexp(lbf1 + lbf2) + math.log(1.0))
    # Exact exclusion of shared-SNP terms in H3: log(sum_i ABF1_i * sum_j ABF2_j - sum_i ABF1_i*ABF2_i)
    log_cross = lsum1 + lsum2
    diff_exp = max(1e-300, 1.0 - math.exp(min(0.0, lsum12 - log_cross)))
    lH3 = math.log(p1) + math.log(p2) + log_cross + math.log(diff_exp)
    lH4 = math.log(p12) + lsum12

    all_l = np.array([lH0, lH1, lH2, lH3, lH4], dtype=float)
    denom = logsumexp(all_l)
    pp = np.exp(all_l - denom)
    pp_h4_cond = float(pp[4] / (pp[3] + pp[4])) if (pp[3] + pp[4]) > 0 else np.nan
    return {
        "n_snps": int(len(b1)),
        "PP.H0": float(pp[0]),
        "PP.H1": float(pp[1]),
        "PP.H2": float(pp[2]),
        "PP.H3": float(pp[3]),
        "PP.H4": float(pp[4]),
        "PP.H4_cond": pp_h4_cond,
    }


def inverse_variance_meta(betas: np.ndarray, ses: np.ndarray) -> Dict[str, float]:
    """Fixed-effect inverse-variance weighted meta-analysis across cohorts."""
    b = np.asarray(betas, dtype=float)
    s = np.asarray(ses, dtype=float)
    mask = np.isfinite(b) & np.isfinite(s) & (s > 0)
    b, s = b[mask], s[mask]
    if len(b) == 0:
        return {}
    w = 1.0 / (s ** 2)
    beta_meta = float(np.sum(w * b) / np.sum(w))
    se_meta = float(math.sqrt(1.0 / np.sum(w)))
    z = beta_meta / se_meta
    p = float(2.0 * stats.norm.sf(abs(z)))
    Q = float(np.sum(w * (b - beta_meta) ** 2))
    Q_p = float(stats.chi2.sf(Q, df=len(b) - 1)) if len(b) > 1 else np.nan
    I2 = max(0.0, (Q - (len(b) - 1)) / Q) * 100.0 if (len(b) > 1 and Q > 0) else 0.0
    return {"beta": beta_meta, "se": se_meta, "or": math.exp(beta_meta), "p": p, "Q": Q, "Q_p": Q_p, "I2_pct": I2}


def correlated_ivw_vif_bounds(k_snps: int, rho_bars: Tuple[float, ...] = (0.2, 0.4)) -> pd.DataFrame:
    """Analytical correlated-IVW variance-inflation factor (VIF) under equicorrelation rho_bar."""
    rows = []
    for rho in rho_bars:
        vif = 1.0 + (max(1, k_snps) - 1) * rho
        rows.append({"k_snps": k_snps, "rho_bar": rho, "VIF": vif, "SE_inflation": math.sqrt(vif)})
    return pd.DataFrame(rows)


def query_ensembl_ld_proxies(rsid: str, window_kb: int = 100, r2_thresh: float = 0.8) -> List[Dict]:
    """Query Ensembl GRCh37 REST API for 1000 Genomes Phase 3 EUR LD proxies."""
    url = f"{ENSEMBL_GRCH37_REST}/ld/human/{rsid}/1000GENOMES:phase_3:EUR"
    params = {"r2": r2_thresh, "window_size": window_kb}
    headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
    try:
        resp = requests.get(url, params=params, headers=headers, timeout=20)
        if resp.status_code == 200:
            return resp.json()
        return []
    except requests.RequestException:
        return []


def plot_forest(df: pd.DataFrame, title: str, out_path: Path) -> None:
    """Generate publication-ready horizontal forest plot of OR (95% CI)."""
    if df.empty or "or" not in df.columns:
        return
    fig, ax = plt.subplots(figsize=(7.5, max(3.5, 0.45 * len(df) + 1.5)))
    y = np.arange(len(df))
    ax.errorbar(
        df["or"], y,
        xerr=[df["or"] - df["ci_lo"], df["ci_hi"] - df["or"]],
        fmt="o", color="#1f4e79", ecolor="#4a7fb5", elinewidth=1.6, capsize=3,
    )
    ax.axvline(1.0, color="#b22222", linestyle="--", linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(df["label"])
    ax.invert_yaxis()
    ax.set_xlabel("Odds Ratio (95% CI)")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="MR, coloc.abf, PheWAS, and Ensembl EUR LD audit.")
    parser.add_argument("--data-dir", type=Path, default=Path("./data"), help="Root directory with GWAS files.")
    parser.add_argument("--out-dir", type=Path, default=Path("./results/01_mr_coloc"), help="Output directory.")
    parser.add_argument("--skip-api", action="store_true", help="Skip live Ensembl REST API LD-proxy queries.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    gwas_dir = args.data_dir / "gwas"

    required_files = {
        "SBP": gwas_dir / "ukb_sbp_hg19.tsv.gz",
        "DBP": gwas_dir / "ukb_dbp_hg19.tsv.gz",
        "BMI": gwas_dir / "giant_gcst006900_bmi_hg19.tsv.gz",
        "KOA_FG": gwas_dir / "finngen_r11_koa_hg19.tsv.gz",
    }
    missing = [k for k, p in required_files.items() if not p.exists()]
    if missing:
        print(f"[INFO] Missing GWAS input files under {gwas_dir}: {', '.join(missing)}")
        print("[INFO] Expected columns: SNP, CHR, BP, A1, A2, BETA, SE, P (optional: EAF).")
        # Still write locus reference & correlated-IVW VIF lookup table
        vif_rows = []
        for gene, (chrom, start, end, prioritized) in DRUG_TARGET_LOCI.items():
            for k in (1, 3, 5, 10):
                tmp = correlated_ivw_vif_bounds(k)
                tmp.insert(0, "gene", gene)
                tmp.insert(1, "prioritized", prioritized)
                vif_rows.append(tmp)
        pd.concat(vif_rows, ignore_index=True).to_csv(args.out_dir / "correlated_ivw_vif_bounds.tsv", sep="\t", index=False)
        print(f"[DONE] Saved analytical correlated-IVW VIF reference table to {args.out_dir}/correlated_ivw_vif_bounds.tsv")
        return

    koa_fg = pd.read_csv(required_files["KOA_FG"], sep="\t")
    uv_results = []
    clumped_exposures: Dict[str, pd.DataFrame] = {}

    # 1. Univariable MR (1 Mb clumping, P < 5e-8)
    for trait in ("SBP", "DBP", "BMI"):
        exp_raw = pd.read_csv(required_files[trait], sep="\t")
        exp_cl = physical_clump(exp_raw, window_bp=1_000_000, p_thresh=5e-8)
        clumped_exposures[trait] = exp_cl
        harm = harmonize_exposure_outcome(exp_cl, koa_fg)
        if harm.empty:
            continue
        ivw = ivw_mr(harm["BETA_exp"], harm["BETA_out_harm"], harm["SE_out"], harm["SE_exp"])
        wmed = weighted_median_mr(harm["BETA_exp"].to_numpy(), harm["BETA_out_harm"].to_numpy(), harm["SE_out"].to_numpy())
        egger = mr_egger(harm["BETA_exp"].to_numpy(), harm["BETA_out_harm"].to_numpy(), harm["SE_out"].to_numpy())
        uv_results.append({
            "label": f"{trait} -> FinnGen R11 KOA",
            "exposure": trait,
            **ivw,
            "wmed_beta": wmed["beta"], "wmed_se": wmed["se"], "wmed_p": wmed["p"],
            "egger_intercept": egger["intercept"], "egger_intercept_p": egger["intercept_p"],
        })

    if uv_results:
        uv_df = pd.DataFrame(uv_results)
        uv_df["fdr"] = bh_fdr(uv_df["p"].to_numpy())
        uv_df.to_csv(args.out_dir / "table_s1_univariable_mr.tsv", sep="\t", index=False)
        plot_forest(uv_df, "Univariable IVW MR -> FinnGen R11 KOA", args.out_dir / "fig1_univariable_mr_forest.png")

    # 2. BMI-adjusted MVMR (SBP+BMI and DBP+BMI)
    bmi_raw = pd.read_csv(required_files["BMI"], sep="\t")
    mvmr_rows = []
    for bp_trait in ("SBP", "DBP"):
        bp_raw = pd.read_csv(required_files[bp_trait], sep="\t")
        snps_union = pd.concat([clumped_exposures[bp_trait]["SNP"], clumped_exposures["BMI"]["SNP"]]).unique()
        sub = (
            bp_raw[bp_raw["SNP"].isin(snps_union)][["SNP", "A1", "A2", "BETA", "SE"]]
            .merge(bmi_raw[bmi_raw["SNP"].isin(snps_union)][["SNP", "BETA", "SE"]], on="SNP", suffixes=("_bp", "_bmi"))
            .merge(koa_fg[koa_fg["SNP"].isin(snps_union)][["SNP", "A1", "A2", "BETA", "SE"]], on="SNP", suffixes=("", "_out"))
        )
        if sub.empty:
            continue
        harm_mv = harmonize_exposure_outcome(
            sub.rename(columns={"A1": "A1_exp", "A2": "A2_exp"}),
            sub.rename(columns={"A1_out": "A1", "A2_out": "A2", "BETA_out": "BETA", "SE_out": "SE"}),
        ) if "A1_out" in sub.columns else sub.rename(columns={"BETA_out": "BETA_out_harm"})
        if harm_mv.empty:
            continue
        B = harm_mv[["BETA_bp", "BETA_bmi"]].to_numpy(dtype=float)
        beta_mv, se_mv, p_mv = mvmr_ivw(B, harm_mv["BETA_out_harm"].to_numpy(dtype=float), harm_mv["SE_out"].to_numpy(dtype=float))
        for i, cov_name in enumerate([bp_trait, "BMI"]):
            mvmr_rows.append({
                "model": f"{bp_trait}+BMI",
                "exposure": cov_name,
                "n_snps": len(harm_mv),
                "beta": beta_mv[i],
                "se": se_mv[i],
                "or": math.exp(beta_mv[i]),
                "p": p_mv[i],
            })
    if mvmr_rows:
        pd.DataFrame(mvmr_rows).to_csv(args.out_dir / "table_s1_mvmr_bmi_adjusted.tsv", sep="\t", index=False)

    # 3. Drug-target cis-MR across 12 loci (+/-100 kb, 25 kb clumping, strict 1e-4 / relaxed 5e-3) + coloc.abf
    sbp_full = pd.read_csv(required_files["SBP"], sep="\t")
    cis_rows, coloc_rows, ld_rows = [], [], []
    for gene, (chrom, start, end, prioritized) in DRUG_TARGET_LOCI.items():
        win_start, win_end = max(0, start - 100_000), end + 100_000
        reg_exp = sbp_full[(sbp_full["CHR"].astype(str) == chrom) & (sbp_full["BP"] >= win_start) & (sbp_full["BP"] <= win_end)].copy()
        reg_out = koa_fg[(koa_fg["CHR"].astype(str) == chrom) & (koa_fg["BP"] >= win_start) & (koa_fg["BP"] <= win_end)].copy()
        harm_reg = harmonize_exposure_outcome(reg_exp, reg_out)
        if harm_reg.empty:
            continue

        # Wakefield coloc.abf
        col = wakefield_coloc_abf(
            harm_reg["BETA_exp"].to_numpy(), harm_reg["SE_exp"].to_numpy() ** 2,
            harm_reg["BETA_out_harm"].to_numpy(), harm_reg["SE_out"].to_numpy() ** 2,
        )
        coloc_rows.append({"gene": gene, "prioritized": prioritized, **col})

        for tier, p_cut in (("strict", 1e-4), ("relaxed", 5e-3)):
            cl = physical_clump(reg_exp, window_bp=25_000, p_thresh=p_cut)
            if cl.empty:
                continue
            h_cl = harmonize_exposure_outcome(cl, reg_out)
            if h_cl.empty:
                continue
            res = ivw_mr(h_cl["BETA_exp"], h_cl["BETA_out_harm"], h_cl["SE_out"], h_cl["SE_exp"])
            cis_rows.append({"gene": gene, "prioritized": prioritized, "tier": tier, "p_thresh": p_cut, **res})
            if not args.skip_api and prioritized and tier == "strict":
                for rsid in h_cl["SNP"].head(5):
                    proxies = query_ensembl_ld_proxies(str(rsid), window_kb=100, r2_thresh=0.8)
                    ld_rows.append({"gene": gene, "lead_snp": rsid, "n_proxies_r2_0.8": len(proxies)})
                    time.sleep(0.1)

    if cis_rows:
        cis_df = pd.DataFrame(cis_rows)
        cis_df["fdr"] = bh_fdr(cis_df["p"].to_numpy())
        cis_df.to_csv(args.out_dir / "table_s2_cis_mr.tsv", sep="\t", index=False)
    if coloc_rows:
        pd.DataFrame(coloc_rows).to_csv(args.out_dir / "table_s2b_coloc_abf.tsv", sep="\t", index=False)
    if ld_rows:
        pd.DataFrame(ld_rows).to_csv(args.out_dir / "ensembl_eur_ld_proxy_audit.tsv", sep="\t", index=False)

    # 4. Cross-cohort replication (GO v1/v2) and FinnGen R11 safety PheWAS
    go_path = gwas_dir / "go_v1_v2_koa_hg19.tsv.gz"
    if go_path.exists() and cis_rows:
        go_koa = pd.read_csv(go_path, sep="\t")
        rep_rows = []
        for gene, (chrom, start, end, prioritized) in DRUG_TARGET_LOCI.items():
            win_start, win_end = max(0, start - 100_000), end + 100_000
            reg_exp = sbp_full[(sbp_full["CHR"].astype(str) == chrom) & (sbp_full["BP"] >= win_start) & (sbp_full["BP"] <= win_end)]
            cl = physical_clump(reg_exp, window_bp=25_000, p_thresh=5e-3)
            h_fg = harmonize_exposure_outcome(cl, koa_fg)
            h_go = harmonize_exposure_outcome(cl, go_koa)
            if not h_fg.empty and not h_go.empty:
                r_fg = ivw_mr(h_fg["BETA_exp"], h_fg["BETA_out_harm"], h_fg["SE_out"])
                r_go = ivw_mr(h_go["BETA_exp"], h_go["BETA_out_harm"], h_go["SE_out"])
                meta = inverse_variance_meta(np.array([r_fg["beta"], r_go["beta"]]), np.array([r_fg["se"], r_go["se"]]))
                rep_rows.append({"gene": gene, "fg_beta": r_fg["beta"], "go_beta": r_go["beta"], **meta})
        if rep_rows:
            pd.DataFrame(rep_rows).to_csv(args.out_dir / "table_s3_replication_meta.tsv", sep="\t", index=False)

    safety_dir = gwas_dir / "finngen_r11_safety"
    if safety_dir.exists():
        phewas_rows = []
        for outcome_name in ("gout", "osteoporosis", "hypokalemia"):
            fpath = safety_dir / f"{outcome_name}.tsv.gz"
            if not fpath.exists():
                continue
            out_df = pd.read_csv(fpath, sep="\t")
            for gene, (chrom, start, end, prioritized) in DRUG_TARGET_LOCI.items():
                if not prioritized:
                    continue
                win_start, win_end = max(0, start - 100_000), end + 100_000
                reg_exp = sbp_full[(sbp_full["CHR"].astype(str) == chrom) & (sbp_full["BP"] >= win_start) & (sbp_full["BP"] <= win_end)]
                cl = physical_clump(reg_exp, window_bp=25_000, p_thresh=5e-3)
                h = harmonize_exposure_outcome(cl, out_df)
                if not h.empty:
                    r = ivw_mr(h["BETA_exp"], h["BETA_out_harm"], h["SE_out"])
                    phewas_rows.append({"gene": gene, "safety_outcome": outcome_name, **r})
        if phewas_rows:
            pf = pd.DataFrame(phewas_rows)
            pf["fdr"] = bh_fdr(pf["p"].to_numpy())
            pf.to_csv(args.out_dir / "table_s3_safety_phewas.tsv", sep="\t", index=False)

    print(f"[DONE] Script 01 outputs written to {args.out_dir}")


if __name__ == "__main__":
    main()
