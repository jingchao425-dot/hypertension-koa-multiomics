#!/usr/bin/env python3
"""
05_spatial_pain_ols_hpa.py
==========================
Manuscript mapping: Methods 2.6-2.7 / Results 3.5; Table S8; Fig 5.

Implements:
1. GSE248454 NanoString GeoMx WTA v3.0.0.182 Q3-normalized matrix analysis
   (log2(x + 1); 32 patients, 96 paired ROIs: Lining / Subintima / Vessel;
   16 More Pain vs 16 Less Pain).
2. Six pathway Z-scores across all 96 ROIs, paired two-sided Wilcoxon signed-rank
   tests (Vessel vs Lining; Vessel vs Subintima) with BH-FDR, and within-Vessel
   Spearman correlations.
3. Baseline balance checks (chi-squared for categorical sex/pain; Mann-Whitney U
   for age/BMI) and OLS pain regressions across 22 features (8 multi-omics tracked
   genes + 8 effectors + 6 pathways):
   - Unadjusted (df=30 for n=32 patients)
   - Ordinal covariates: Sex + Age(1-3) + BMI(0-2) (df=27)
   - Strict categorical dummy encoding (df=25)
   with within-compartment BH-FDR.
4. Human Protein Atlas (HPA) JSON API query for IHC/IF reliability tiers and
   subcellular/tissue localization.

Conventions:
- Global random seed: 42
- Two-sided alpha: 0.05
- Confirmatory: BH-FDR < 0.05; Exploratory: nominal P < 0.05
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests

SEED = 42
ALPHA = 0.05
USER_AGENT = "hypertension-koa-multiomics/1.0 (https://github.com/zenodo-archive)"

# 8 multi-omics tracked drug-target genes + 8 effectors = 16 genes (+ 6 pathways = 22 features)
TRACKED_GENES = ["ACE", "SLC12A2", "EDNRA", "AVPR1A", "EDNRB", "NR3C2", "CACNB2", "AGTR1"]
EFFECTOR_GENES = ["VWF", "PECAM1", "EDN1", "ANGPT2", "VEGFA", "HIF1A", "ACTA2", "COL1A1"]

PATHWAY_GENESETS: Dict[str, List[str]] = {
    "Vascular_Identity": ["PECAM1", "CDH5", "VWF", "CLDN5", "ERG", "KDR", "ENG", "TIE1", "TEK"],
    "Hypoxia":           ["HIF1A", "VEGFA", "LDHA", "PGK1", "ENO1", "SLC2A1", "BNIP3", "CA9", "PDK1"],
    "WPB_Release":       ["VWF", "SELP", "ANGPT2", "EDN1", "CCL2", "CXCL8", "CD63", "RAB27A"],
    "Angiogenesis":      ["KDR", "FLT1", "VEGFA", "ANGPT2", "DLL4", "NOTCH1", "ESM1", "APLNR", "EMCN"],
    "EndMT":             ["SNAI1", "SNAI2", "TWIST1", "ZEB1", "ACTA2", "TAGLN", "VIM", "CDH2", "FN1"],
    "Fibrosis":          ["COL1A1", "COL1A2", "COL3A1", "TGFB1", "CTGF", "FN1", "POSTN", "TIMP1", "ACTA2"],
}


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    q = np.full_like(p, np.nan)
    mask = np.isfinite(p)
    if mask.any():
        _, q[mask], _, _ = multipletests(p[mask], alpha=ALPHA, method="fdr_bh")
    return q


def compute_pathway_zscores(log_mat: pd.DataFrame, gene_sets: Dict[str, List[str]]) -> pd.DataFrame:
    """Compute per-ROI pathway Z-scores averaged over standardized member genes."""
    z_genes = log_mat.sub(log_mat.mean(axis=1), axis=0).div(log_mat.std(axis=1, ddof=1).replace(0, np.nan), axis=0)
    out = pd.DataFrame(index=log_mat.columns)
    for pw, genes in gene_sets.items():
        present = [g for g in genes if g in z_genes.index]
        out[pw] = z_genes.loc[present].mean(axis=0) if present else np.nan
    return out


def paired_wilcoxon_compartments(pw_df: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Paired two-sided Wilcoxon signed-rank tests: Vessel vs Lining and Vessel vs Subintima."""
    merged = pw_df.join(meta.set_index("roi_id")[["patient_id", "compartment"]])
    rows = []
    for pw in pw_df.columns:
        piv = merged.pivot_table(index="patient_id", columns="compartment", values=pw)
        for comp_ref in ("Lining", "Subintima"):
            if "Vessel" in piv.columns and comp_ref in piv.columns:
                pair = piv[["Vessel", comp_ref]].dropna()
                if len(pair) >= 5:
                    stat, pval = stats.wilcoxon(pair["Vessel"], pair[comp_ref], alternative="two-sided")
                    diff_med = float(np.median(pair["Vessel"] - pair[comp_ref]))
                    rows.append({
                        "pathway": pw,
                        "comparison": f"Vessel vs {comp_ref}",
                        "n_pairs": len(pair),
                        "median_diff": diff_med,
                        "wilcoxon_stat": float(stat),
                        "p": float(pval),
                    })
    res = pd.DataFrame(rows)
    if not res.empty:
        res["fdr"] = bh_fdr(res["p"].to_numpy())
    return res


def baseline_balance_checks(pat_meta: pd.DataFrame) -> pd.DataFrame:
    """Check baseline balance between More Pain and Less Pain cohorts."""
    rows = []
    y = pat_meta["pain_binary"]
    if "sex" in pat_meta.columns:
        ct = pd.crosstab(pat_meta["sex"], y)
        chi2, p, dof, _ = stats.chi2_contingency(ct)
        rows.append({"covariate": "sex", "test": "chi2_contingency", "stat": float(chi2), "df": dof, "p": float(p)})
    for col in ("age_ord", "bmi_ord"):
        if col in pat_meta.columns:
            g1 = pat_meta.loc[y == 1, col].dropna()
            g0 = pat_meta.loc[y == 0, col].dropna()
            if len(g1) >= 2 and len(g0) >= 2:
                u, p = stats.mannwhitneyu(g1, g0, alternative="two-sided")
                rows.append({"covariate": col, "test": "mannwhitneyu", "stat": float(u), "df": np.nan, "p": float(p)})
    return pd.DataFrame(rows)


def run_ols_pain_models(feat_df: pd.DataFrame, meta: pd.DataFrame, compartment: str) -> pd.DataFrame:
    """
    Fit three nested OLS models for pain_binary across all features within a compartment:
      1) unadjusted (df=30 for n=32)
      2) ordinal: Sex + Age(1-3) + BMI(0-2) (df=27)
      3) categorical dummy: C(Sex) + C(Age) + C(BMI) (df=25)
    """
    sub = meta.loc[meta["compartment"] == compartment].copy()
    sub = sub.set_index("roi_id").join(feat_df, how="inner").dropna(subset=["pain_binary"])
    if len(sub) < 10:
        return pd.DataFrame()

    rows = []
    for feat in feat_df.columns:
        y = sub["pain_binary"].astype(float)
        x_feat = pd.to_numeric(sub[feat], errors="coerce")
        valid = y.notna() & x_feat.notna()
        if valid.sum() < 10:
            continue

        # Model 1: Unadjusted
        X1 = sm.add_constant(x_feat[valid])
        m1 = sm.OLS(y[valid], X1).fit()
        rows.append({
            "compartment": compartment, "feature": feat, "model": "unadjusted",
            "n": int(m1.nobs), "df_resid": int(m1.df_resid),
            "beta": float(m1.params[feat]), "se": float(m1.bse[feat]), "p": float(m1.pvalues[feat]),
        })

        # Model 2: Ordinal Sex + Age(1-3) + BMI(0-2)
        ord_cols = [c for c in ("sex_num", "age_ord", "bmi_ord") if c in sub.columns]
        if len(ord_cols) == 3:
            df2 = pd.concat([x_feat, sub[ord_cols]], axis=1).dropna()
            m2 = sm.OLS(y.loc[df2.index], sm.add_constant(df2)).fit()
            rows.append({
                "compartment": compartment, "feature": feat, "model": "ordinal_cov",
                "n": int(m2.nobs), "df_resid": int(m2.df_resid),
                "beta": float(m2.params[feat]), "se": float(m2.bse[feat]), "p": float(m2.pvalues[feat]),
            })

            # Model 3: Strict categorical dummy encoding
            dummies = pd.get_dummies(sub.loc[df2.index, ord_cols].astype(str), drop_first=True, dtype=float)
            X3 = sm.add_constant(pd.concat([x_feat.loc[df2.index], dummies], axis=1))
            m3 = sm.OLS(y.loc[df2.index], X3).fit()
            rows.append({
                "compartment": compartment, "feature": feat, "model": "categorical_dummy",
                "n": int(m3.nobs), "df_resid": int(m3.df_resid),
                "beta": float(m3.params[feat]), "se": float(m3.bse[feat]), "p": float(m3.pvalues[feat]),
            })

    res = pd.DataFrame(rows)
    if not res.empty:
        # Within-compartment, within-model BH-FDR
        res["fdr"] = np.nan
        for mdl in res["model"].unique():
            mask = res["model"] == mdl
            res.loc[mask, "fdr"] = bh_fdr(res.loc[mask, "p"].to_numpy())
    return res


def query_hpa_api(gene_symbols: List[str]) -> pd.DataFrame:
    """Query Human Protein Atlas JSON API for IHC/IF reliability tiers and localization."""
    rows = []
    headers = {"User-Agent": USER_AGENT}
    for gene in gene_symbols:
        url = f"https://www.proteinatlas.org/api/search_download.php"
        params = {"search": gene, "format": "json", "columns": "g,eg,up,scl,rel,rnc", "compress": "no"}
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=15)
            if resp.status_code == 200 and resp.json():
                hit = next((item for item in resp.json() if item.get("Gene") == gene), resp.json()[0])
                rows.append({
                    "gene": gene,
                    "ensembl_id": hit.get("Ensembl"),
                    "uniprot": hit.get("Uniprot"),
                    "subcellular_location": hit.get("Subcellular location"),
                    "reliability_ihc": hit.get("Reliability (IHC)"),
                    "reliability_if": hit.get("Reliability (IF)"),
                })
            else:
                rows.append({"gene": gene, "status": f"HTTP_{resp.status_code}"})
        except requests.RequestException as exc:
            rows.append({"gene": gene, "status": f"error:{type(exc).__name__}"})
        time.sleep(0.15)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="GSE248454 GeoMx spatial pain OLS & HPA query.")
    parser.add_argument("--data-dir", type=Path, default=Path("./data"), help="Root data directory.")
    parser.add_argument("--out-dir", type=Path, default=Path("./results/05_spatial_hpa"), help="Output directory.")
    parser.add_argument("--skip-api", action="store_true", help="Skip live Human Protein Atlas JSON API queries.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sp_dir = args.data_dir / "spatial" / "GSE248454"

    # HPA API query can run independently of GSE248454 local files
    if not args.skip_api:
        hpa_df = query_hpa_api(TRACKED_GENES)
        hpa_df.to_csv(args.out_dir / "table_s8_hpa_protein_validation.tsv", sep="\t", index=False)

    q3_path = sp_dir / "geomx_q3.tsv"
    meta_path = sp_dir / "metadata.tsv"
    if not (q3_path.exists() and meta_path.exists()):
        print(f"[INFO] Missing GeoMx files under {sp_dir}: geomx_q3.tsv and metadata.tsv.")
        print("[INFO] Expected metadata columns: roi_id, patient_id, compartment (Lining/Subintima/Vessel), pain_group (More Pain/Less Pain), sex_num, age_ord, bmi_ord.")
        return

    raw = pd.read_csv(q3_path, sep="\t", index_col=0)
    log_mat = np.log2(raw.clip(lower=0.0) + 1.0)
    meta = pd.read_csv(meta_path, sep="\t")
    meta["pain_binary"] = meta["pain_group"].str.contains("More", case=False, na=False).astype(int)

    # 1. Pathway Z-scores across all 96 ROIs & paired Wilcoxon tests
    pw_df = compute_pathway_zscores(log_mat, PATHWAY_GENESETS)
    pw_df.to_csv(args.out_dir / "gse248454_pathway_zscores_96rois.tsv", sep="\t")
    wilcox_df = paired_wilcoxon_compartments(pw_df, meta)
    wilcox_df.to_csv(args.out_dir / "table_s8_paired_wilcoxon.tsv", sep="\t", index=False)

    # 2. Combined 22-feature matrix (8 tracked + 8 effectors + 6 pathways)
    target_genes = [g for g in TRACKED_GENES + EFFECTOR_GENES if g in log_mat.index]
    feat_df = pd.concat([log_mat.loc[target_genes].T, pw_df], axis=1)

    # 3. Within-Vessel Spearman correlation matrix
    v_rois = [r for r in meta.loc[meta["compartment"] == "Vessel", "roi_id"] if r in feat_df.index]
    if len(v_rois) >= 5:
        spearman_mat = feat_df.loc[v_rois].corr(method="spearman")
        spearman_mat.to_csv(args.out_dir / "gse248454_vessel_spearman_corr.tsv", sep="\t")

    # 4. Baseline balance checks (unique patients)
    pat_meta = meta.drop_duplicates("patient_id")
    bal_df = baseline_balance_checks(pat_meta)
    if not bal_df.empty:
        bal_df.to_csv(args.out_dir / "gse248454_baseline_balance.tsv", sep="\t", index=False)

    # 5. OLS pain regressions across compartments
    all_ols = []
    for comp in ("Vessel", "Lining", "Subintima"):
        ols_c = run_ols_pain_models(feat_df, meta, comp)
        if not ols_c.empty:
            all_ols.append(ols_c)
    if all_ols:
        ols_df = pd.concat(all_ols, ignore_index=True)
        ols_df.to_csv(args.out_dir / "table_s8_spatial_pain_ols.tsv", sep="\t", index=False)

        # Summary figure: Vessel OLS beta values
        v_ord = ols_df.loc[(ols_df["compartment"] == "Vessel") & (ols_df["model"] == "ordinal_cov")].sort_values("beta")
        if not v_ord.empty:
            fig, ax = plt.subplots(figsize=(7.2, max(4.0, 0.28 * len(v_ord) + 1.2)))
            colors = ["#b22222" if f < 0.05 else "#4a7fb5" for f in v_ord["fdr"].fillna(1.0)]
            ax.barh(v_ord["feature"], v_ord["beta"], xerr=1.96 * v_ord["se"], color=colors, capsize=2)
            ax.axvline(0.0, color="black", linestyle="--", linewidth=0.9)
            ax.set_xlabel("OLS Pain Association Beta (95% CI; Ordinal-Adjusted)")
            ax.set_title("GSE248454 Vessel Compartment Pain Associations", fontweight="bold")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            fig.tight_layout()
            fig.savefig(args.out_dir / "fig5_vessel_pain_ols.png", dpi=300)
            plt.close(fig)

    print(f"[DONE] Script 05 outputs written to {args.out_dir}")


if __name__ == "__main__":
    main()
