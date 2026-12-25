#!/usr/bin/env python3
"""
04_endothelial_gsea_bridging.py
===============================
Manuscript mapping: Methods 2.5 / Results 3.4; Table S7; Fig 4.

Implements:
1. In vitro endothelial perturbation bridging across:
   - GSE160611 (HAEC oscillatory shear [OS] vs pulsatile shear [PS], 4 h & 24 h, n=21)
   - GSE211978 (F/M HUVEC 1 uM Ang II 24 h vs vehicle, n=12)
2. limma-style empirical-Bayes moderated t-statistic ranking (Smyth 2004):
   - Prior df d0=4.0 for GSE160611
   - Prior df d0=3.0 for 2v2 GSE216651 (~16,365-gene pseudobulk)
3. Top 200 UP / Top 200 DOWN directional signature extraction with platform-calibrated cutoffs:
   - GSE211978: P < 0.05, |log2FC| > 0.25
   - GSE160611: P < 0.05, |log2FC| > 0.35
   - GSE216651: moderated P < 0.10, |log2FC| > 0.50
   - KOA Meta-DEG (from Script 02): 3/3 concordant, BH-FDR < 0.05
4. Bidirectional weighted preranked GSEA (weight exponent p=1, 2,000 gene-set
   permutations, seed=42) with joint BH-FDR across forward/reverse pairs.
5. Cross-cohort validation on GSE248454 Vessel ROIs (n=32, ~18,695 genes).

Conventions:
- Global random seed: 42
- Two-sided alpha: 0.05
- Confirmatory: BH-FDR < 0.05; Exploratory: nominal P < 0.05
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, List, Set, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

SEED = 42
ALPHA = 0.05


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    q = np.full_like(p, np.nan)
    mask = np.isfinite(p)
    if mask.any():
        _, q[mask], _, _ = multipletests(p[mask], alpha=ALPHA, method="fdr_bh")
    return q


def moderated_ttest_eb(
    expr_df: pd.DataFrame,
    group_treat: List[str],
    group_ctrl: List[str],
    d0: float = 4.0,
) -> pd.DataFrame:
    """
    limma-style empirical-Bayes moderated two-sample t-test (Smyth 2004).
    Shrinks gene-wise sample variances s_g^2 toward prior variance s0^2 with
    fixed prior degrees of freedom d0.
    """
    X1 = expr_df[group_treat].to_numpy(dtype=float)
    X0 = expr_df[group_ctrl].to_numpy(dtype=float)
    n1, n0 = X1.shape[1], X0.shape[1]
    df_g = n1 + n0 - 2
    if df_g <= 0:
        raise ValueError("Residual degrees of freedom must be positive.")

    m1 = np.nanmean(X1, axis=1)
    m0 = np.nanmean(X0, axis=1)
    log2fc = m1 - m0

    v1 = np.nanvar(X1, axis=1, ddof=1)
    v0 = np.nanvar(X0, axis=1, ddof=1)
    s2_g = ((n1 - 1) * v1 + (n0 - 1) * v0) / df_g

    # Prior variance s0^2 estimated as median of positive finite gene-wise variances
    valid_s2 = s2_g[np.isfinite(s2_g) & (s2_g > 0)]
    s0_2 = float(np.median(valid_s2)) if len(valid_s2) else 1.0

    # Posterior moderated variance
    df_total = df_g + d0
    s2_tilde = (d0 * s0_2 + df_g * s2_g) / df_total
    se_tilde = np.sqrt(np.maximum(s2_tilde, 1e-12) * (1.0 / n1 + 1.0 / n0))
    t_mod = np.divide(log2fc, se_tilde, out=np.zeros_like(log2fc), where=se_tilde > 0)
    p_mod = 2.0 * stats.t.sf(np.abs(t_mod), df=df_total)

    out = pd.DataFrame({
        "gene": expr_df.index,
        "log2FC": log2fc,
        "s2_raw": s2_g,
        "s2_mod": s2_tilde,
        "t_mod": t_mod,
        "p_mod": p_mod,
    })
    out["fdr_mod"] = bh_fdr(out["p_mod"].to_numpy())
    return out


def extract_directional_signatures(
    de_df: pd.DataFrame,
    p_col: str,
    p_cutoff: float,
    lfc_cutoff: float,
    top_n: int = 200,
) -> Tuple[List[str], List[str]]:
    """Extract Top N UP and Top N DOWN directional genes passing platform-calibrated cutoffs."""
    sig = de_df.loc[(de_df[p_col] < p_cutoff) & (de_df["log2FC"].abs() > lfc_cutoff)].copy()
    up = sig.loc[sig["log2FC"] > 0].sort_values("log2FC", ascending=False)["gene"].head(top_n).tolist()
    dn = sig.loc[sig["log2FC"] < 0].sort_values("log2FC", ascending=True)["gene"].head(top_n).tolist()
    return up, dn


def preranked_gsea_single(
    ranked_genes: np.ndarray,
    ranked_scores: np.ndarray,
    gene_set: Set[str],
    weight_p: float = 1.0,
    n_perm: int = 2000,
    seed: int = SEED,
) -> Dict[str, float]:
    """
    Subramanian et al. (2005) weighted preranked GSEA with gene-set permutation null.
    Default weight exponent p=1 and n_perm=2,000.
    """
    n_total = len(ranked_genes)
    hit_mask = np.isin(ranked_genes, list(gene_set))
    n_hit = int(hit_mask.sum())
    if n_hit == 0 or n_hit == n_total:
        return {"n_overlap": n_hit, "ES": np.nan, "NES": np.nan, "p_perm": np.nan}

    abs_w = np.abs(ranked_scores) ** weight_p

    def _compute_es(mask: np.ndarray) -> float:
        w_hit = abs_w * mask
        nr = w_hit.sum()
        if nr == 0:
            return 0.0
        p_hit = np.cumsum(w_hit) / nr
        p_miss = np.cumsum(~mask) / (n_total - mask.sum())
        diff = p_hit - p_miss
        return float(diff[np.argmax(np.abs(diff))])

    es_obs = _compute_es(hit_mask)
    rng = np.random.default_rng(seed)
    null_es = np.empty(n_perm, dtype=float)
    for i in range(n_perm):
        perm_idx = rng.choice(n_total, size=n_hit, replace=False)
        perm_mask = np.zeros(n_total, dtype=bool)
        perm_mask[perm_idx] = True
        null_es[i] = _compute_es(perm_mask)

    if es_obs >= 0:
        pos_null = null_es[null_es >= 0]
        nes = float(es_obs / np.mean(pos_null)) if len(pos_null) and np.mean(pos_null) > 0 else np.nan
        p_perm = float((np.sum(null_es >= es_obs) + 1.0) / (n_perm + 1.0))
    else:
        neg_null = null_es[null_es < 0]
        nes = float(es_obs / abs(np.mean(neg_null))) if len(neg_null) and np.mean(neg_null) != 0 else np.nan
        p_perm = float((np.sum(null_es <= es_obs) + 1.0) / (n_perm + 1.0))

    # Two-sided permutation p-value
    p_two = min(1.0, 2.0 * p_perm)
    return {"n_overlap": n_hit, "ES": es_obs, "NES": nes, "p_perm": p_two}


def plot_nes_heatmap(res_df: pd.DataFrame, out_path: Path) -> None:
    """Plot bidirectional GSEA NES summary heatmap."""
    if res_df.empty:
        return
    piv = res_df.pivot_table(index="direction_pair", columns="geneset", values="NES")
    if piv.empty:
        return
    fig, ax = plt.subplots(figsize=(max(5.5, 1.4 * piv.shape[1]), max(3.5, 0.7 * piv.shape[0] + 1.5)))
    im = ax.imshow(piv.to_numpy(dtype=float), cmap="RdBu_r", vmin=-2.5, vmax=2.5, aspect="auto")
    ax.set_xticks(range(piv.shape[1]))
    ax.set_xticklabels(piv.columns, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(piv.shape[0]))
    ax.set_yticklabels(piv.index, fontsize=8)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            val = piv.iloc[i, j]
            if np.isfinite(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8, color="black")
    fig.colorbar(im, ax=ax, label="Normalized Enrichment Score (NES)")
    ax.set_title("Bidirectional Endothelial Preranked GSEA", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Endothelial in vitro perturbation GSEA bridging.")
    parser.add_argument("--data-dir", type=Path, default=Path("./data"), help="Root data directory.")
    parser.add_argument("--out-dir", type=Path, default=Path("./results/04_gsea_bridging"), help="Output directory.")
    parser.add_argument("--n-perm", type=int, default=2000, help="Number of GSEA gene-set permutations.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    iv_dir = args.data_dir / "in_vitro"

    g160_e = iv_dir / "GSE160611" / "expression.tsv"
    g160_m = iv_dir / "GSE160611" / "metadata.tsv"
    g211_e = iv_dir / "GSE211978" / "expression.tsv"
    g211_m = iv_dir / "GSE211978" / "metadata.tsv"

    if not (g160_e.exists() and g160_m.exists() and g211_e.exists() and g211_m.exists()):
        print(f"[INFO] Missing in vitro datasets under {iv_dir} (GSE160611 and GSE211978).")
        print("[INFO] Expected expression.tsv (genes x samples) and metadata.tsv (sample_id, condition[, timepoint]).")
        return

    rankings: Dict[str, pd.DataFrame] = {}
    signatures: Dict[str, List[str]] = {}

    # 1. GSE160611 (HAEC OS vs PS, d0=4.0)
    e160 = pd.read_csv(g160_e, sep="\t", index_col=0)
    m160 = pd.read_csv(g160_m, sep="\t")
    os_ids = [s for s in m160.loc[m160["condition"].str.contains("OS", case=False, na=False), "sample_id"] if s in e160.columns]
    ps_ids = [s for s in m160.loc[m160["condition"].str.contains("PS", case=False, na=False), "sample_id"] if s in e160.columns]
    de160 = moderated_ttest_eb(e160, os_ids, ps_ids, d0=4.0)
    de160.to_csv(args.out_dir / "gse160611_moderated_de.tsv", sep="\t", index=False)
    rankings["GSE160611_OS_vs_PS"] = de160.sort_values("t_mod", ascending=False)
    up, dn = extract_directional_signatures(de160, "p_mod", p_cutoff=0.05, lfc_cutoff=0.35, top_n=200)
    signatures["GSE160611_UP"] = up
    signatures["GSE160611_DOWN"] = dn

    # 2. GSE211978 (HUVEC 1 uM Ang II vs Vehicle, d0=4.0)
    e211 = pd.read_csv(g211_e, sep="\t", index_col=0)
    m211 = pd.read_csv(g211_m, sep="\t")
    ang_ids = [s for s in m211.loc[m211["condition"].str.contains("Ang", case=False, na=False), "sample_id"] if s in e211.columns]
    veh_ids = [s for s in m211.loc[~m211["condition"].str.contains("Ang", case=False, na=False), "sample_id"] if s in e211.columns]
    de211 = moderated_ttest_eb(e211, ang_ids, veh_ids, d0=4.0)
    de211.to_csv(args.out_dir / "gse211978_moderated_de.tsv", sep="\t", index=False)
    rankings["GSE211978_AngII_vs_Veh"] = de211.sort_values("t_mod", ascending=False)
    up, dn = extract_directional_signatures(de211, "p_mod", p_cutoff=0.05, lfc_cutoff=0.25, top_n=200)
    signatures["GSE211978_UP"] = up
    signatures["GSE211978_DOWN"] = dn

    # 3. Optional GSE216651 2v2 pseudobulk (d0=3.0, P<0.10, |log2FC|>0.50)
    pb_path = args.out_dir.parent / "03_scrna_qc" / "gse216651_pseudobulk_log2cpm.tsv"
    if pb_path.exists():
        pb_df = pd.read_csv(pb_path, sep="\t", index_col=0).T  # genes x donors
        oa_d = [d for d in pb_df.columns if str(d).upper().startswith("OA")]
        h_d = [d for d in pb_df.columns if str(d).upper().startswith("H")]
        if len(oa_d) >= 2 and len(h_d) >= 2:
            de216 = moderated_ttest_eb(pb_df, oa_d, h_d, d0=3.0)
            de216.to_csv(args.out_dir / "gse216651_moderated_de_d0_3.tsv", sep="\t", index=False)
            rankings["GSE216651_OA_vs_H"] = de216.sort_values("t_mod", ascending=False)
            up, dn = extract_directional_signatures(de216, "p_mod", p_cutoff=0.10, lfc_cutoff=0.50, top_n=200)
            signatures["GSE216651_UP"] = up
            signatures["GSE216651_DOWN"] = dn

    # 4. Optional KOA Meta-DEG signature from Script 02 (3/3 concordant, FDR<0.05)
    meta_path = args.out_dir.parent / "02_bulk_meta_cv" / "table_s4_bulk_meta_analysis.tsv"
    if meta_path.exists():
        mdf = pd.read_csv(meta_path, sep="\t")
        conc = mdf.loc[(mdf["concordant_3of3"]) & (mdf["fdr_dl"] < 0.05)]
        signatures["KOA_Meta_UP"] = conc.loc[conc["g_dl"] > 0].sort_values("g_dl", ascending=False)["gene"].head(200).tolist()
        signatures["KOA_Meta_DOWN"] = conc.loc[conc["g_dl"] < 0].sort_values("g_dl", ascending=True)["gene"].head(200).tolist()

    # 5. Optional cross-cohort GSE248454 Vessel ROI ranking
    sp_e = args.data_dir / "spatial" / "GSE248454" / "geomx_q3.tsv"
    sp_m = args.data_dir / "spatial" / "GSE248454" / "metadata.tsv"
    if sp_e.exists() and sp_m.exists():
        s_mat = np.log2(pd.read_csv(sp_e, sep="\t", index_col=0).clip(lower=0.0) + 1.0)
        s_meta = pd.read_csv(sp_m, sep="\t")
        v_meta = s_meta.loc[s_meta["compartment"].str.contains("Vessel", case=False, na=False)]
        more_ids = [r for r in v_meta.loc[v_meta["pain_group"].str.contains("More", case=False, na=False), "roi_id"] if r in s_mat.columns]
        less_ids = [r for r in v_meta.loc[v_meta["pain_group"].str.contains("Less", case=False, na=False), "roi_id"] if r in s_mat.columns]
        if len(more_ids) >= 2 and len(less_ids) >= 2:
            de_v = moderated_ttest_eb(s_mat, more_ids, less_ids, d0=4.0)
            rankings["GSE248454_Vessel_Pain"] = de_v.sort_values("t_mod", ascending=False)

    # 6. Bidirectional weighted preranked GSEA (weight exponent p=1, 2,000 permutations)
    gsea_rows = []
    for r_name, r_df in rankings.items():
        genes = r_df["gene"].to_numpy()
        scores = r_df["t_mod"].to_numpy(dtype=float)
        for gs_name, gs_list in signatures.items():
            if not gs_list or r_name.split("_")[0] == gs_name.split("_")[0]:
                continue
            res = preranked_gsea_single(genes, scores, set(gs_list), weight_p=1.0, n_perm=args.n_perm, seed=SEED)
            gsea_rows.append({"ranking": r_name, "geneset": gs_name, "direction_pair": f"{r_name} <- {gs_name}", **res})

    if gsea_rows:
        gdf = pd.DataFrame(gsea_rows)
        gdf["joint_fdr"] = bh_fdr(gdf["p_perm"].to_numpy())
        gdf.to_csv(args.out_dir / "table_s7_bidirectional_gsea.tsv", sep="\t", index=False)
        plot_nes_heatmap(gdf, args.out_dir / "fig4_bidirectional_gsea_heatmap.png")

    print(f"[DONE] Script 04 outputs written to {args.out_dir}")


if __name__ == "__main__":
    main()
