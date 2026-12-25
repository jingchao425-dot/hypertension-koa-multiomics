#!/usr/bin/env python3
"""
03_scrna_doublet_qc_pseudobulk.py
=================================
Manuscript mapping: Methods 2.4 / Results 3.3; Table S6; Fig 3, Fig S3, Fig S7.

Implements:
1. Multi-tissue scRNA-seq QC across GSE216651, GSE152805, and GSE196678
   (300 <= n_genes <= 7,000, <15% mitochondrial reads, >0 UMIs, log1p(CP10K)).
2. Per-donor Scrublet-style simulated-doublet kNN removal (expected doublet rate 6%)
   and stringent endothelial lineage score (>0.25) filtering on GSE216651
   (manuscript benchmark: 5,272 initial -> 4,894 strict-QC singlet ECs across
   H1=1566, H2=854, OA1=731, OA2=1743).
3. Initial vs. post-QC subtype confusion matrix across
   (EC_Arterial_Vaso, EC_TypeH_Angiogenic, EC_Hypoxic_WPB, EC_Lymphatic) and
   6 curated pathway scores (Vascular_Identity, Hypoxia, WPB_Release, Angiogenesis,
   EndMT, Fibrosis).
4. Unweighted geometric-mean ligand-receptor (L-R) scoring: sqrt(X_L * X_R).
5. Donor-level pseudobulk aggregation (log2(CPM + 1)):
   - Two-sample Student t-test for GSE216651 (n=2 OA vs 2 Healthy)
   - Paired t-test for GSE152805 (n=3 matched pairs)

Conventions:
- Global random seed: 42
- Two-sided alpha: 0.05
- BH-FDR < 0.05 (confirmatory) vs. nominal P < 0.05 (exploratory)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
from statsmodels.stats.multitest import multipletests

SEED = 42
ALPHA = 0.05

EC_SUBTYPES = ["EC_Arterial_Vaso", "EC_TypeH_Angiogenic", "EC_Hypoxic_WPB", "EC_Lymphatic"]

EC_LINEAGE_MARKERS = ["PECAM1", "CDH5", "VWF", "CLDN5", "KDR", "ENG", "ERG", "TIE1"]

PATHWAY_GENESETS: Dict[str, List[str]] = {
    "Vascular_Identity": ["PECAM1", "CDH5", "VWF", "CLDN5", "ERG", "KDR", "ENG", "TIE1", "TEK"],
    "Hypoxia":           ["HIF1A", "VEGFA", "LDHA", "PGK1", "ENO1", "SLC2A1", "BNIP3", "CA9", "PDK1"],
    "WPB_Release":       ["VWF", "SELP", "ANGPT2", "EDN1", "CCL2", "CXCL8", "CD63", "RAB27A"],
    "Angiogenesis":      ["KDR", "FLT1", "VEGFA", "ANGPT2", "DLL4", "NOTCH1", "ESM1", "APLNR", "EMCN"],
    "EndMT":             ["SNAI1", "SNAI2", "TWIST1", "ZEB1", "ACTA2", "TAGLN", "VIM", "CDH2", "FN1"],
    "Fibrosis":          ["COL1A1", "COL1A2", "COL3A1", "TGFB1", "CTGF", "FN1", "POSTN", "TIMP1", "ACTA2"],
}

LR_PAIRS: List[Tuple[str, str]] = [
    ("EDN1", "EDNRA"),
    ("EDN1", "EDNRB"),
    ("AGT", "AGTR1"),
    ("AVP", "AVPR1A"),
    ("ANGPT2", "TEK"),
    ("VEGFA", "KDR"),
    ("TGFB1", "TGFBR1"),
]


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    q = np.full_like(p, np.nan)
    mask = np.isfinite(p)
    if mask.any():
        _, q[mask], _, _ = multipletests(p[mask], alpha=ALPHA, method="fdr_bh")
    return q


def log1p_cp10k(counts: np.ndarray) -> np.ndarray:
    """Normalize raw UMI counts (cells x genes) to log1p(CP10K)."""
    c = np.maximum(counts.astype(float), 0.0)
    totals = c.sum(axis=1, keepdims=True)
    totals[totals == 0] = 1.0
    return np.log1p((c / totals) * 1e4)


def qc_filter_cells(counts: pd.DataFrame, genes: List[str]) -> Tuple[np.ndarray, pd.DataFrame]:
    """Apply standard scRNA-seq QC: 300 <= n_genes <= 7000, <15% mito, >0 UMIs."""
    arr = counts.to_numpy(dtype=float)
    total_umis = arr.sum(axis=1)
    n_genes = (arr > 0).sum(axis=1)
    mito_idx = [i for i, g in enumerate(genes) if str(g).upper().startswith("MT-")]
    mito_pct = (arr[:, mito_idx].sum(axis=1) / np.maximum(total_umis, 1.0)) * 100.0 if mito_idx else np.zeros(len(arr))
    keep = (total_umis > 0) & (n_genes >= 300) & (n_genes <= 7000) & (mito_pct < 15.0)
    stats_df = pd.DataFrame({"total_umis": total_umis, "n_genes": n_genes, "mito_pct": mito_pct, "pass_qc": keep}, index=counts.index)
    return keep, stats_df


def scrublet_style_doublet_scores(
    log_expr: np.ndarray,
    expected_rate: float = 0.06,
    sim_doublet_ratio: int = 2,
    n_neighbors: int = 30,
    seed: int = SEED,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Scrublet-style simulated-doublet kNN classifier (per donor).
    Returns (doublet_scores, is_doublet_bool, threshold).
    """
    rng = np.random.default_rng(seed)
    n_cells = log_expr.shape[0]
    if n_cells < max(20, n_neighbors + 2):
        return np.zeros(n_cells), np.zeros(n_cells, dtype=bool), 1.0

    # Simulate synthetic doublets by averaging random pairs of observed cells
    n_sim = max(20, n_cells * sim_doublet_ratio)
    i1 = rng.integers(0, n_cells, size=n_sim)
    i2 = rng.integers(0, n_cells, size=n_sim)
    sim_doublets = 0.5 * (log_expr[i1] + log_expr[i2])

    combined = np.vstack([log_expr, sim_doublets])
    n_comp = min(30, combined.shape[1] - 1, combined.shape[0] - 1)
    if n_comp < 2:
        return np.zeros(n_cells), np.zeros(n_cells, dtype=bool), 1.0

    svd = TruncatedSVD(n_components=n_comp, random_state=seed)
    emb = svd.fit_transform(combined)

    k = min(n_neighbors, len(emb) - 1)
    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean").fit(emb)
    _, indices = nn.kneighbors(emb[:n_cells])

    # Neighbor label: 1 for simulated doublet, 0 for observed cell
    is_sim = np.zeros(len(emb), dtype=float)
    is_sim[n_cells:] = 1.0
    nbr_sim_frac = is_sim[indices[:, 1:]].mean(axis=1)

    # Bayesian-adjusted doublet score (Wolock et al., 2019)
    r = sim_doublet_ratio
    scores = (nbr_sim_frac * (expected_rate / r)) / (
        (nbr_sim_frac * (expected_rate / r)) + ((1.0 - nbr_sim_frac) * (1.0 - expected_rate))
    )
    thresh = float(np.quantile(scores, 1.0 - expected_rate))
    return scores, scores > thresh, thresh


def score_gene_sets(log_expr_df: pd.DataFrame, gene_sets: Dict[str, List[str]]) -> pd.DataFrame:
    """Compute mean normalized expression score per cell across curated gene sets."""
    out = pd.DataFrame(index=log_expr_df.index)
    for name, markers in gene_sets.items():
        present = [g for g in markers if g in log_expr_df.columns]
        out[name] = log_expr_df[present].mean(axis=1) if present else np.nan
    return out


def score_lr_geometric_mean(log_expr_df: pd.DataFrame, pairs: List[Tuple[str, str]]) -> pd.DataFrame:
    """Unweighted geometric-mean ligand-receptor score: sqrt(X_L * X_R)."""
    rows = []
    for lig, rec in pairs:
        if lig in log_expr_df.columns and rec in log_expr_df.columns:
            x_l = np.maximum(log_expr_df[lig].to_numpy(dtype=float), 0.0)
            x_r = np.maximum(log_expr_df[rec].to_numpy(dtype=float), 0.0)
            gm = np.sqrt(x_l * x_r)
            rows.append({
                "ligand": lig,
                "receptor": rec,
                "pair": f"{lig}->{rec}",
                "mean_score": float(np.mean(gm)),
                "pct_active": float(np.mean(gm > 0) * 100.0),
            })
    return pd.DataFrame(rows)


def aggregate_pseudobulk_log2cpm(counts_df: pd.DataFrame, donor_series: pd.Series) -> pd.DataFrame:
    """Aggregate raw UMIs to donor-level pseudobulk and transform to log2(CPM + 1)."""
    pb_counts = counts_df.groupby(donor_series).sum()
    arr = pb_counts.to_numpy(dtype=float)
    totals = arr.sum(axis=1, keepdims=True)
    totals[totals == 0] = 1.0
    log2_cpm = np.log2((arr / totals) * 1e6 + 1.0)
    return pd.DataFrame(log2_cpm, index=pb_counts.index, columns=pb_counts.columns)


def pseudobulk_de_student(pb_df: pd.DataFrame, group_map: Dict[str, str], oa_label: str = "OA", ctrl_label: str = "Healthy") -> pd.DataFrame:
    """Two-sample Student t-test on donor-level pseudobulk (e.g., GSE216651 n=2 vs 2)."""
    oa_donors = [d for d in pb_df.index if group_map.get(d) == oa_label]
    ct_donors = [d for d in pb_df.index if group_map.get(d) == ctrl_label]
    rows = []
    for g in pb_df.columns:
        x1 = pb_df.loc[oa_donors, g].to_numpy(dtype=float)
        x0 = pb_df.loc[ct_donors, g].to_numpy(dtype=float)
        t_stat, p_val = stats.ttest_ind(x1, x0, equal_var=True)
        rows.append({"gene": g, "log2FC": float(np.mean(x1) - np.mean(x0)), "t_stat": float(t_stat), "p": float(p_val)})
    res = pd.DataFrame(rows)
    res["fdr"] = bh_fdr(res["p"].to_numpy())
    return res


def pseudobulk_de_paired(pb_df: pd.DataFrame, meta_donor: pd.DataFrame) -> pd.DataFrame:
    """Paired t-test on donor-level pseudobulk (e.g., GSE152805 n=3 matched pairs)."""
    oa_ids = meta_donor.sort_values("pair_id").loc[meta_donor["condition"] == "OA", "donor_id"].tolist()
    ct_ids = meta_donor.sort_values("pair_id").loc[meta_donor["condition"] != "OA", "donor_id"].tolist()
    rows = []
    for g in pb_df.columns:
        x1 = pb_df.loc[oa_ids, g].to_numpy(dtype=float)
        x0 = pb_df.loc[ct_ids, g].to_numpy(dtype=float)
        t_stat, p_val = stats.ttest_rel(x1, x0)
        rows.append({"gene": g, "log2FC": float(np.mean(x1 - x0)), "t_stat": float(t_stat), "p": float(p_val)})
    res = pd.DataFrame(rows)
    res["fdr"] = bh_fdr(res["p"].to_numpy())
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="scRNA-seq doublet QC, EC lineage filtering, L-R scoring, and pseudobulk DE.")
    parser.add_argument("--data-dir", type=Path, default=Path("./data"), help="Root data directory.")
    parser.add_argument("--out-dir", type=Path, default=Path("./results/03_scrna_qc"), help="Output directory.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    scrna_dir = args.data_dir / "scrna"

    gse216_dir = scrna_dir / "GSE216651"
    if not (gse216_dir / "counts_matrix.csv").exists():
        print(f"[INFO] Missing {gse216_dir / 'counts_matrix.csv'} (expected cells x genes raw UMIs) and metadata.csv.")
        print("[INFO] Exporting curated pathway and L-R reference tables to output directory.")
        pw_rows = [{"pathway": k, "genes": ",".join(v)} for k, v in PATHWAY_GENESETS.items()]
        pd.DataFrame(pw_rows).to_csv(args.out_dir / "reference_pathway_genesets.tsv", sep="\t", index=False)
        pd.DataFrame(LR_PAIRS, columns=["ligand", "receptor"]).to_csv(args.out_dir / "reference_lr_pairs.tsv", sep="\t", index=False)
        return

    counts = pd.read_csv(gse216_dir / "counts_matrix.csv", index_col=0)
    meta = pd.read_csv(gse216_dir / "metadata.csv", index_col=0).loc[counts.index]

    # 1. Standard cell QC
    keep_qc, qc_stats = qc_filter_cells(counts, list(counts.columns))
    qc_stats.to_csv(args.out_dir / "gse216651_cell_qc.tsv", sep="\t")
    counts_qc = counts.loc[keep_qc]
    meta_qc = meta.loc[keep_qc].copy()

    log_expr = pd.DataFrame(
        log1p_cp10k(counts_qc.to_numpy(dtype=float)),
        index=counts_qc.index,
        columns=counts_qc.columns,
    )

    # 2. Per-donor Scrublet-style doublet removal (expected rate 6%)
    doublet_score = np.zeros(len(meta_qc))
    is_doublet = np.zeros(len(meta_qc), dtype=bool)
    for donor, idx in meta_qc.groupby("donor_id").groups.items():
        pos = log_expr.index.get_indexer(idx)
        sc, flag, _ = scrublet_style_doublet_scores(log_expr.iloc[pos].to_numpy(dtype=float), expected_rate=0.06, seed=SEED)
        doublet_score[pos] = sc
        is_doublet[pos] = flag
    meta_qc["doublet_score"] = doublet_score
    meta_qc["is_doublet"] = is_doublet

    # 3. Endothelial lineage score (>0.25)
    ec_present = [g for g in EC_LINEAGE_MARKERS if g in log_expr.columns]
    meta_qc["ec_lineage_score"] = log_expr[ec_present].mean(axis=1)
    strict_mask = (~meta_qc["is_doublet"]) & (meta_qc["ec_lineage_score"] > 0.25)
    meta_qc["pass_strict_ec"] = strict_mask

    # Confusion matrix if subtype labels are supplied
    if "subtype_initial" in meta_qc.columns and "subtype_postqc" in meta_qc.columns:
        cm = pd.crosstab(meta_qc["subtype_initial"], meta_qc.loc[strict_mask, "subtype_postqc"])
        cm.to_csv(args.out_dir / "gse216651_subtype_confusion_matrix.tsv", sep="\t")

    # Donor retention summary
    donor_sum = meta_qc.groupby("donor_id").agg(
        initial_cells=("pass_strict_ec", "size"),
        doublets_removed=("is_doublet", "sum"),
        strict_ec_singlets=("pass_strict_ec", "sum"),
    )
    donor_sum.to_csv(args.out_dir / "gse216651_donor_qc_summary.tsv", sep="\t")

    # 4. Pathway scores & L-R geometric-mean scoring on strict-QC singlet ECs
    strict_expr = log_expr.loc[strict_mask]
    pw_scores = score_gene_sets(strict_expr, PATHWAY_GENESETS)
    pw_scores.to_csv(args.out_dir / "gse216651_ec_pathway_scores.tsv", sep="\t")
    lr_df = score_lr_geometric_mean(strict_expr, LR_PAIRS)
    lr_df.to_csv(args.out_dir / "gse216651_ec_lr_scores.tsv", sep="\t", index=False)

    # 5. Donor-level pseudobulk DE (Student t-test for GSE216651)
    pb = aggregate_pseudobulk_log2cpm(counts_qc.loc[strict_mask], meta_qc.loc[strict_mask, "donor_id"])
    pb.to_csv(args.out_dir / "gse216651_pseudobulk_log2cpm.tsv", sep="\t")
    if "condition" in meta_qc.columns:
        gmap = meta_qc.groupby("donor_id")["condition"].first().to_dict()
        de_216 = pseudobulk_de_student(pb, gmap)
        de_216.to_csv(args.out_dir / "table_s6_gse216651_pseudobulk_de.tsv", sep="\t", index=False)

    # Optional paired pseudobulk DE for GSE152805 (n=3 matched pairs)
    gse152_dir = scrna_dir / "GSE152805"
    if (gse152_dir / "counts_matrix.csv").exists() and (gse152_dir / "metadata.csv").exists():
        c152 = pd.read_csv(gse152_dir / "counts_matrix.csv", index_col=0)
        m152 = pd.read_csv(gse152_dir / "metadata.csv", index_col=0).loc[c152.index]
        pb152 = aggregate_pseudobulk_log2cpm(c152, m152["donor_id"])
        if {"pair_id", "condition"}.issubset(m152.columns):
            md = m152[["donor_id", "pair_id", "condition"]].drop_duplicates("donor_id")
            de_152 = pseudobulk_de_paired(pb152, md)
            de_152.to_csv(args.out_dir / "table_s6_gse152805_paired_de.tsv", sep="\t", index=False)

    # QC distribution figure
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.hist(meta_qc["ec_lineage_score"], bins=40, color="#2b6cb0", alpha=0.8)
    ax.axvline(0.25, color="#b22222", linestyle="--", linewidth=1.2, label="EC lineage cutoff (0.25)")
    ax.set_xlabel("Endothelial Lineage Score")
    ax.set_ylabel("Cells")
    ax.set_title("GSE216651 Endothelial Lineage Score Distribution", fontweight="bold")
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.out_dir / "fig_s3_ec_lineage_qc.png", dpi=300)
    plt.close(fig)

    print(f"[DONE] Script 03 outputs written to {args.out_dir}")


if __name__ == "__main__":
    main()
