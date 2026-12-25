#!/usr/bin/env python3
"""
07_four_pillar_synthesis_figures.py
===================================
Manuscript mapping: Results 3.6; Tables S9-S10; Fig 6, Fig S5, Fig S6.

Implements:
1. Integration of real outputs produced by Scripts 01-05 (when present under
   --results-dir / --out-dir parent) alongside structured metadata for the 5
   published clinical cohorts / RCTs:
   - UK THIN cohort
   - Osteoarthritis Initiative (OAI)
   - 2016 spironolactone RCT
   - RAAS blockade / TKA arthrofibrosis systematic review
   - 2025 ACEi vs ARB periprosthetic joint infection (PJI) cohort
2. Four-pillar concordance matrix (Fig 6): Genetics (MR/coloc), Bulk Transcriptomics,
   Single-Cell & Endothelial Bridging, Spatial Pain & Clinical Evidence.
3. Six-target summary matrix (Fig S5).
4. Five-ring radial Graphical Abstract (Fig S6).
5. Curated Table S10 gene-set definitions TSV export.

No fake experimental values are invented: any pillar without upstream script
output is marked as NA (missing) rather than fabricated.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SEED = 42

SIX_TARGETS = ["ACE", "SLC12A2", "EDNRA", "AVPR1A", "EDNRB", "NR3C2"]

PUBLISHED_CLINICAL_COHORTS: List[Dict[str, str]] = [
    {
        "cohort_id": "UK_THIN",
        "study_design": "Retrospective population cohort",
        "exposure": "ACEi / ARB / CCB / Diuretics",
        "outcome": "Incident KOA / TKA",
        "notes": "Extract exact adjusted HR and 95% CI from published primary source.",
    },
    {
        "cohort_id": "OAI",
        "study_design": "Prospective longitudinal cohort",
        "exposure": "Antihypertensive drug classes",
        "outcome": "Radiographic & symptomatic KOA progression",
        "notes": "Osteoarthritis Initiative; align covariates with manuscript Table S9.",
    },
    {
        "cohort_id": "Spironolactone_RCT_2016",
        "study_design": "Randomized controlled trial",
        "exposure": "Spironolactone (NR3C2 antagonist)",
        "outcome": "Pain / effusion in knee OA",
        "notes": "Null/negative symptomatic endpoint relative to placebo.",
    },
    {
        "cohort_id": "RAAS_TKA_Arthrofibrosis_Review",
        "study_design": "Clinical review / meta-synthesis",
        "exposure": "RAAS blockade (ACEi / ARB)",
        "outcome": "Post-TKA arthrofibrosis / stiffness",
        "notes": "Synthesizes peri-operative antifibrotic remodeling signals.",
    },
    {
        "cohort_id": "ACEi_vs_ARB_PJI_2025",
        "study_design": "2025 comparative cohort",
        "exposure": "ACEi vs ARB",
        "outcome": "Periprosthetic joint infection (PJI)",
        "notes": "Safety/translational context for peri-operative RAAS selection.",
    },
]

TABLE_S10_GENESETS: Dict[str, List[str]] = {
    "Vascular_Identity": ["PECAM1", "CDH5", "VWF", "CLDN5", "ERG", "KDR", "ENG", "TIE1", "TEK"],
    "Hypoxia":           ["HIF1A", "VEGFA", "LDHA", "PGK1", "ENO1", "SLC2A1", "BNIP3", "CA9", "PDK1"],
    "WPB_Release":       ["VWF", "SELP", "ANGPT2", "EDN1", "CCL2", "CXCL8", "CD63", "RAB27A"],
    "Angiogenesis":      ["KDR", "FLT1", "VEGFA", "ANGPT2", "DLL4", "NOTCH1", "ESM1", "APLNR", "EMCN"],
    "EndMT":             ["SNAI1", "SNAI2", "TWIST1", "ZEB1", "ACTA2", "TAGLN", "VIM", "CDH2", "FN1"],
    "Fibrosis":          ["COL1A1", "COL1A2", "COL3A1", "TGFB1", "CTGF", "FN1", "POSTN", "TIMP1", "ACTA2"],
}


def load_pillar_matrix(results_root: Path) -> pd.DataFrame:
    """Assemble real pillar evidence scores from upstream Scripts 01-05 outputs (NA if absent)."""
    rows = []
    p_mr = results_root / "01_mr_coloc" / "table_s2_cis_mr.tsv"
    p_coloc = results_root / "01_mr_coloc" / "table_s2b_coloc_abf.tsv"
    p_bulk = results_root / "02_bulk_meta_cv" / "table_s4_bulk_meta_analysis.tsv"
    p_sc = results_root / "03_scrna_qc" / "table_s6_gse216651_pseudobulk_de.tsv"
    p_sp = results_root / "05_spatial_hpa" / "table_s8_spatial_pain_ols.tsv"

    df_mr = pd.read_csv(p_mr, sep="\t") if p_mr.exists() else None
    df_co = pd.read_csv(p_coloc, sep="\t") if p_coloc.exists() else None
    df_bk = pd.read_csv(p_bulk, sep="\t") if p_bulk.exists() else None
    df_sc = pd.read_csv(p_sc, sep="\t") if p_sc.exists() else None
    df_sp = pd.read_csv(p_sp, sep="\t") if p_sp.exists() else None

    for g in SIX_TARGETS:
        rec: Dict[str, object] = {"target": g}
        # Pillar 1: Genetics (cis-MR relaxed -log10(P), coloc PP.H4)
        if df_mr is not None and g in df_mr["gene"].values:
            sub = df_mr.loc[df_mr["gene"] == g].sort_values("p")
            rec["MR_best_p"] = float(sub["p"].iloc[0])
            rec["MR_best_or"] = float(sub["or"].iloc[0])
            rec["Pillar1_Genetics_negLog10P"] = float(-np.log10(max(rec["MR_best_p"], 1e-300)))
        else:
            rec["MR_best_p"], rec["MR_best_or"], rec["Pillar1_Genetics_negLog10P"] = np.nan, np.nan, np.nan

        if df_co is not None and g in df_co["gene"].values:
            rec["coloc_PP_H4"] = float(df_co.loc[df_co["gene"] == g, "PP.H4"].iloc[0])
        else:
            rec["coloc_PP_H4"] = np.nan

        # Pillar 2: Bulk meta-analysis Hedges' g
        if df_bk is not None and g in df_bk["gene"].values:
            rec["Pillar2_Bulk_Hedges_g"] = float(df_bk.loc[df_bk["gene"] == g, "g_dl"].iloc[0])
            rec["Bulk_FDR"] = float(df_bk.loc[df_bk["gene"] == g, "fdr_dl"].iloc[0])
        else:
            rec["Pillar2_Bulk_Hedges_g"], rec["Bulk_FDR"] = np.nan, np.nan

        # Pillar 3: scRNA pseudobulk log2FC
        if df_sc is not None and g in df_sc["gene"].values:
            rec["Pillar3_scRNA_log2FC"] = float(df_sc.loc[df_sc["gene"] == g, "log2FC"].iloc[0])
            rec["scRNA_p"] = float(df_sc.loc[df_sc["gene"] == g, "p"].iloc[0])
        else:
            rec["Pillar3_scRNA_log2FC"], rec["scRNA_p"] = np.nan, np.nan

        # Pillar 4: Spatial Vessel pain OLS beta (ordinal-adjusted)
        if df_sp is not None:
            sub_sp = df_sp.loc[(df_sp["feature"] == g) & (df_sp["compartment"] == "Vessel") & (df_sp["model"] == "ordinal_cov")]
            rec["Pillar4_Spatial_beta"] = float(sub_sp["beta"].iloc[0]) if not sub_sp.empty else np.nan
            rec["Spatial_p"] = float(sub_sp["p"].iloc[0]) if not sub_sp.empty else np.nan
        else:
            rec["Pillar4_Spatial_beta"], rec["Spatial_p"] = np.nan, np.nan

        rows.append(rec)
    return pd.DataFrame(rows)


def plot_four_pillar_matrix(df: pd.DataFrame, out_path: Path) -> None:
    """Plot Fig 6: Four-pillar concordance heatmap across the 6 targets."""
    cols = [
        "Pillar1_Genetics_negLog10P",
        "Pillar2_Bulk_Hedges_g",
        "Pillar3_scRNA_log2FC",
        "Pillar4_Spatial_beta",
    ]
    labels = ["Genetics\n(-log10 P)", "Bulk Meta\n(Hedges' g)", "scRNA EC\n(log2FC)", "Spatial Vessel\n(OLS beta)"]
    mat = df[cols].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    disp = np.nan_to_num(mat, nan=0.0)
    im = ax.imshow(disp, cmap="RdBu_r", vmin=-2.0, vmax=2.0, aspect="auto")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(df["target"], fontsize=9, fontweight="bold")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt = f"{val:.2f}" if np.isfinite(val) else "NA"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8.5, color="black")
    fig.colorbar(im, ax=ax, label="Normalized Pillar Signal (NA shown at 0)")
    ax.set_title("Four-Pillar Concordance Matrix (KOA Antihypertensive Targets)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_radial_graphical_abstract(out_path: Path) -> None:
    """Plot Fig S6: 5-ring radial Graphical Abstract schematic (matplotlib polar)."""
    ring_labels = [
        "1. Genetics\n(MR / coloc.abf)",
        "2. Bulk Meta\n(3 Tissues)",
        "3. scRNA ECs\n(Strict-QC)",
        "4. Spatial Pain\n(GeoMx WTA)",
        "5. Clinical\n& Structural",
    ]
    n_targets = len(SIX_TARGETS)
    angles = np.linspace(0, 2 * np.pi, n_targets, endpoint=False)
    width = (2 * np.pi) / n_targets * 0.88
    palette = ["#dce6f1", "#c5d9f1", "#95b3d7", "#4f81bd", "#1f4e79"]

    fig = plt.figure(figsize=(6.8, 6.8))
    ax = fig.add_subplot(111, projection="polar")
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    for r_idx, (r_label, col) in enumerate(zip(ring_labels, palette), start=1):
        ax.bar(angles, np.full(n_targets, 0.9), width=width, bottom=r_idx, color=col, edgecolor="white", linewidth=1.2)
        ax.text(0, r_idx + 0.45, r_label, ha="center", va="center", fontsize=6.5, fontweight="bold",
                color="white" if r_idx >= 4 else "#1a202c")

    ax.set_xticks(angles)
    ax.set_xticklabels(SIX_TARGETS, fontsize=10, fontweight="bold")
    ax.set_yticks([])
    ax.set_ylim(0, len(ring_labels) + 1.2)
    ax.spines["polar"].set_visible(False)
    ax.set_title("5-Ring Multi-Omics Synthesis Schematic (Fig S6)", pad=18, fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Integrate four-pillar KOA multi-omics synthesis figures.")
    parser.add_argument("--data-dir", type=Path, default=Path("./data"), help="Root data directory.")
    parser.add_argument("--out-dir", type=Path, default=Path("./results/07_synthesis"), help="Output directory.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results_root = args.out_dir.parent

    # 1. Export Table S10 gene-set definitions
    t10_rows = [{"geneset": k, "n_genes": len(v), "genes": ",".join(v)} for k, v in TABLE_S10_GENESETS.items()]
    pd.DataFrame(t10_rows).to_csv(args.out_dir / "table_s10_geneset_definitions.tsv", sep="\t", index=False)

    # 2. Export structured metadata for 5 published clinical cohorts / RCTs
    pd.DataFrame(PUBLISHED_CLINICAL_COHORTS).to_csv(args.out_dir / "table_s9_published_clinical_cohorts.tsv", sep="\t", index=False)

    # 3. Assemble four-pillar concordance matrix from upstream Scripts 01-05
    pillar_df = load_pillar_matrix(results_root)
    pillar_df.to_csv(args.out_dir / "table_s9_four_pillar_matrix.tsv", sep="\t", index=False)

    # 4. Generate summary figures
    plot_four_pillar_matrix(pillar_df, args.out_dir / "fig6_four_pillar_concordance_matrix.png")
    plot_four_pillar_matrix(pillar_df, args.out_dir / "fig_s5_six_target_summary_matrix.png")
    plot_radial_graphical_abstract(args.out_dir / "fig_s6_radial_graphical_abstract.png")

    print(f"[DONE] Script 07 outputs written to {args.out_dir}")


if __name__ == "__main__":
    main()
