# Antihypertensive Targets Diverge Between Synovial Microvascular Remodeling and Systemic Protection in Knee Osteoarthritis

GitHub/Zenodo-ready analysis pipeline accompanying the 45-page manuscript. All scripts use a global random seed of `42`, two-sided significance threshold `alpha = 0.05`, Benjamini–Hochberg false discovery rate (`BH-FDR < 0.05` for confirmatory findings vs. nominal `P < 0.05` for exploratory signals), and European-ancestry **GRCh37/hg19** genomic coordinates.

No experimental outputs or synthetic results are fabricated in this repository. Each script implements the statistical estimators, quality-control pipelines, API queries, and plotting routines described in **Methods 2.2–2.7** and expects real public datasets to be placed under `--data-dir` as specified below.

## Repository Contents

| File | Manuscript Section | Tables & Figures | Purpose |
| --- | --- | --- | --- |
| `01_mr_coloc_phewas_ld.py` | Methods 2.2 / 3.1 | Tables S1–S3, S2B; Fig 1, S1 | Univariable IVW / Weighted Median MR, BMI-adjusted MVMR, drug-target cis-MR (12 loci, 8 prioritized), Wakefield `coloc.abf`, FinnGen R11 + GO v1/v2 replication meta-analysis, safety PheWAS, Ensembl 1000G EUR LD-proxy audit, correlated-IVW bounds |
| `02_bulk_meta_and_cv.py` | Methods 2.3 / 3.2 | Tables S4–S5; Fig 2, S2 | 3-tissue KOA bulk meta-analysis (GSE51588, GSE114007, GSE55235; Hedges' g, DL random-effects, Stouffer Z, Fisher P), donor-averaged GSE51588 sensitivity, 4-target L2 logistic regression 5-fold CV / GroupKFold with DeLong 95% CI, Brier score, calibration, and DCA |
| `03_scrna_doublet_qc_pseudobulk.py` | Methods 2.4 / 3.3 | Table S6; Fig 3, S3, S7 | Multi-tissue scRNA-seq QC (`GSE216651`, `GSE152805`, `GSE196678`), per-donor Scrublet-style simulated-doublet kNN removal, endothelial lineage filtering, subtype confusion matrix, 6 pathway scores, geometric-mean L–R scoring, donor-level pseudobulk t-tests |
| `04_endothelial_gsea_bridging.py` | Methods 2.5 / 3.4 | Table S7; Fig 4 | `limma`-style empirical-Bayes moderated t-statistic ranking (`GSE160611`, `GSE211978`, `GSE216651`), Top 200 UP/DOWN signature extraction, bidirectional weighted preranked GSEA (p=1, 2,000 permutations), joint BH-FDR, cross-cohort `GSE248454` Vessel ROI validation |
| `05_spatial_pain_ols_hpa.py` | Methods 2.6–2.7 / 3.5 | Table S8; Fig 5 | `GSE248454` GeoMx WTA Q3 matrix (32 patients, 96 paired ROIs), pathway Z-scores, paired Wilcoxon tests, within-Vessel Spearman correlations, baseline balance checks, 22-feature OLS pain regressions (df=30/27/25), Human Protein Atlas (HPA) JSON API query |
| `06_docking_vina_benchmark.py` | Methods 2.7 / Suppl. | Table S9 aux; Fig S4 | Open Babel (pH 7.4) + AutoDock Vina v1.2.3 docking wrapper across 4 PDB structures (`1O86`, `7S1X`, `8XVK`, `9UWL`) and 12 drugs, heavy-atom redocking RMSD, non-covalent contacts, ACE Zn2+ coordination check |
| `07_four_pillar_synthesis_figures.py` | Results 3.6 | Tables S9–S10; Fig 6, S5, S6 | Integrates outputs from Scripts 01–05 with structured metadata for 5 published clinical cohorts/RCTs to generate the four-pillar concordance matrix, 6-target summary matrix, 5-ring radial Graphical Abstract, and Table S10 gene-set definitions |
| `optional/08_autodock4zn_gromacs_refinement.sh` | Suppl. Methods | — | GPU-ready bash template for AutoDock4Zn tetrahedral Zn2+ prep and 100 ns explicit-solvent GROMACS MD (CHARMM36m / AMBER99SB-ILDN, TIP3P, 0.15 M NaCl, 310 K, 1 bar, RMSD / Zn2+ / MM/PBSA) |

## Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

External CLI binaries (only required if running `06_docking_vina_benchmark.py` or `optional/08_autodock4zn_gromacs_refinement.sh`):
- **Open Babel** (`obabel >= 3.1.1`)
- **AutoDock Vina** (`vina >= 1.2.3`)
- **AutoDock4Zn / MGLTools** & **GROMACS** (`gmx >= 2023.x`, CUDA optional)

## Public Dataset Placement (`--data-dir`)

Place downloaded, unmodified public datasets in the following directory structure relative to `--data-dir` (default: `./data`):

```text
data/
├── gwas/
│   ├── ukb_sbp_hg19.tsv.gz              # UK Biobank SBP GWAS summary stats (GRCh37/hg19)
│   ├── ukb_dbp_hg19.tsv.gz              # UK Biobank DBP GWAS summary stats (GRCh37/hg19)
│   ├── giant_gcst006900_bmi_hg19.tsv.gz # GIANT+UKB BMI (GCST006900)
│   ├── finngen_r11_koa_hg19.tsv.gz      # FinnGen R11 Knee Osteoarthritis (lifted to GRCh37/hg19)
│   ├── go_v1_v2_koa_hg19.tsv.gz         # Genetics of Osteoarthritis (GO) v1/v2 KOA
│   └── finngen_r11_safety/              # gout.tsv.gz, osteoporosis.tsv.gz, hypokalemia.tsv.gz
├── bulk/
│   ├── GSE51588/                        # expression.tsv, metadata.tsv (SCB 40 OA vs 10 Ctrl; paired MT/LT)
│   ├── GSE114007/                       # counts.tsv, metadata.tsv (Cartilage 20 OA vs 18 Ctrl)
│   ├── GSE55235/                        # expression.tsv, metadata.tsv (Synovium 10 OA vs 10 Ctrl)
│   ├── GSE75360/                        # expression.tsv, metadata.tsv (Validation cohort)
│   └── GSE74144/                        # expression.tsv, metadata.tsv (Validation cohort)
├── scrna/
│   ├── GSE216651/                       # counts_matrix.csv/h5ad, metadata.csv (synovium ECs)
│   ├── GSE152805/                       # counts_matrix.csv/h5ad, metadata.csv (paired synovium/cartilage)
│   └── GSE196678/                       # counts_matrix.csv/h5ad, metadata.csv (multi-tissue reference)
├── in_vitro/
│   ├── GSE160611/                       # expression.tsv, metadata.tsv (HAEC OS vs PS 4h/24h, n=21)
│   └── GSE211978/                       # expression.tsv, metadata.tsv (F/M HUVEC 1 uM Ang II 24h, n=12)
├── spatial/
│   └── GSE248454/                       # geomx_q3.tsv, metadata.tsv (GeoMx WTA v3.0.0.182, 32 pts, 96 ROIs)
└── structures/
    ├── 1O86.pdb                         # Human ACE (with catalytic Zn2+)
    ├── 7S1X.pdb                         # Human SLC12A2 (NKCC1)
    ├── 8XVK.pdb                         # Human EDNRA
    ├── 9UWL.pdb                         # Human AVPR1A
    └── ligands/                         # <drug_name>.sdf or .smi for 12 antihypertensive compounds
```

Each script checks for required files on startup and prints clear guidance if an input file is missing.

## Execution Order

```bash
DATA_DIR=./data
OUT_DIR=./results

python3 01_mr_coloc_phewas_ld.py --data-dir "$DATA_DIR" --out-dir "$OUT_DIR/01_mr_coloc"
python3 02_bulk_meta_and_cv.py --data-dir "$DATA_DIR" --out-dir "$OUT_DIR/02_bulk_meta_cv"
python3 03_scrna_doublet_qc_pseudobulk.py --data-dir "$DATA_DIR" --out-dir "$OUT_DIR/03_scrna_qc"
python3 04_endothelial_gsea_bridging.py --data-dir "$DATA_DIR" --out-dir "$OUT_DIR/04_gsea_bridging"
python3 05_spatial_pain_ols_hpa.py --data-dir "$DATA_DIR" --out-dir "$OUT_DIR/05_spatial_hpa"
python3 06_docking_vina_benchmark.py --data-dir "$DATA_DIR" --out-dir "$OUT_DIR/06_docking"
python3 07_four_pillar_synthesis_figures.py --data-dir "$OUT_DIR" --out-dir "$OUT_DIR/07_synthesis"

# Optional GPU structural refinement (requires GROMACS + AutoDock4Zn):
# bash optional/08_autodock4zn_gromacs_refinement.sh --pdb ./data/structures/1O86.pdb --ligand ./data/structures/ligands/lisinopril.sdf --out-dir "$OUT_DIR/08_md"
```

Pass `--skip-api` to Scripts `01` and `05` when running offline to skip live Ensembl REST / Human Protein Atlas queries.

## Reproducibility & Statistical Conventions

- **Random seed**: `SEED = 42` across NumPy, scikit-learn CV splits, doublet simulation, and GSEA permutations.
- **Hypothesis testing**: Two-sided `alpha = 0.05`.
- **Multiple testing**: Benjamini–Hochberg FDR (`BH-FDR < 0.05`) designates confirmatory findings; nominal `P < 0.05` designates exploratory signals.
- **Genome build**: European-ancestry `GRCh37/hg19` (FinnGen R11 summary statistics should be lifted over from GRCh38 to GRCh37 before running Script `01`).

## Zenodo Archiving Checklist

Before minting a DOI on Zenodo:
- [ ] Verify no restricted individual-level patient data or API tokens are included in the release tarball.
- [ ] Confirm `LICENSE` (e.g., MIT or Apache-2.0) and `CITATION.cff` metadata match the final manuscript author list and title.
- [ ] Tag a Git release matching the exact submission version (e.g., `v1.0.0-manuscript`).
- [ ] Run `python3 -m py_compile 0*.py` and `bash -n optional/08_autodock4zn_gromacs_refinement.sh`.
- [ ] Record the Zenodo concept DOI and version DOI in the manuscript Data and Code Availability statement.
