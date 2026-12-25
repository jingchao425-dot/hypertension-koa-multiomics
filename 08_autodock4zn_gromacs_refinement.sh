#!/usr/bin/env bash
# ==============================================================================
# 08_autodock4zn_gromacs_refinement.sh
# Optional GPU-ready refinement template for:
#   1) AutoDock4Zn receptor preparation with tetrahedral catalytic Zn2+
#      pseudo-atoms (specifically tailored for human ACE, PDB: 1O86).
#   2) 100 ns explicit-solvent GROMACS molecular dynamics (MD) simulation
#      using CHARMM36m or AMBER99SB-ILDN, TIP3P water, 0.15 M NaCl,
#      310 K, 1 bar, followed by RMSD, Zn2+ coordination distance, and
#      optional MM/PBSA (gmx_MMPBSA) post-processing.
#
# Usage:
#   bash optional/08_autodock4zn_gromacs_refinement.sh \
#       --pdb ./data/structures/1O86.pdb \
#       --ligand ./data/structures/ligands/lisinopril.sdf \
#       --forcefield charmm36m \
#       --ns 100 \
#       --out-dir ./results/08_md
# ==============================================================================

set -euo pipefail

PDB_FILE=""
LIGAND_FILE=""
FORCEFIELD="charmm36m"
SIM_NS=100
OUT_DIR="./results/08_md"
SKIP_AD4ZN=0
TEMP_K=310
PRESSURE_BAR=1.0
SALT_CONC=0.15
SEED=42
GPU_FLAGS="-nb gpu -pme gpu -bonded gpu -update gpu"

usage() {
    cat <<EOF
Usage: $0 --pdb <receptor.pdb> --ligand <ligand.sdf|mol2> [options]

Options:
  --pdb <path>          Input receptor PDB (e.g., 1O86.pdb)
  --ligand <path>       Input ligand SDF/MOL2 file
  --forcefield <name>   charmm36m (default) or amber99sb-ildn
  --ns <int>            Production MD length in nanoseconds (default: 100)
  --out-dir <path>      Output directory (default: ./results/08_md)
  --cpu-only            Disable GROMACS GPU offloading flags
  --skip-ad4zn          Skip AutoDock4Zn pseudo-atom receptor preparation
  -h, --help            Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --pdb) PDB_FILE="$2"; shift 2 ;;
        --ligand) LIGAND_FILE="$2"; shift 2 ;;
        --forcefield) FORCEFIELD="$2"; shift 2 ;;
        --ns) SIM_NS="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --cpu-only) GPU_FLAGS=""; shift ;;
        --skip-ad4zn) SKIP_AD4ZN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "[ERROR] Unknown argument: $1" >&2; usage; exit 1 ;;
    esac
done

if [[ -z "$PDB_FILE" || -z "$LIGAND_FILE" ]]; then
    echo "[ERROR] Both --pdb and --ligand are required." >&2
    usage
    exit 1
fi

if [[ ! -f "$PDB_FILE" ]]; then
    echo "[ERROR] Receptor PDB not found: $PDB_FILE" >&2
    exit 1
fi

if [[ ! -f "$LIGAND_FILE" ]]; then
    echo "[ERROR] Ligand file not found: $LIGAND_FILE" >&2
    exit 1
fi

mkdir -p "$OUT_DIR"/{ad4zn,gromacs,mdp,analysis}

# Convert target nanoseconds to 2 fs steps (1 ns = 500,000 steps)
NSTEPS=$(( SIM_NS * 500000 ))

echo "=================================================================="
echo "AutoDock4Zn + GROMACS 100 ns Refinement Pipeline"
echo "  Receptor   : $PDB_FILE"
echo "  Ligand     : $LIGAND_FILE"
echo "  Forcefield : $FORCEFIELD"
echo "  Duration   : ${SIM_NS} ns (${NSTEPS} steps at dt=0.002 ps)"
echo "  Conditions : ${TEMP_K} K, ${PRESSURE_BAR} bar, ${SALT_CONC} M NaCl, seed=${SEED}"
echo "  Output Dir : $OUT_DIR"
echo "=================================================================="

# ------------------------------------------------------------------------------
# Step 1: AutoDock4Zn receptor preparation (tetrahedral Zn2+ pseudo-atoms)
# ------------------------------------------------------------------------------
if [[ "$SKIP_AD4ZN" -eq 0 ]]; then
    echo "[Step 1] Preparing receptor with AutoDock4Zn tetrahedral Zn2+ pseudo-atoms..."
    if command -v prepare_receptor4.py >/dev/null 2>&1 && command -v zinc_pseudo.py >/dev/null 2>&1; then
        prepare_receptor4.py -r "$PDB_FILE" -o "$OUT_DIR/ad4zn/receptor.pdbqt" -A hydrogens -U nphs_lps_waters
        zinc_pseudo.py -r "$OUT_DIR/ad4zn/receptor.pdbqt" -o "$OUT_DIR/ad4zn/receptor_tz.pdbqt"
        echo "[Step 1] Generated $OUT_DIR/ad4zn/receptor_tz.pdbqt"
        echo "[Note] Update your AD4 .gpf/.dpf to include TZ atom type and AD4Zn.dat parameter file."
    else
        echo "[WARN] prepare_receptor4.py or zinc_pseudo.py not found in PATH."
        echo "       Install MGLTools + AutoDock4Zn (https://autodock.scripps.edu/resources/autodock4zn/) to execute Step 1."
    fi
else
    echo "[Step 1] Skipped (--skip-ad4zn)."
fi

# ------------------------------------------------------------------------------
# Step 2: Generate GROMACS .mdp parameter files
# ------------------------------------------------------------------------------
echo "[Step 2] Writing GROMACS .mdp parameter files..."

cat > "$OUT_DIR/mdp/em.mdp" <<EOF
; Energy minimization (steepest descent)
integrator  = steep
emtol       = 1000.0
emstep      = 0.01
nsteps      = 50000
nstlist     = 10
cutoff-scheme = Verlet
coulombtype = PME
rcoulomb    = 1.2
rvdw        = 1.2
pbc         = xyz
EOF

cat > "$OUT_DIR/mdp/nvt.mdp" <<EOF
; NVT equilibration (100 ps, ${TEMP_K} K, V-rescale)
define                  = -DPOSRES
integrator              = md
nsteps                  = 50000
dt                      = 0.002
nstxout-compressed      = 5000
nstenergy               = 5000
nstlog                  = 5000
continuation            = no
constraint_algorithm    = lincs
constraints             = h-bonds
cutoff-scheme           = Verlet
coulombtype             = PME
rcoulomb                = 1.2
rvdw                    = 1.2
tcoupl                  = V-rescale
tc-grps                 = Protein_LIG Water_and_ions
tau_t                   = 0.1 0.1
ref_t                   = ${TEMP_K} ${TEMP_K}
pcoupl                  = no
pbc                     = xyz
gen_vel                 = yes
gen_temp                = ${TEMP_K}
gen_seed                = ${SEED}
EOF

cat > "$OUT_DIR/mdp/npt.mdp" <<EOF
; NPT equilibration (500 ps, ${TEMP_K} K, ${PRESSURE_BAR} bar, C-rescale)
define                  = -DPOSRES
integrator              = md
nsteps                  = 250000
dt                      = 0.002
nstxout-compressed      = 5000
nstenergy               = 5000
nstlog                  = 5000
continuation            = yes
constraint_algorithm    = lincs
constraints             = h-bonds
cutoff-scheme           = Verlet
coulombtype             = PME
rcoulomb                = 1.2
rvdw                    = 1.2
tcoupl                  = V-rescale
tc-grps                 = Protein_LIG Water_and_ions
tau_t                   = 0.1 0.1
ref_t                   = ${TEMP_K} ${TEMP_K}
pcoupl                  = C-rescale
pcoupltype              = isotropic
tau_p                   = 2.0
ref_p                   = ${PRESSURE_BAR}
compressibility         = 4.5e-5
pbc                     = xyz
gen_vel                 = no
EOF

cat > "$OUT_DIR/mdp/md.mdp" <<EOF
; Production MD (${SIM_NS} ns, ${TEMP_K} K, ${PRESSURE_BAR} bar)
integrator              = md
nsteps                  = ${NSTEPS}
dt                      = 0.002
nstxout-compressed      = 25000
nstenergy               = 25000
nstlog                  = 25000
continuation            = yes
constraint_algorithm    = lincs
constraints             = h-bonds
cutoff-scheme           = Verlet
coulombtype             = PME
rcoulomb                = 1.2
rvdw                    = 1.2
tcoupl                  = V-rescale
tc-grps                 = Protein_LIG Water_and_ions
tau_t                   = 0.1 0.1
ref_t                   = ${TEMP_K} ${TEMP_K}
pcoupl                  = Parrinello-Rahman
pcoupltype              = isotropic
tau_p                   = 2.0
ref_p                   = ${PRESSURE_BAR}
compressibility         = 4.5e-5
pbc                     = xyz
gen_vel                 = no
EOF

# ------------------------------------------------------------------------------
# Step 3: GROMACS system assembly, equilibration, production, and analysis
# ------------------------------------------------------------------------------
if ! command -v gmx >/dev/null 2>&1; then
    echo "[WARN] GROMACS ('gmx') not found in PATH."
    echo "       All .mdp files have been written to $OUT_DIR/mdp/."
    echo "       Load your GROMACS module (e.g., module load gromacs/2023.3-cuda) and re-run."
    exit 0
fi

echo "[Step 3] Running GROMACS topology preparation with force field: $FORCEFIELD..."
gmx pdb2gmx -f "$PDB_FILE" \
    -o "$OUT_DIR/gromacs/protein_processed.gro" \
    -p "$OUT_DIR/gromacs/topol.top" \
    -ff "$FORCEFIELD" \
    -water tip3p \
    -ignh

echo "[NOTE] Insert ligand topology (e.g., generated via CGenFF/CHARMM-GUI for charmm36m"
echo "       or ACPYPE/GAFF2 for amber99sb-ildn) into $OUT_DIR/gromacs/topol.top and"
echo "       save the merged complex as $OUT_DIR/gromacs/complex.gro before continuing."

COMPLEX_GRO="$OUT_DIR/gromacs/complex.gro"
if [[ ! -f "$COMPLEX_GRO" ]]; then
    echo "[INFO] Template paused before solvation because $COMPLEX_GRO does not exist yet."
    exit 0
fi

gmx editconf -f "$COMPLEX_GRO" -o "$OUT_DIR/gromacs/newbox.gro" -c -d 1.0 -bt dodecahedron
gmx solvate -cp "$OUT_DIR/gromacs/newbox.gro" -cs spc216.gro \
    -o "$OUT_DIR/gromacs/solv.gro" -p "$OUT_DIR/gromacs/topol.top"

touch "$OUT_DIR/mdp/ions.mdp"
gmx grompp -f "$OUT_DIR/mdp/ions.mdp" -c "$OUT_DIR/gromacs/solv.gro" \
    -p "$OUT_DIR/gromacs/topol.top" -o "$OUT_DIR/gromacs/ions.tpr" -maxwarn 1
echo "SOL" | gmx genion -s "$OUT_DIR/gromacs/ions.tpr" \
    -o "$OUT_DIR/gromacs/solv_ions.gro" -p "$OUT_DIR/gromacs/topol.top" \
    -pname NA -nname CL -neutral -conc "$SALT_CONC"

# Energy minimization
gmx grompp -f "$OUT_DIR/mdp/em.mdp" -c "$OUT_DIR/gromacs/solv_ions.gro" \
    -p "$OUT_DIR/gromacs/topol.top" -o "$OUT_DIR/gromacs/em.tpr"
gmx mdrun -v -deffnm "$OUT_DIR/gromacs/em"

# NVT & NPT equilibration
gmx grompp -f "$OUT_DIR/mdp/nvt.mdp" -c "$OUT_DIR/gromacs/em.gro" \
    -r "$OUT_DIR/gromacs/em.gro" -p "$OUT_DIR/gromacs/topol.top" \
    -o "$OUT_DIR/gromacs/nvt.tpr"
gmx mdrun -v -deffnm "$OUT_DIR/gromacs/nvt" $GPU_FLAGS

gmx grompp -f "$OUT_DIR/mdp/npt.mdp" -c "$OUT_DIR/gromacs/nvt.gro" \
    -r "$OUT_DIR/gromacs/nvt.gro" -t "$OUT_DIR/gromacs/nvt.cpt" \
    -p "$OUT_DIR/gromacs/topol.top" -o "$OUT_DIR/gromacs/npt.tpr"
gmx mdrun -v -deffnm "$OUT_DIR/gromacs/npt" $GPU_FLAGS

# Production MD
gmx grompp -f "$OUT_DIR/mdp/md.mdp" -c "$OUT_DIR/gromacs/npt.gro" \
    -t "$OUT_DIR/gromacs/npt.cpt" -p "$OUT_DIR/gromacs/topol.top" \
    -o "$OUT_DIR/gromacs/md.tpr"
gmx mdrun -v -deffnm "$OUT_DIR/gromacs/md" $GPU_FLAGS

# Post-processing: PBC correction, backbone RMSD, ligand RMSD, Zn2+ distance
echo -e "Protein\nSystem" | gmx trjconv -s "$OUT_DIR/gromacs/md.tpr" \
    -f "$OUT_DIR/gromacs/md.xtc" -o "$OUT_DIR/analysis/md_noPBC.xtc" -pbc mol -center
echo -e "Backbone\nBackbone" | gmx rms -s "$OUT_DIR/gromacs/md.tpr" \
    -f "$OUT_DIR/analysis/md_noPBC.xtc" -o "$OUT_DIR/analysis/rmsd_backbone.xvg" -tu ns
echo -e "Backbone\nLIG" | gmx rms -s "$OUT_DIR/gromacs/md.tpr" \
    -f "$OUT_DIR/analysis/md_noPBC.xtc" -o "$OUT_DIR/analysis/rmsd_ligand.xvg" -tu ns

# Optional catalytic Zn2+ coordination distance (requires index group 'ZN_LIG_O')
if [[ -f "$OUT_DIR/gromacs/index_zn.ndx" ]]; then
    gmx distance -s "$OUT_DIR/gromacs/md.tpr" -f "$OUT_DIR/analysis/md_noPBC.xtc" \
        -n "$OUT_DIR/gromacs/index_zn.ndx" -select 'group "ZN" plus group "LIG_COORD"' \
        -oall "$OUT_DIR/analysis/zn_coordination_dist.xvg" -tu ns
fi

# Optional MM/PBSA binding free energy (last 20 ns)
if command -v gmx_MMPBSA >/dev/null 2>&1 && [[ -f "$OUT_DIR/mdp/mmpbsa.in" ]]; then
    gmx_MMPBSA -O -i "$OUT_DIR/mdp/mmpbsa.in" \
        -cs "$OUT_DIR/gromacs/md.tpr" \
        -ct "$OUT_DIR/analysis/md_noPBC.xtc" \
        -ci "$OUT_DIR/gromacs/index.ndx" \
        -cp "$OUT_DIR/gromacs/topol.top" \
        -o "$OUT_DIR/analysis/FINAL_RESULTS_MMPBSA.dat" \
        -eo "$OUT_DIR/analysis/FINAL_RESULTS_MMPBSA.csv"
fi

echo "[DONE] Refinement workflow complete. Outputs written to $OUT_DIR/analysis/"
