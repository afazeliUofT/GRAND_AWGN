#!/bin/bash
#SBATCH --job-name=LDPC_GRAND_SYS
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --time=14:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=32G

set -euo pipefail
mkdir -p logs

echo "============================================================"
echo "Job ID:        ${SLURM_JOB_ID}"
echo "Node:          $(hostname)"
echo "CPUs/task:     ${SLURM_CPUS_PER_TASK}"
echo "Submit dir:    ${SLURM_SUBMIT_DIR}"
echo "Start time:    $(date)"
echo "============================================================"

# =========================
# Modules (Narval / CC)
# =========================
module --force purge
module load StdEnv/2023
module load python/3.11 scipy-stack/2024a

# =========================
# Prevent ~/.local contamination
# =========================
export PYTHONNOUSERSITE=1
if [ -n "${PYTHONPATH:-}" ]; then
  export PYTHONPATH="$(echo "${PYTHONPATH}" | tr ':' '\n' | grep -v "${HOME}/.local" | paste -sd ':' -)"
fi

echo "---- module list ----"
module list || true
echo "---------------------"

PYEXE="$(command -v python || true)"
if [ -z "${PYEXE}" ]; then
  PYEXE="$(command -v python3 || true)"
fi
if [ -z "${PYEXE}" ]; then
  echo "[FATAL] No python executable found after module loads."
  exit 1
fi

echo "Python executable: ${PYEXE}"
"${PYEXE}" --version

# =========================
# Work from node-local scratch
# =========================
cd "${SLURM_TMPDIR}"

# >>> your script <<<
SCRIPT_NAME="HW3_PARALLEL_Narval_LDPC_GRAND_systematic_long.py"
cp "${SLURM_SUBMIT_DIR}/${SCRIPT_NAME}" "${SLURM_TMPDIR}/"

# =========================
# Python environment (venv)
# =========================
"${PYEXE}" -m venv --system-site-packages "${SLURM_TMPDIR}/venv"
source "${SLURM_TMPDIR}/venv/bin/activate"

python -m pip install --no-cache-dir --upgrade pip
python -m pip install --no-cache-dir numba joblib

# =========================
# Threading hygiene
# =========================
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

export NUMBA_CACHE_DIR="${SLURM_TMPDIR}/numba_cache"
mkdir -p "${NUMBA_CACHE_DIR}"

export LDPC_GRAND_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

# =========================
# Disable slow checks / side builds
# =========================
export RUN_SANITY_CHECKS=0
export BUILD_DEFAULT_SYSTEMATIC_LDPC=0

# =========================
# Experiment controls
# =========================
export RUN_EXPERIMENTS=1
export RUN_CODES="hw4_sys"

export TARGET_FRAME_ERRORS=200
export MAX_FRAMES=160000

# Parallelize across SNRs: 4 workers × 16 threads/worker
export PARALLEL_OVER_SNR=1
export JOBLIB_BACKEND="loky"
export SNR_PARALLEL_JOBS=4

# Reproducibility
export RNG_SEED_GLOBAL=12345
export INTERLEAVER_SEED=2025

# Output directory (persistent)
export RESULTS_DIR="${SLURM_SUBMIT_DIR}/results"
mkdir -p "${RESULTS_DIR}"

# =========================
# SNR sweep: EXACT HW4 sweep
# =========================
export SNR_SWEEP="2.0,2.25,2.5,2.75,3.0,3.25,3.75"

# =========================
# Systematic LDPC construction knobs (HW4 defaults)
# =========================
export SYS_H_SEED=2025
export SYS_DV_INFO=3
export SYS_DV_PARITY_EXTRA=1

# =========================
# GRAND baseline knobs
# =========================
export GRAND_MAX_WEIGHT=5
export GRAND_MAX_PATTERNS=5000
export GRAND_OVERGEN=1.02
export GRAND_LLR_SOURCE="channel"
export GRAND_BATCH_SIZE=256

# =========================
# MULTI-SNAPSHOT GRAND + ML post-selection (optional)
# =========================
export RUN_HYB_MS=1
export GRAND_MS_TOTAL_PATTERNS=5000
export GRAND_MS_SNAPSHOTS="4,8,12,15"
export GRAND_MS_BUDGETS="2000,1500,1000,500"
export GRAND_MS_MAX_CANDS=4

# =========================
# BOOST (optional; only affects hybXX)
# =========================
export GRAND_USE_BOOST=1
export GRAND_BOOST_MAX_WEIGHT=5
export GRAND_BOOST_OVERGEN=1.02
export GRAND_BOOST_MAX_PATTERNS=15000

echo
echo "==================== RUN: SYSTEMATIC LDPC (HW4 style) ===================="
python -u "${SLURM_TMPDIR}/${SCRIPT_NAME}"

echo
echo "============================================================"
echo "Done. End time: $(date)"
echo "Results are in: ${RESULTS_DIR}"
echo "============================================================"
