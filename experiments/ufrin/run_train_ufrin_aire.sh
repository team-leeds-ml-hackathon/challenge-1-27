#!/bin/bash
#SBATCH --job-name=ufrin_train
#SBATCH --time=08:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/mnt/scratch/users/%u/trustfill/ufrin/logs/ufrin_%j.out
#SBATCH --error=/mnt/scratch/users/%u/trustfill/ufrin/logs/ufrin_%j.err
#
# Train U-FRIN on the combined external AFM pool.
#
# Before submitting, create the log directory and make sure the data are in
# place. See experiments/ufrin/README.md for the full upload and environment
# commands.
#
# Override defaults with environment variables if needed, for example:
#   UFRIN_RUN_NAME=seed1 SEED=1 sbatch experiments/ufrin/run_train_ufrin_aire.sh
#   TRUSTFILL_DATA_DIR=/some/other/data sbatch experiments/ufrin/run_train_ufrin_aire.sh

set -eo pipefail

module load miniforge
conda activate trustfill-ufrin
set -u

cd "${SLURM_SUBMIT_DIR:-$PWD}"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

DATA_ROOT="${TRUSTFILL_DATA_DIR:-/mnt/scratch/users/${USER}/trustfill/data}"
EXTERNAL_DIR="${UFRIN_EXTERNAL_DIR:-${DATA_ROOT}/Waals epitaxy of 2D materials&afmlevel dataset}"
RUN_ROOT="${UFRIN_RUN_ROOT:-/mnt/scratch/users/${USER}/trustfill/ufrin}"
RUN_NAME="${UFRIN_RUN_NAME:-seed${SEED:-0}}"
OUT_DIR="${RUN_ROOT}/${RUN_NAME}"

mkdir -p "${OUT_DIR}"

echo "host: $(hostname)"
echo "python: $(command -v python)"
echo "project: ${PWD}"
echo "dataset root: ${DATA_ROOT}"
echo "external dataset: ${EXTERNAL_DIR}"
echo "run output: ${OUT_DIR}"

python -c "import torch, sys; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no visible GPU'); sys.exit(0 if torch.cuda.is_available() else 1)"

python -m experiments.ufrin.train \
    --external-dir "${EXTERNAL_DIR}" \
    --data-dir "${DATA_ROOT}" \
    --out-dir "${OUT_DIR}" \
    --epochs "${UFRIN_EPOCHS:-120}" \
    --batch-size "${UFRIN_BATCH_SIZE:-8}" \
    --learning-rate "${UFRIN_LEARNING_RATE:-3e-4}" \
    --patience "${UFRIN_PATIENCE:-20}" \
    --seed "${SEED:-0}" \
    --device cuda

echo "DONE. Artifacts in ${OUT_DIR}"
ls -lh "${OUT_DIR}"
