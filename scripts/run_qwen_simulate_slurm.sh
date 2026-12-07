#!/usr/bin/env bash
#SBATCH -J qwen-simulate
#SBATCH -A etur92
#SBATCH -q acc_ehpc
#SBATCH -p acc
#SBATCH -t 06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --gres=gpu:2
# OZY-180: Qwen reads its own explanations (experiments/papermaxxing/qwen_simulate.py run).
# Same model placement as run_qwen_manyshot_explain_slurm.sh (2 H100, device_map=auto).
# Required: PROJECT_ROOT, INPUTS, OUT_DIR.
set -euo pipefail
module purge
module load bsc/1.0
BASE=/gpfs/projects/etur92/ozu647717
PROJECT_ROOT="${PROJECT_ROOT:?Set PROJECT_ROOT}"
OUT_DIR="${OUT_DIR:?Set OUT_DIR}"
MODEL_DIR="${MODEL_DIR:-$BASE/models/Qwen3.8-27B}"
source "${ENV_ACTIVATE:-$BASE/venvs/gemma4_12b_tf5_14_1/bin/activate}"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
cd "$PROJECT_ROOT"
mkdir -p "$OUT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python experiments/papermaxxing/qwen_simulate.py run --inputs "${INPUTS:?Set INPUTS}" --model-dir "$MODEL_DIR" --out-dir "$OUT_DIR"
