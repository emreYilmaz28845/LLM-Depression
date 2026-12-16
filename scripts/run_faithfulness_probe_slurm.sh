#!/usr/bin/env bash
#SBATCH -J qwen-faith-probe
#SBATCH -A etur92
#SBATCH -q acc_ehpc
#SBATCH -p acc
#SBATCH -t 06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --gres=gpu:2
# Faithfulness / confidence / sampling probe on DAIC test 47 (experiments/papermaxxing/faithfulness_probe.py).
# Same model placement as run_qwen_manyshot_explain_slurm.sh (2 H100, device_map=auto).
# Required: PROJECT_ROOT, MANIFEST, OUT_DIR, N_SHOTS. Optional: REFERENCE_DIR, EXTRA_ARGS.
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
python -c 'import torch, transformers; print("versions", torch.__version__, transformers.__version__)'
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
ARGS=(--manifest "${MANIFEST:?Set MANIFEST}" --model-dir "$MODEL_DIR" --out-dir "$OUT_DIR")
[ -n "${N_SHOTS:-}" ] && ARGS+=(--n-shots "$N_SHOTS")  # optional under --protocol folds (default all fold-train)
[ -n "${REFERENCE_DIR:-}" ] && ARGS+=(--reference-dir "$REFERENCE_DIR")
# shellcheck disable=SC2206
[ -n "${EXTRA_ARGS:-}" ] && ARGS+=($EXTRA_ARGS)
python experiments/papermaxxing/faithfulness_probe.py "${ARGS[@]}"
nvidia-smi --query-gpu=memory.used --format=csv,noheader || true
