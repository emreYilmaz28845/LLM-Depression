#!/usr/bin/env bash
#SBATCH -J todo43-lora-phq8
#SBATCH -A etur92
#SBATCH -q acc_ehpc
#SBATCH -p acc
#SBATCH -t 02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --gres=gpu:2
#
# Todo #43: Run Qwen3.8-27B LoRA checkpoints (DAIC 3 seeds + Turkish 5-fold s1337)
# with the zero-shot PHQ-8 item-scoring prompt (0-3 per item, sum >= 10).
set -euo pipefail
module purge
module load bsc/1.0

BASE=/gpfs/projects/etur92/ozu647717
PROJECT_ROOT="${PROJECT_ROOT:?Set PROJECT_ROOT}"
RUNS_JSON="${RUNS_JSON:?Set RUNS_JSON}"
MODEL_DIR="${MODEL_DIR:-$BASE/models/Qwen3.8-27B}"
TIME_BUDGET_MIN="${TIME_BUDGET_MIN:-105}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-768}"

source "${ENV_ACTIVATE:-$BASE/venvs/gemma4_12b_tf5_14_1/bin/activate}"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

cd "$PROJECT_ROOT"
python -c 'import torch, transformers, peft; print("versions", torch.__version__, transformers.__version__, peft.__version__)'
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

ARGS=(
  --runs-json "$RUNS_JSON"
  --model-dir "$MODEL_DIR"
  --max-new-tokens "$MAX_NEW_TOKENS"
  --time-budget-min "$TIME_BUDGET_MIN"
)
# shellcheck disable=SC2206
[ -n "${EXTRA_ARGS:-}" ] && ARGS+=($EXTRA_ARGS)

python experiments/manyshot_qwen_explain/run_lora_phq8.py "${ARGS[@]}"
nvidia-smi --query-gpu=memory.used --format=csv,noheader || true
