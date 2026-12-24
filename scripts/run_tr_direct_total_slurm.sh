#!/usr/bin/env bash
# Resumable Slurm script for Todo #44: Turkish direct PHQ-8 total score (zero-shot + many-shot seeds 0-2).
# Submit via mn5-submit (never raw sbatch).
set -euo pipefail

module purge
module load bsc/1.0

BASE=/gpfs/projects/etur92/ozu647717
PROJECT_ROOT="${PROJECT_ROOT:-$BASE/AudioLLM/LLM-Depression/deployments/todo44_tr_direct_total_20261224}"
RUNTIME_DIR="${RUNTIME_DIR:-$BASE/AudioLLM/experiment_runtime/todo44-tr-direct-total-20261224}"
MANIFEST="$BASE/AudioLLM/experiment_runtime/feat-qwen38-standalone-promptcontext-20260922/manifests/turkish/turkish_manifest.jsonl"
FOLDS_CSV="$BASE/AudioLLM/LLM-Depression/outputs/text_embedding_replication/study/fold_assignments.csv"
MODEL_DIR="$BASE/models/Qwen3.8-27B"
TIME_BUDGET_MIN="${TIME_BUDGET_MIN:-0}"

source "$BASE/venvs/gemma4_12b_tf5_14_1/bin/activate"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

cd "$PROJECT_ROOT"
mkdir -p "$RUNTIME_DIR/logs"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

START_EPOCH=$(date +%s)

is_complete() {
  local dir="$1"
  python3 - "$dir" <<'PY'
import json, pathlib, sys
m = pathlib.Path(sys.argv[1]) / "metrics.json"
if m.exists():
    d = json.loads(m.read_text())
    if d.get("complete") is True:
        sys.exit(0)
sys.exit(1)
PY
}

remaining_budget_min() {
  if [[ "$TIME_BUDGET_MIN" == "0" || -z "$TIME_BUDGET_MIN" ]]; then
    echo "0"
    return
  fi
  local now elapsed rem
  now=$(date +%s)
  elapsed=$(( (now - START_EPOCH) / 60 ))
  rem=$(( TIME_BUDGET_MIN - elapsed ))
  echo "$rem"
}

run_step() {
  local label="$1"
  local out_dir="$2"
  shift 2
  if is_complete "$out_dir"; then
    echo "=== SKIP (already complete): $label ==="
    return 0
  fi
  local rem
  rem=$(remaining_budget_min)
  if [[ "$TIME_BUDGET_MIN" != "0" && "$rem" -lt 8 ]]; then
    echo "=== STOP (remaining budget ${rem} min < 8 min) before: $label ==="
    exit 0
  fi
  echo "=== RUN: $label (budget=${rem} min) ==="
  python experiments/manyshot_qwen_explain/run_qwen_manyshot_explain.py \
    --dataset turkish --manifest "$MANIFEST" --model-dir "$MODEL_DIR" \
    --out-dir "$out_dir" --time-budget-min "$rem" "$@"
}

# 1. Zero-shot direct PHQ-8 total (120 Turkish subjects, deterministic)
run_step "zeroshot_phq8_total" "$RUNTIME_DIR/zeroshot_phq8_total" \
  --prompt zeroshot_phq8_total --check-determinism 1

# 2. Many-shot direct PHQ-8 total (5-fold CV, seeds 0, 1, 2 — mirrors English K=3)
run_step "manyshot_phq8_total seed 0" "$RUNTIME_DIR/manyshot_phq8_total/seed_0" \
  --protocol folds --folds-csv "$FOLDS_CSV" \
  --prompt manyshot_phq8_total --shot-seed 0 --check-determinism 1

run_step "manyshot_phq8_total seed 1" "$RUNTIME_DIR/manyshot_phq8_total/seed_1" \
  --protocol folds --folds-csv "$FOLDS_CSV" \
  --prompt manyshot_phq8_total --shot-seed 1

run_step "manyshot_phq8_total seed 2" "$RUNTIME_DIR/manyshot_phq8_total/seed_2" \
  --protocol folds --folds-csv "$FOLDS_CSV" \
  --prompt manyshot_phq8_total --shot-seed 2

echo "=== ALL STEPS CHECKED/DONE ==="
