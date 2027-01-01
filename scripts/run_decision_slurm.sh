#!/usr/bin/env bash
#SBATCH -J decision
#SBATCH -A etur92
#SBATCH -q acc_ehpc
#SBATCH -t 02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:1
# Decision model on DAIC, one GPU (31B models: two, see backends.py). EXTRA_PYTHONPATH holds the released
# runtimes. STAGES runs in order and stops at the first failure:
#   smoke_lora (3 train + 3 dev, 1 epoch, no test) | zeroshot (189) | zeroshot_rev (options swapped) | lora (seed SEED) |
#   lora:N (seed N) |
#   adapter_check (BACKEND=qwen, ADAPTER: score the test split with a recorded LoRA adapter)
# A stage whose summary.json exists is skipped, so a resubmitted job continues. PROMPT: v3_decide | promptcontext_v1.
set -euo pipefail
module purge
CODE=${CODE:?}; MODEL=${MODEL:?}; PY=${PY:?}; MANIFEST=${MANIFEST:?}; MANIFEST_SHA256=${MANIFEST_SHA256:?}
OUT_ROOT=${OUT_ROOT:?}; STAGES=${STAGES:?}; COMMIT=${COMMIT:?}; REFERENCE=${REFERENCE:-}
SEED=${SEED:-1337}; PROMPT=${PROMPT:?}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export HF_HOME="${TMPDIR:-/tmp}/hf_${SLURM_JOB_ID:-x}" PYTHONNOUSERSITE=1 PYTHONPATH="${EXTRA_PYTHONPATH:+$EXTRA_PYTHONPATH:}$CODE"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
cd "$CODE"
common=(--model "$MODEL" --backend "${BACKEND:-nemotron}" --manifest "$MANIFEST" --manifest-sha256 "$MANIFEST_SHA256" --prompt "$PROMPT" --code-commit "$COMMIT")
for stage in $STAGES; do
  seed=$SEED; name=$stage
  case $stage in lora) name=lora_s$SEED ;; lora:*) seed=${stage#lora:}; name=lora_s$seed; stage=lora ;; esac
  if [ -s "$OUT_ROOT/$name/summary.json" ]; then echo "skip $name"; continue; fi
  echo "$(date '+%F %T') stage=$name"
  case $stage in
    smoke_lora) "$PY" -u -m experiments.decision_models.run_decision lora "${common[@]}" --seed "$seed" \
      --out "$OUT_ROOT/smoke_lora" --limit 3 --epochs 1 ;;
    zeroshot) "$PY" -u -m experiments.decision_models.run_decision zeroshot "${common[@]}" --seed "$seed" \
      --out "$OUT_ROOT/zeroshot" ${REFERENCE:+--reference "$REFERENCE"} ;;
    zeroshot_rev) "$PY" -u -m experiments.decision_models.run_decision zeroshot "${common[@]}" --seed "$seed" \
      --out "$OUT_ROOT/zeroshot_rev" --reverse-options ;;
    adapter_check) "$PY" -u -m experiments.decision_models.run_decision zeroshot "${common[@]}" --seed "$seed" \
      --out "$OUT_ROOT/adapter_check" --adapter "${ADAPTER:?}" ;;
    lora) "$PY" -u -m experiments.decision_models.run_decision lora "${common[@]}" --seed "$seed" \
      --out "$OUT_ROOT/$name" ;;
    *) echo "unknown stage $stage"; exit 2 ;;
  esac
done
echo "$(date '+%F %T') done"
