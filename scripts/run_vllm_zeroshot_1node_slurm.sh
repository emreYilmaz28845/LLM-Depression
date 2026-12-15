#!/usr/bin/env bash
#SBATCH -J vllm-zs-1n
#SBATCH -A etur92
#SBATCH -q acc_ehpc
#SBATCH -t 02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=80
#SBATCH --gres=gpu:4
# Single-node vLLM zero-shot runner for Todo #5 (Gemma 4 12B / Gemma 4 31B, official BF16).
# Serves the model once and runs all 3 zero-shot prompt suites (v3_decide, v3_advisor, zeroshot_phq8)
# on DAIC official test (47) and Turkish 5-fold (120), then parses metrics on MN5.
set -uo pipefail

module purge
module load bsc/1.0

CODE=${CODE:?Set CODE (deployed repo dir)}
MODEL=${MODEL:?Set MODEL (local MN5 model dir)}
SERVED_NAME=${SERVED_NAME:?Set SERVED_NAME (e.g. gemma-4-12b-it)}
MODEL_LABEL=${MODEL_LABEL:-"$SERVED_NAME (BF16, no thinking, greedy)"}
OUT_ROOT=${OUT_ROOT:?Set OUT_ROOT (e.g. .../weak_models_phq8/gemma-4-12b-it)}
TP=${TP:-2}
MAX_LEN=${MAX_LEN:-32768}
GPU_UTIL=${GPU_UTIL:-0.90}
MAX_SEQS=${MAX_SEQS:-32}
WORKERS=${WORKERS:-16}
MAX_TOKENS=${MAX_TOKENS:-2048}
THINKING_KEY=${THINKING_KEY:-enable_thinking}
SMOKE_LIMIT=${SMOKE_LIMIT:-0}
DATASETS=${DATASETS:-"daic turkish"}
CONDITIONS=${CONDITIONS:-"v3_decide v3_advisor zeroshot_phq8"}

PROMPT_BASE=${PROMPT_BASE:-/gpfs/projects/etur92/ozu647717/AudioLLM/experiment_runtime/daic-opus-rubric-20261205}
FOLDS_CSV=${FOLDS_CSV:-/gpfs/projects/etur92/ozu647717/AudioLLM/LLM-Depression/outputs/text_embedding_replication/study/fold_assignments.csv}
VLLM_VENV=${VLLM_VENV:-/gpfs/projects/etur92/ozu659681/arc/venv_vllm}

source "$VLLM_VENV/bin/activate"

NODE_TMP="${TMPDIR:-/tmp}/vllm_${SLURM_JOB_ID:-x}"
mkdir -p "$NODE_TMP" "$OUT_ROOT/logs"
export HF_HOME="$NODE_TMP/hf_home"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_CACHE_ROOT="$NODE_TMP/vllm_cache"
export TRITON_CACHE_DIR="$NODE_TMP/triton"
export TORCHINDUCTOR_CACHE_DIR="$NODE_TMP/inductor"
export XDG_CACHE_HOME="$NODE_TMP/xdg"
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONPATH="$CODE${PYTHONPATH:+:$PYTHONPATH}"

log() { echo "$(date '+%F %T') $*"; }
log "job=$SLURM_JOB_ID node=$(hostname) model=$MODEL served=$SERVED_NAME tp=$TP smoke=$SMOKE_LIMIT out=$OUT_ROOT"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

EXTRA=()
if [ -n "${EXTRA_VLLM_ARGS:-}" ]; then
  # shellcheck disable=SC2206
  EXTRA+=(${EXTRA_VLLM_ARGS})
fi

SERVER_LOG="$OUT_ROOT/logs/server_${SLURM_JOB_ID}.log"
vllm serve "$MODEL" \
  --served-model-name "$SERVED_NAME" \
  --tensor-parallel-size "$TP" \
  --dtype bfloat16 \
  --language-model-only \
  --max-model-len "$MAX_LEN" \
  --max-num-seqs "$MAX_SEQS" \
  --gpu-memory-utilization "$GPU_UTIL" \
  --enforce-eager \
  --trust-remote-code \
  --host 127.0.0.1 --port 8000 \
  "${EXTRA[@]}" > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT

T0=$(date +%s)
until curl -sf http://127.0.0.1:8000/health > /dev/null; do
  if ! kill -0 $SERVER_PID 2>/dev/null; then
    log "FAILED: vLLM server exited before healthy"
    tail -n 60 "$SERVER_LOG"
    exit 2
  fi
  if [ $(( $(date +%s) - T0 )) -gt 1800 ]; then
    log "FAILED: vLLM health timeout"
    tail -n 40 "$SERVER_LOG"
    exit 3
  fi
  sleep 10
done
log "server healthy after $(( $(date +%s) - T0 ))s"

prompt_dir_for() {
  case "$1" in
    v3_decide)     echo "$PROMPT_BASE/kimi_v3_decide" ;;
    v3_advisor)    echo "$PROMPT_BASE/kimi_v3_zeroshot" ;;
    zeroshot_phq8) echo "$PROMPT_BASE/kimi_phq8_zeroshot" ;;
    *) echo "Unknown condition: $1" >&2; exit 4 ;;
  esac
}

FAIL=0
for COND in $CONDITIONS; do
  PDIR=$(prompt_dir_for "$COND")
  for DS in $DATASETS; do
    PFILE="$PDIR/prompts_${DS}.jsonl"
    RUN_DIR="$OUT_ROOT/$COND/$DS"
    RAW_DIR="$RUN_DIR/raw"
    mkdir -p "$RAW_DIR"
    log "=== Running $COND / $DS (limit=$SMOKE_LIMIT) ==="
    python "$CODE/experiments/kimi_v3/kimi_chat_client.py" \
      --prompts "$PFILE" \
      --raw-dir "$RAW_DIR" \
      --model "$SERVED_NAME" \
      --thinking-key "$THINKING_KEY" \
      --max-tokens "$MAX_TOKENS" \
      --workers "$WORKERS" \
      --limit "$SMOKE_LIMIT" || FAIL=1

    if [ "$SMOKE_LIMIT" = "0" ]; then
      PARSE_ARGS=(parse --prompts "$PFILE" --raw-dir "$RAW_DIR" --out-dir "$RUN_DIR" --model-name "$MODEL_LABEL")
      if [ "$DS" = "turkish" ]; then
        PARSE_ARGS+=(--folds-csv "$FOLDS_CSV")
      fi
      python "$CODE/experiments/kimi_v3/kimi_v3_zeroshot.py" "${PARSE_ARGS[@]}" || FAIL=1
    else
      # Parse smoke subset using a temporary truncated prompts file
      SMOKE_P="$RUN_DIR/prompts_smoke.jsonl"
      head -n "$SMOKE_LIMIT" "$PFILE" > "$SMOKE_P"
      python "$CODE/experiments/kimi_v3/kimi_v3_zeroshot.py" parse \
        --prompts "$SMOKE_P" --raw-dir "$RAW_DIR" --out-dir "$RUN_DIR" --model-name "$MODEL_LABEL" || FAIL=1
    fi
  done
done

log "ALL DONE in $(( $(date +%s) - T0 ))s (fail=$FAIL)"
exit "$FAIL"
