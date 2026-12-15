#!/usr/bin/env bash
#SBATCH -J vllm-zs-2n
#SBATCH -A etur92
#SBATCH -q acc_ehpc
#SBATCH -t 02:00:00
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=80
#SBATCH --gres=gpu:4
#SBATCH --exclusive
# 2-node (8xH100) vLLM TP4 x PP2 zero-shot runner for Qwen3.5-122B-A10B (official BF16).
set -uo pipefail

module purge
module load bsc/1.0

export CODE=${CODE:?Set CODE (deployed repo dir)}
export MODEL=${MODEL:?Set MODEL (e.g. /gpfs/scratch/etur92/ozu647717/models/Qwen3.5-122B-A10B)}
export SERVED_NAME=${SERVED_NAME:-qwen3.5-122b-a10b}
export MODEL_LABEL=${MODEL_LABEL:-"Qwen3.5-122B-A10B (BF16, no thinking, greedy)"}
export OUT_ROOT=${OUT_ROOT:?Set OUT_ROOT}
export VLLM_VENV=${VLLM_VENV:-/gpfs/projects/etur92/ozu659681/arc/venv_vllm}
export IFNAME=${IFNAME:-ib0}
export MASTER_PORT=${MASTER_PORT:-29555}
export PP_PARTITION=${PP_PARTITION:-24,24}
export MAX_LEN=${MAX_LEN:-32768}
export MAX_SEQS=${MAX_SEQS:-32}
export GPU_UTIL=${GPU_UTIL:-0.90}
export WORKERS=${WORKERS:-16}
export MAX_TOKENS=${MAX_TOKENS:-2048}
export THINKING_KEY=${THINKING_KEY:-enable_thinking}
export SMOKE_LIMIT=${SMOKE_LIMIT:-0}
export DATASETS=${DATASETS:-"daic turkish"}
export CONDITIONS=${CONDITIONS:-"v3_decide v3_advisor zeroshot_phq8"}

PROMPT_BASE=${PROMPT_BASE:-/gpfs/projects/etur92/ozu647717/AudioLLM/experiment_runtime/daic-opus-rubric-20261205}
FOLDS_CSV=${FOLDS_CSV:-/gpfs/projects/etur92/ozu647717/AudioLLM/LLM-Depression/outputs/text_embedding_replication/study/fold_assignments.csv}

export SERVER_LOG_DIR="$OUT_ROOT/logs/server_${SLURM_JOB_ID}"
mkdir -p "$SERVER_LOG_DIR"
export MASTER_ADDR=$(ip -o -4 addr show "$IFNAME" | awk '{print $4}' | cut -d/ -f1 | head -1)
[ -n "$MASTER_ADDR" ] || { echo "FAILED: no IPv4 on $IFNAME"; exit 1; }

source "$VLLM_VENV/bin/activate"
export PYTHONPATH="$CODE${PYTHONPATH:+:$PYTHONPATH}"

log() { echo "$(date '+%F %T') $*"; }
log "job=$SLURM_JOB_ID nodes=$SLURM_JOB_NODELIST head=$MASTER_ADDR model=$MODEL pp=$PP_PARTITION smoke=$SMOKE_LIMIT"

srun --nodes="$SLURM_JOB_NUM_NODES" --ntasks-per-node=1 --gres=gpu:4 --cpus-per-task=80 --kill-on-bad-exit=1 \
  bash "$CODE/scripts/vllm_node_serve_2node.sh" &
SRUN_PID=$!
trap 'kill $SRUN_PID 2>/dev/null || true' EXIT

T0=$(date +%s)
until curl -sf http://127.0.0.1:8000/health > /dev/null; do
  if ! kill -0 $SRUN_PID 2>/dev/null; then
    log "FAILED: vLLM multi-node servers exited before healthy"
    tail -n 60 "$SERVER_LOG_DIR"/server_node*.log || true
    exit 2
  fi
  if [ $(( $(date +%s) - T0 )) -gt 2400 ]; then
    log "FAILED: vLLM health timeout"
    tail -n 40 "$SERVER_LOG_DIR"/server_node*.log || true
    exit 3
  fi
  sleep 15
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
      SMOKE_P="$RUN_DIR/prompts_smoke.jsonl"
      head -n "$SMOKE_LIMIT" "$PFILE" > "$SMOKE_P"
      python "$CODE/experiments/kimi_v3/kimi_v3_zeroshot.py" parse \
        --prompts "$SMOKE_P" --raw-dir "$RAW_DIR" --out-dir "$RUN_DIR" --model-name "$MODEL_LABEL" || FAIL=1
    fi
  done
done

log "ALL DONE in $(( $(date +%s) - T0 ))s (fail=$FAIL)"
exit "$FAIL"
