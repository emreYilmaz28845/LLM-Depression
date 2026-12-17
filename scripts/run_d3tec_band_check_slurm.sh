#!/usr/bin/env bash
#SBATCH -J d3tec-band-phq8
#SBATCH -A etur92
#SBATCH -q acc_ehpc
#SBATCH -t 01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=80
#SBATCH --gres=gpu:4
# Todo #17: Single-node vLLM Qwen3.8-27B (BF16, greedy, enable_thinking=False) runner for
# phq8_items_v1 across D3TEC (pid 0-14 primary + all 27 sensitivity), Turkish (120, MN5-only),
# and Androids (116). Builds prompts on MN5 so Turkish transcripts never leave MN5.
set -uo pipefail

module purge
module load bsc/1.0

CODE=${CODE:?Set CODE (deployed repo dir)}
MODEL=${MODEL:-/gpfs/projects/etur92/ozu647717/models/Qwen3.8-27B}
SERVED_NAME=${SERVED_NAME:-qwen3.8-27b}
MODEL_LABEL=${MODEL_LABEL:-"Qwen3.8-27B (BF16, no thinking, greedy)"}
OUT_ROOT=${OUT_ROOT:?Set OUT_ROOT}
TP=${TP:-2}
MAX_LEN=${MAX_LEN:-32768}
GPU_UTIL=${GPU_UTIL:-0.90}
MAX_SEQS=${MAX_SEQS:-32}
WORKERS=${WORKERS:-16}
MAX_TOKENS=${MAX_TOKENS:-2048}
THINKING_KEY=${THINKING_KEY:-enable_thinking}
ARMS=${ARMS:-"d3tec_p0_14 d3tec_all27 turkish androids"}

D3TEC_MANIFEST=${D3TEC_MANIFEST:-/gpfs/projects/etur92/ozu647717/AudioLLM/LLM-Depression/outputs/manifests_harmonized/d3tec/d3tec_manifest.jsonl}
TURKISH_MANIFEST=${TURKISH_MANIFEST:-/gpfs/projects/etur92/ozu647717/AudioLLM/experiment_runtime/feat-qwen38-standalone-promptcontext-20260922/manifests/turkish/turkish_manifest.jsonl}
ANDROIDS_MANIFEST=${ANDROIDS_MANIFEST:-/gpfs/projects/etur92/ozu647717/AudioLLM/LLM-Depression/outputs/manifests_harmonized/androids/androids_interview_manifest.jsonl}
FOLDS_CSV=${FOLDS_CSV:-/gpfs/projects/etur92/ozu647717/AudioLLM/LLM-Depression/outputs/text_embedding_replication/study/fold_assignments.csv}
BUILD_PYTHON=${BUILD_PYTHON:-/gpfs/projects/etur92/ozu647717/venvs/qwen_mn5_rebuilt/bin/python}
VLLM_VENV=${VLLM_VENV:-/gpfs/projects/etur92/ozu659681/arc/venv_vllm}

source "$VLLM_VENV/bin/activate"

NODE_TMP="${TMPDIR:-/tmp}/vllm_${SLURM_JOB_ID:-x}"
mkdir -p "$NODE_TMP" "$OUT_ROOT/logs" "$OUT_ROOT/prompts"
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
log "job=$SLURM_JOB_ID node=$(hostname) model=$MODEL served=$SERVED_NAME tp=$TP arms=$ARMS out=$OUT_ROOT"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

manifest_for_arm() {
  case "$1" in
    d3tec_p0_14|d3tec_all27) echo "$D3TEC_MANIFEST" ;;
    turkish)                 echo "$TURKISH_MANIFEST" ;;
    androids)                echo "$ANDROIDS_MANIFEST" ;;
    *) echo "Unknown arm: $1" >&2; exit 4 ;;
  esac
}

# 1. Build all prompt files on MN5 before starting vLLM (fast, fail-closed on manifest hash)
for ARM in $ARMS; do
  MFILE=$(manifest_for_arm "$ARM")
  PFILE="$OUT_ROOT/prompts/prompts_${ARM}.jsonl"
  log "=== Building prompts for $ARM ==="
  "$BUILD_PYTHON" "$CODE/experiments/d3tec_band_check/run_phq8_items_vllm.py" build \
    --arm "$ARM" \
    --manifest "$MFILE" \
    --folds-csv "$FOLDS_CSV" \
    --out "$PFILE" || exit 5
done

# 2. Start vLLM server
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
  --host 127.0.0.1 --port 8000 > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT

T0=$(date +%s)
until curl -sf http://127.0.0.1:8000/health > /dev/null; do
  if ! kill -0 $SERVER_PID 2>/dev/null; then
    log "FAILED: vLLM server exited before healthy"
    tail -n 60 "$SERVER_LOG"
    exit 2
  fi
  if [ $(( $(date +%s) - T0 )) -gt 1200 ]; then
    log "FAILED: vLLM health timeout"
    tail -n 40 "$SERVER_LOG"
    exit 3
  fi
  sleep 10
done
log "server healthy after $(( $(date +%s) - T0 ))s"

# 3. Run inference + parse for each arm
FAIL=0
for ARM in $ARMS; do
  PFILE="$OUT_ROOT/prompts/prompts_${ARM}.jsonl"
  RUN_DIR="$OUT_ROOT/$ARM"
  RAW_DIR="$RUN_DIR/raw"
  mkdir -p "$RAW_DIR"
  log "=== Running $ARM ==="
  python "$CODE/experiments/kimi_v3/kimi_chat_client.py" \
    --prompts "$PFILE" \
    --raw-dir "$RAW_DIR" \
    --model "$SERVED_NAME" \
    --thinking-key "$THINKING_KEY" \
    --max-tokens "$MAX_TOKENS" \
    --workers "$WORKERS" || FAIL=1

  python "$CODE/experiments/d3tec_band_check/run_phq8_items_vllm.py" parse \
    --prompts "$PFILE" \
    --raw-dir "$RAW_DIR" \
    --out-dir "$RUN_DIR" \
    --folds-csv "$FOLDS_CSV" \
    --model-name "$MODEL_LABEL" || FAIL=1
done

log "ALL DONE in $(( $(date +%s) - T0 ))s (fail=$FAIL)"
exit "$FAIL"
