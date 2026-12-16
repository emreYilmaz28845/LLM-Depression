#!/usr/bin/env bash
#SBATCH -J phq8-topic-cov
#SBATCH -A etur92
#SBATCH -q acc_ehpc
#SBATCH -t 01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=80
#SBATCH --gres=gpu:4
# Single-node vLLM runner for Todo #19: PHQ-8 topic-coverage audit on DAIC-WOZ (all 189 participant-only transcripts).
# Serves Gemma 4 31B (BF16, greedy, enable_thinking=False), queries all 189 transcripts, and parses into responses.jsonl.
set -uo pipefail

module purge
module load bsc/1.0

CODE=${CODE:?Set CODE (deployed repo dir)}
MODEL=${MODEL:-/gpfs/scratch/etur92/ozu647717/models/gemma-4-31B-it}
SERVED_NAME=${SERVED_NAME:-gemma-4-31b-it}
MODEL_LABEL=${MODEL_LABEL:-"Gemma 4 31B (BF16, no thinking, greedy)"}
MANIFEST=${MANIFEST:-/gpfs/projects/etur92/ozu647717/AudioLLM/experiment_runtime/feat-qwen38-standalone-promptcontext-20260922/manifests/daic/daic_manifest.jsonl}
OUT_ROOT=${OUT_ROOT:?Set OUT_ROOT (e.g. .../phq8_topic_coverage/gemma-4-31b-it)}
TP=${TP:-2}
MAX_LEN=${MAX_LEN:-32768}
GPU_UTIL=${GPU_UTIL:-0.90}
MAX_SEQS=${MAX_SEQS:-32}
WORKERS=${WORKERS:-16}
MAX_TOKENS=${MAX_TOKENS:-1024}
THINKING_KEY=${THINKING_KEY:-enable_thinking}
SPLIT=${SPLIT:-all}
SMOKE_LIMIT=${SMOKE_LIMIT:-0}

VLLM_VENV=${VLLM_VENV:-/gpfs/projects/etur92/ozu659681/arc/venv_vllm}
source "$VLLM_VENV/bin/activate"

NODE_TMP="${TMPDIR:-/tmp}/vllm_${SLURM_JOB_ID:-x}"
mkdir -p "$NODE_TMP" "$OUT_ROOT/logs" "$OUT_ROOT/raw"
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
log "job=$SLURM_JOB_ID node=$(hostname) model=$MODEL served=$SERVED_NAME tp=$TP split=$SPLIT smoke=$SMOKE_LIMIT out=$OUT_ROOT"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

PFILE="$OUT_ROOT/prompts_daic_${SPLIT}.jsonl"
log "Building prompts from $MANIFEST -> $PFILE"
python "$CODE/experiments/kimi_v3/phq8_topic_coverage.py" build \
  --manifest "$MANIFEST" \
  --split "$SPLIT" \
  --out "$PFILE" || exit 1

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
  if [ $(( $(date +%s) - T0 )) -gt 1800 ]; then
    log "FAILED: vLLM health timeout"
    tail -n 40 "$SERVER_LOG"
    exit 3
  fi
  sleep 10
done
log "server healthy after $(( $(date +%s) - T0 ))s"

FAIL=0
python "$CODE/experiments/kimi_v3/kimi_chat_client.py" \
  --prompts "$PFILE" \
  --raw-dir "$OUT_ROOT/raw" \
  --model "$SERVED_NAME" \
  --thinking-key "$THINKING_KEY" \
  --max-tokens "$MAX_TOKENS" \
  --workers "$WORKERS" \
  --limit "$SMOKE_LIMIT" || FAIL=1

if [ "$SMOKE_LIMIT" = "0" ]; then
  python "$CODE/experiments/kimi_v3/phq8_topic_coverage.py" parse \
    --prompts "$PFILE" \
    --raw-dir "$OUT_ROOT/raw" \
    --out-dir "$OUT_ROOT" \
    --model-name "$MODEL_LABEL" || FAIL=1
else
  SMOKE_P="$OUT_ROOT/prompts_smoke.jsonl"
  head -n "$SMOKE_LIMIT" "$PFILE" > "$SMOKE_P"
  python "$CODE/experiments/kimi_v3/phq8_topic_coverage.py" parse \
    --prompts "$SMOKE_P" \
    --raw-dir "$OUT_ROOT/raw" \
    --out-dir "$OUT_ROOT" \
    --model-name "$MODEL_LABEL" || FAIL=1
fi

log "ALL DONE in $(( $(date +%s) - T0 ))s (fail=$FAIL)"
exit "$FAIL"
