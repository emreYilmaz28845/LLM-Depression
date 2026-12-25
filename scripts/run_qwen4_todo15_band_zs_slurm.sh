#!/usr/bin/env bash
#SBATCH -A etur92
#SBATCH -q acc_ehpc
#SBATCH -p acc
#SBATCH -t 01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --gres=gpu:2
# Todo #15: Qwen4-35B-A3B (BF16) DAIC own reject band + zero-shot PHQ-8 via vLLM Singularity.
# Runs three resumable phases on a single vLLM server (2x H100, TP=2, prefix caching):
#   1. manyshot_phq8 5-fold CV on DAIC train+dev (n=142, seed 0)
#   2. zeroshot_phq8 on DAIC train+dev (n=142)
#   3. zeroshot_phq8 on DAIC official test (n=47)
set -uo pipefail

module purge
module load bsc/1.0
module load singularity/3.11.5 >/dev/null 2>&1 || true

CODE="${CODE:?Set CODE (deployed repo root on MN5)}"
OUT_BASE="${OUT_BASE:?Set OUT_BASE (unique remote output dir)}"
SIF="${SIF:-/gpfs/scratch/etur92/ozu647717/containers/vllm_qwen4_cu132.sif}"
MODEL="${MODEL:-/gpfs/scratch/etur92/ozu647717/models/Qwen4-35B-A3B}"
MANIFEST="${MANIFEST:-/gpfs/projects/etur92/ozu647717/AudioLLM/experiment_runtime/feat-qwen38-standalone-promptcontext-20260922/manifests/daic/daic_manifest.jsonl}"
FOLDS_CSV="${FOLDS_CSV:-$CODE/experiments/manyshot_qwen_explain/daic_traindev142_cv5_seed100_folds.csv}"
SERVED_NAME="${SERVED_NAME:-qwen4-35b-a3b}"
TP="${TP:-2}"
MAX_LEN="${MAX_LEN:-262144}"
GPU_UTIL="${GPU_UTIL:-0.90}"
MAX_SEQS="${MAX_SEQS:-8}"
WORKERS="${WORKERS:-8}"
TIME_BUDGET_MIN="${TIME_BUDGET_MIN:-52}"

[ -f "$SIF" ] || { echo "FAILED: missing $SIF" >&2; exit 1; }
[ -d "$MODEL" ] || { echo "FAILED: missing $MODEL" >&2; exit 1; }
[ -f "$MANIFEST" ] || { echo "FAILED: missing $MANIFEST" >&2; exit 1; }
[ -f "$FOLDS_CSV" ] || { echo "FAILED: missing $FOLDS_CSV" >&2; exit 1; }

NODE_TMP="${TMPDIR:-/tmp}/qwen4_todo15_${SLURM_JOB_ID:-x}"
LOG_DIR="$OUT_BASE/logs"
mkdir -p "$NODE_TMP" "$LOG_DIR"

export SINGULARITYENV_HF_HOME="$NODE_TMP/hf_home"
export SINGULARITYENV_HF_HUB_OFFLINE=1
export SINGULARITYENV_TRANSFORMERS_OFFLINE=1
export SINGULARITYENV_TRITON_CACHE_DIR="$NODE_TMP/triton"
export SINGULARITYENV_VLLM_CACHE_ROOT="$NODE_TMP/vllm_cache"
export SINGULARITYENV_TORCHINDUCTOR_CACHE_DIR="$NODE_TMP/inductor"
export SINGULARITYENV_XDG_CACHE_HOME="$NODE_TMP/xdg"
export SINGULARITYENV_VLLM_NO_USAGE_STATS=1
export SINGULARITYENV_DO_NOT_TRACK=1
export SINGULARITYENV_PYTHONNOUSERSITE=1
export SINGULARITYENV_PYTHONDONTWRITEBYTECODE=1
export SINGULARITYENV_TOKENIZERS_PARALLELISM=false
export SINGULARITYENV_PYTHONPATH="$CODE"

qexec() {
  singularity exec --nv --cleanenv \
    -B /gpfs/projects -B /gpfs/scratch -B "$NODE_TMP" -B /tmp \
    "$SIF" "$@"
}

log() { echo "$(date -u '+%FT%TZ') $*"; }
log "job=$SLURM_JOB_ID node=$(hostname) qos=$SLURM_JOB_QOS tp=$TP max_len=$MAX_LEN out=$OUT_BASE"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
free -h

SERVER_LOG="$LOG_DIR/vllm_server_${SLURM_JOB_ID}.log"
qexec vllm serve "$MODEL" \
  --served-model-name "$SERVED_NAME" \
  --tensor-parallel-size "$TP" \
  --dtype bfloat16 \
  --language-model-only \
  --max-model-len "$MAX_LEN" \
  --max-num-seqs "$MAX_SEQS" \
  --gpu-memory-utilization "$GPU_UTIL" \
  --enable-prefix-caching \
  --generation-config vllm \
  --trust-remote-code \
  --host 127.0.0.1 --port 8000 > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT

T0=$(date +%s)
until curl -sf http://127.0.0.1:8000/health > /dev/null; do
  if ! kill -0 $SERVER_PID 2>/dev/null; then
    log "FAILED: vLLM server exited before healthy"
    tail -n 80 "$SERVER_LOG"
    exit 2
  fi
  if [ $(( $(date +%s) - T0 )) -gt 1200 ]; then
    log "FAILED: vLLM health timeout (1200s)"
    tail -n 60 "$SERVER_LOG"
    exit 3
  fi
  sleep 10
done
log "vLLM server healthy after $(( $(date +%s) - T0 ))s"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader

run_phase() {
  local name="$1"; shift
  log "=== PHASE $name START ==="
  qexec python3 "$CODE/experiments/manyshot_qwen_explain/run_qwen4_vllm_manyshot.py" \
    --manifest "$MANIFEST" \
    --model-dir "$MODEL" \
    --served-model "$SERVED_NAME" \
    --workers "$WORKERS" \
    --time-budget-min "$TIME_BUDGET_MIN" \
    "$@"
  local rc=$?
  log "=== PHASE $name EXIT rc=$rc elapsed=$(( $(date +%s) - T0 ))s ==="
  return $rc
}

run_phase "1_manyshot_phq8_traindev142_cv5" \
  --prompt manyshot_phq8 \
  --protocol traindev-folds \
  --folds-csv "$FOLDS_CSV" \
  --seeds 0 \
  --out-base "$OUT_BASE/manyshot_phq8_traindev142_cv5" || exit $?

run_phase "2_zeroshot_phq8_traindev142" \
  --prompt zeroshot_phq8 \
  --protocol default \
  --targets traindev \
  --seeds 0 \
  --out-base "$OUT_BASE/zeroshot_phq8_traindev142" || exit $?

run_phase "3_zeroshot_phq8_test47" \
  --prompt zeroshot_phq8 \
  --protocol default \
  --targets test \
  --seeds 0 \
  --out-base "$OUT_BASE/zeroshot_phq8_test47" || exit $?

log "ALL 3 PHASES COMPLETED total=$(( $(date +%s) - T0 ))s"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader || true
exit 0
