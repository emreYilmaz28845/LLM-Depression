#!/usr/bin/env bash
# Per-node vLLM launcher for 2-node TP4 x PP2 inference (e.g. Qwen3.5-122B-A10B BF16).
set -uo pipefail
: "${MODEL:?}" "${SERVED_NAME:?}" "${MASTER_ADDR:?}" "${SERVER_LOG_DIR:?}" "${VLLM_VENV:?}"

module purge
module load bsc/1.0
source "$VLLM_VENV/bin/activate"

RANK=${SLURM_NODEID:?}
NNODES=${SLURM_JOB_NUM_NODES:?}

NODE_TMP="${TMPDIR:-/tmp}/vllm_${SLURM_JOB_ID:-x}_n${RANK}"
mkdir -p "$NODE_TMP" "$SERVER_LOG_DIR"
export HF_HOME="$NODE_TMP/hf_home"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_CACHE_ROOT="$NODE_TMP/vllm_cache"
export TRITON_CACHE_DIR="$NODE_TMP/triton"
export TORCHINDUCTOR_CACHE_DIR="$NODE_TMP/inductor"
export XDG_CACHE_HOME="$NODE_TMP/xdg"
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export NCCL_SOCKET_IFNAME="${IFNAME:-ib0}"
export GLOO_SOCKET_IFNAME="${IFNAME:-ib0}"
export VLLM_ENGINE_READY_TIMEOUT_S=3600
if [ -n "${PP_PARTITION:-}" ]; then
  export VLLM_PP_LAYER_PARTITION="$PP_PARTITION"
fi

HOST_IP=$(ip -o -4 addr show "${IFNAME:-ib0}" | awk '{print $4}' | cut -d/ -f1 | head -1)
[ -n "$HOST_IP" ] || { echo "FAILED: no IPv4 on ${IFNAME:-ib0}" >&2; exit 1; }
export VLLM_HOST_IP="$HOST_IP"

EXTRA=()
[ "$RANK" != "0" ] && EXTRA+=(--headless)
if [ -n "${EXTRA_VLLM_ARGS:-}" ]; then
  # shellcheck disable=SC2206
  EXTRA+=(${EXTRA_VLLM_ARGS})
fi

echo "node $RANK $(hostname) ip=$HOST_IP master=$MASTER_ADDR nnodes=$NNODES pp_partition=${PP_PARTITION:-auto}"
exec vllm serve "$MODEL" \
  --served-model-name "$SERVED_NAME" \
  --tensor-parallel-size 4 \
  --pipeline-parallel-size "$NNODES" \
  --nnodes "$NNODES" --node-rank "$RANK" \
  --master-addr "$MASTER_ADDR" --master-port "${MASTER_PORT:-29555}" \
  --dtype bfloat16 \
  --language-model-only \
  --max-model-len "${MAX_LEN:-32768}" \
  --max-num-seqs "${MAX_SEQS:-32}" \
  --gpu-memory-utilization "${GPU_UTIL:-0.90}" \
  --enforce-eager \
  --trust-remote-code \
  --host 127.0.0.1 --port 8000 \
  "${EXTRA[@]}" > "$SERVER_LOG_DIR/server_node${RANK}.log" 2>&1
