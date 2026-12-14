#!/usr/bin/env bash
# Repo-managed Kimi K3.1 Pro vLLM node server (TP4 inside a node, PP across nodes).
# Fixes the 65536-token context cap that blocked many-shot prompts (DAIC 142-shot = 248.7k tok,
# Turkish 5-fold = 218.3k tok; Kimi K3.1 Pro native max_position_embeddings = 1,048,576) and adds
# configurable prefix caching (PREFIX_CACHE=1 -> vLLM mamba_cache_mode=align for KDA + Sparse MLA).
set -uo pipefail
: "${KR:?}" "${MODEL:?}" "${PP_PARTITION:?}" "${MASTER_ADDR:?}" "${SERVER_LOG_DIR:?}"
RANK=${SLURM_NODEID:?}
NNODES=${SLURM_JOB_NUM_NODES:?}
source "$KR/scripts/kimi_k31_container_env.sh"
IFS=, read -r -a PARTS <<< "$PP_PARTITION"
[ "${#PARTS[@]}" = "$NNODES" ] || { echo "FAILED: partition $PP_PARTITION vs $NNODES nodes" >&2; exit 1; }
LO=0; for ((i = 0; i < RANK; i++)); do LO=$((LO + PARTS[i])); done; HI=$((LO + PARTS[RANK]))
VIEW=/tmp/kimi_view_${SLURM_JOB_ID}
rm -rf "$VIEW"
kexec python3 "$KR/scripts/kimi_k31_make_view.py" --model-dir "$MODEL" --out "$VIEW" --layers "$LO:$HI" \
  > "$SERVER_LOG_DIR/view_node$RANK.json" || exit 1
EXTRA=(--runner generate --reasoning-parser kimi_k3)
[ "$RANK" != 0 ] && EXTRA+=(--headless)
if [ "${PREFIX_CACHE:-0}" = "1" ]; then
  EXTRA+=(--enable-prefix-caching)
  [ -n "${MAMBA_BLOCK_SIZE:-}" ] && EXTRA+=(--mamba-block-size "$MAMBA_BLOCK_SIZE")
else
  EXTRA+=(--no-enable-prefix-caching)
fi
if [ -n "${EXTRA_VLLM_ARGS:-}" ]; then
  # shellcheck disable=SC2206
  EXTRA+=(${EXTRA_VLLM_ARGS})
fi
export SINGULARITYENV_VLLM_WORKER_MULTIPROC_METHOD=spawn SINGULARITYENV_HUMMING_CACHE_BASE="$KIMI_NODE_TMP/humming" SINGULARITYENV_PYTHONPATH="$KR/pyhooks"
export SINGULARITYENV_VLLM_PP_LAYER_PARTITION="$PP_PARTITION"
export SINGULARITYENV_NCCL_SOCKET_IFNAME="${KIMI_IFNAME:-ib0}" SINGULARITYENV_GLOO_SOCKET_IFNAME="${KIMI_IFNAME:-ib0}"
export SINGULARITYENV_VLLM_ENGINE_READY_TIMEOUT_S=5400
# MN5 compute nodes have no route to 8.8.8.8, so vLLM cannot find its own IP: give it the IB address.
HOST_IP=$(ip -o -4 addr show "${KIMI_IFNAME:-ib0}" | awk '{print $4}' | cut -d/ -f1 | head -1)
[ -n "$HOST_IP" ] || { echo "FAILED: no IPv4 on ${KIMI_IFNAME:-ib0}" >&2; exit 1; }
export SINGULARITYENV_VLLM_HOST_IP="$HOST_IP"
echo "node $RANK $(hostname) layers $LO:$HI view $VIEW max_len=${MAX_LEN:-65536} prefix_cache=${PREFIX_CACHE:-0}"
exec singularity exec --nv --cleanenv -B /gpfs/projects -B /gpfs/scratch -B "$KIMI_NODE_TMP" -B /tmp "$SIF" \
  vllm serve "$VIEW" --served-model-name kimi-k31-pro --trust-remote-code \
  --tensor-parallel-size 4 --pipeline-parallel-size "$NNODES" \
  --nnodes "$NNODES" --node-rank "$RANK" --master-addr "$MASTER_ADDR" --master-port "${MASTER_PORT:-29555}" \
  --language-model-only --max-model-len "${MAX_LEN:-65536}" --max-num-seqs "${MAX_SEQS:-8}" \
  --max-num-batched-tokens "${MAX_BATCHED_TOKENS:-8192}" --enforce-eager \
  --gpu-memory-utilization "${GPU_UTIL:-0.92}" \
  --host 127.0.0.1 --port 8000 "${EXTRA[@]}" > "$SERVER_LOG_DIR/server_node$RANK.log" 2>&1
