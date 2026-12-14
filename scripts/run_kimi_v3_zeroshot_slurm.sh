#!/usr/bin/env bash
#SBATCH -J kimi-v3-zs
#SBATCH -A etur92
#SBATCH -q acc_ehpc
#SBATCH -t 02:00:00
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=80
#SBATCH --gres=gpu:4
#SBATCH --exclusive
#SBATCH -o /gpfs/projects/etur92/ozu647717/AudioLLM/kimi_rubric/logs/kimi_v3_%j.out
#SBATCH -e /gpfs/projects/etur92/ozu647717/AudioLLM/kimi_rubric/logs/kimi_v3_%j.err
# Kimi K3.1 Pro with the Qwen v3 zero-shot prompt (user-approved 2026-12-13): DAIC official test 47 + Turkish 120.
# Same server setup as kimi_rubric/scripts/run_kimi_rubric_yesno.sh (8 nodes, TP4 x PP8); the client is
# experiments/kimi_v3/kimi_chat_client.py from the deployment (CODE). No thinking, greedy.
set -uo pipefail
export KR=/gpfs/projects/etur92/ozu647717/AudioLLM/kimi_rubric
CODE=${CODE:?Set CODE (deployment code dir)}
RUN=${RUN:?Set RUN (dir with prompts_daic.jsonl, prompts_turkish.jsonl; raw answers go to RUN/raw)}
export MODEL=${MODEL:-/gpfs/projects/etur92/ozu659681/arc/models/kimi-k3.1-pro}
export PP_PARTITION=${PP_PARTITION:-12,12,12,12,12,11,11,11}
export KIMI_IFNAME=${KIMI_IFNAME:-ib0} KIMI_WORK=$KR MASTER_PORT=29555
export MAX_SEQS=${MAX_SEQS:-32}  # kimi_node_serve_gen.sh default is 8 (one rubric prompt per fold); 167 short jobs here
export SERVER_LOG_DIR=$KR/logs/server_${SLURM_JOB_ID}
mkdir -p "$SERVER_LOG_DIR" "$RUN/raw"
export MASTER_ADDR=$(ip -o -4 addr show "$KIMI_IFNAME" | awk '{print $4}' | cut -d/ -f1 | head -1)
[ -n "$MASTER_ADDR" ] || { echo "FAILED: no IPv4 on $KIMI_IFNAME"; exit 1; }
source "$KR/scripts/kimi_k31_container_env.sh"
log() { echo "$(date '+%F %T') $*"; }
log "job=$SLURM_JOB_ID nodes=$SLURM_JOB_NODELIST head=$MASTER_ADDR partition=$PP_PARTITION run=$RUN"
( while true; do nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader >> "$SERVER_LOG_DIR/gpu_head.log"; sleep 60; done ) &
GPULOG_PID=$!
srun --nodes="$SLURM_JOB_NUM_NODES" --ntasks-per-node=1 --gres=gpu:4 --cpus-per-task=80 --kill-on-bad-exit=1 \
  bash "$KR/scripts/kimi_node_serve_gen.sh" &
SRUN_PID=$!
trap 'kill $GPULOG_PID 2>/dev/null; kill $SRUN_PID 2>/dev/null' EXIT
T0=$(date +%s)
until curl -sf http://127.0.0.1:8000/health > /dev/null; do
  kill -0 $SRUN_PID 2>/dev/null || { log "FAILED: servers exited before healthy"; grep -h -E "Error|Traceback" "$SERVER_LOG_DIR"/server_node*.log | cut -c1-300 | tail -20; exit 2; }
  [ $(( $(date +%s) - T0 )) -gt 3600 ] && { log "FAILED: health timeout"; exit 3; }
  sleep 15
done
log "server healthy after $(( $(date +%s) - T0 )) s"
REMAIN=$(( 7200 - ($(date +%s) - T0) - 600 ))
PROMPT_FILES=(${PROMPTS:-"$RUN/prompts_daic.jsonl" "$RUN/prompts_turkish.jsonl"})
kexec python3 "$CODE/experiments/kimi_v3/kimi_chat_client.py" --prompts "${PROMPT_FILES[@]}" \
  --raw-dir "$RUN/raw" --max-tokens "${MAX_TOKENS:-2048}" --workers "${WORKERS:-32}" --timeout "$REMAIN"
log "client rc=$? total $(( $(date +%s) - T0 )) s"
exit 0
