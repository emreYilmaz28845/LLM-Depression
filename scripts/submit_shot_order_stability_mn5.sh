#!/usr/bin/env bash
# Submit Phase 1 K=5 shot-order stability runs (Todo #34) on MN5 using existing
# scripts/run_qwen_manyshot_explain_slurm.sh (flags only; zero edits to run_qwen_manyshot_explain.py).
#
# Defaults submit only the missing seeds to complete K=5 (--shot-seed 0..4):
#   - DAIC official test (n=47, 142 shots): seeds 2, 3, 4 (seeds 0 & 1 already exist locally)
#   - Turkish 5-fold CV (n=120, fold_assignments.csv): seeds 1, 2, 3, 4 (seed 0 already exists locally)
#
# Usage:
#   bash scripts/submit_shot_order_stability_mn5.sh --dry-run
#   bash scripts/submit_shot_order_stability_mn5.sh --project-root /gpfs/.../code --dataset all
set -euo pipefail

BASE="/gpfs/projects/etur92/ozu647717"
RUNTIME_BASE="$BASE/AudioLLM/experiment_runtime"
PROJECT_ROOT="${PROJECT_ROOT:-$BASE/AudioLLM/LLM-Depression}"
OUT_BASE="$RUNTIME_BASE/manyshot_explainability/shot_order_stability/runs"
LOGS_DIR="$RUNTIME_BASE/manyshot_explainability/shot_order_stability/logs"
DAIC_MANIFEST="$RUNTIME_BASE/feat-qwen38-standalone-promptcontext-20260922/manifests/daic/daic_manifest.jsonl"
TURKISH_MANIFEST="$RUNTIME_BASE/feat-qwen38-standalone-promptcontext-20260922/manifests/turkish/turkish_manifest.jsonl"
FOLDS_CSV="$BASE/AudioLLM/LLM-Depression/outputs/text_embedding_replication/study/fold_assignments.csv"
SLURM_SCRIPT="scripts/run_qwen_manyshot_explain_slurm.sh"

DATASET="all"
DAIC_SEEDS="2 3 4"
TURKISH_SEEDS="1 2 3 4"
QUEUE="acc_ehpc"
DAIC_WALLTIME="02:00:00"
TURKISH_WALLTIME="03:00:00"
TIME_BUDGET_MIN=""
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: submit_shot_order_stability_mn5.sh [options]
  --dry-run                   Print sbatch commands and cost estimate without submitting
  --dataset daic|turkish|all  Dataset subset to submit (default: all)
  --daic-seeds "2 3 4"        Space-separated DAIC shot seeds (default: "2 3 4")
  --turkish-seeds "1 2 3 4"   Space-separated Turkish shot seeds (default: "1 2 3 4")
  --queue acc_ehpc|acc_debug  Slurm QoS queue (default: acc_ehpc)
  --project-root PATH         Deployed code root on MN5
  --out-base PATH             Remote output base directory
  --logs-dir PATH             Remote Slurm log directory
  --daic-manifest PATH        Remote DAIC reference manifest path
  --turkish-manifest PATH     Remote Turkish reference manifest path
  --folds-csv PATH            Remote canonical fold_assignments.csv path
  --time-budget-min MIN       Optional --time-budget-min forwarded to runner (e.g. 105 for acc_debug)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --dataset) DATASET="$2"; shift 2 ;;
    --daic-seeds) DAIC_SEEDS="$2"; shift 2 ;;
    --turkish-seeds) TURKISH_SEEDS="$2"; shift 2 ;;
    --queue) QUEUE="$2"; shift 2 ;;
    --project-root) PROJECT_ROOT="$2"; shift 2 ;;
    --out-base) OUT_BASE="$2"; shift 2 ;;
    --logs-dir) LOGS_DIR="$2"; shift 2 ;;
    --daic-manifest) DAIC_MANIFEST="$2"; shift 2 ;;
    --turkish-manifest) TURKISH_MANIFEST="$2"; shift 2 ;;
    --folds-csv) FOLDS_CSV="$2"; shift 2 ;;
    --time-budget-min) TIME_BUDGET_MIN="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "$DATASET" in
  daic|turkish|all) ;;
  *) echo "Invalid --dataset: $DATASET (expected daic|turkish|all)" >&2; exit 2 ;;
esac

if [[ "$QUEUE" == "acc_debug" ]]; then
  DAIC_WALLTIME="02:00:00"
  TURKISH_WALLTIME="02:00:00"
  if [[ -z "$TIME_BUDGET_MIN" ]]; then
    TIME_BUDGET_MIN="105"
  fi
fi

submit_one() {
  local ds="$1"
  local seed="$2"
  local manifest="$3"
  local walltime="$4"
  local extra_args="$5"
  local job_name="ms34-${ds}-s${seed}"
  local out_dir="${OUT_BASE}/${ds}/seed_${seed}"

  if [[ -n "$TIME_BUDGET_MIN" ]]; then
    extra_args="${extra_args} --time-budget-min ${TIME_BUDGET_MIN}"
  fi

  local export_spec="ALL,PROJECT_ROOT=${PROJECT_ROOT},DATASET=${ds},MANIFEST=${manifest},OUT_DIR=${out_dir},EXTRA_ARGS=${extra_args}"
  local -a cmd=(
    sbatch
    -J "$job_name"
    -q "$QUEUE"
    -t "$walltime"
    -o "${LOGS_DIR}/${job_name}-%j.out"
    -e "${LOGS_DIR}/${job_name}-%j.err"
    "--export=${export_spec}"
    "${PROJECT_ROOT}/${SLURM_SCRIPT}"
  )

  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '[DRY-RUN] '
    printf '%q ' "${cmd[@]}"
    printf '\n'
  else
    mkdir -p "$LOGS_DIR"
    "${cmd[@]}"
  fi
}

n_daic=0
n_tr=0
if [[ "$DATASET" == "daic" || "$DATASET" == "all" ]]; then
  for s in $DAIC_SEEDS; do
    n_daic=$((n_daic + 1))
  done
fi
if [[ "$DATASET" == "turkish" || "$DATASET" == "all" ]]; then
  for s in $TURKISH_SEEDS; do
    n_tr=$((n_tr + 1))
  done
fi

n_total=$((n_daic + n_tr))
exp_core_h=$((n_daic * 24 + n_tr * 46))
echo "Todo #34 MN5 submission plan: ${n_total} jobs (DAIC=${n_daic}, Turkish=${n_tr}), 2 GPUs/job, queue=${QUEUE}"
echo "Expected compute: ~${exp_core_h} core-hours (20 core-hours = 1 GPU-hour). Gate: run mn5_quota_check.py --need $((exp_core_h + 50)) and verify <=8 GPUs total in queue."

if [[ "$DATASET" == "daic" || "$DATASET" == "all" ]]; then
  for s in $DAIC_SEEDS; do
    submit_one "daic" "$s" "$DAIC_MANIFEST" "$DAIC_WALLTIME" "--prompt v3_advisor --shot-seed ${s}"
  done
fi

if [[ "$DATASET" == "turkish" || "$DATASET" == "all" ]]; then
  for s in $TURKISH_SEEDS; do
    submit_one "turkish" "$s" "$TURKISH_MANIFEST" "$TURKISH_WALLTIME" "--prompt v3_advisor --protocol folds --folds-csv ${FOLDS_CSV} --shot-seed ${s}"
  done
fi
