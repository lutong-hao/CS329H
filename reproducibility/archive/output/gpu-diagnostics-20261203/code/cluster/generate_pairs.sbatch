#!/usr/bin/env bash
# Usage: sbatch --array=0-8%1 cluster/generate_pairs.sbatch ORIGINAL_PROJECT PLAN_DIR
# One resumable 500-prompt shard per task; the default expansion has nine shards.
#SBATCH --job-name=sdxl-pairs
#SBATCH --array=0-8%1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository directory}"
if [[ $# != 2 ]]; then
  printf 'Usage: sbatch --array=0-8%%1 cluster/generate_pairs.sbatch ORIGINAL_PROJECT PLAN_DIR\n' >&2
  exit 2
fi
pick_original_project=$(cd "$1" && pwd)
pick_expansion_plan=$(cd "$2" && pwd)
pick_generation_python="${PICK_GENERATION_PYTHON:-$pick_original_project/.venv/bin/python}"
test -x "$pick_generation_python"
test -f "$pick_original_project/scripts/generate.py"
export HF_HOME="$pick_original_project/cache/huggingface"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
"$pick_generation_python" -u -m distillation.expand_pairs generate \
  --plan "$pick_expansion_plan" --shard "${SLURM_ARRAY_TASK_ID:?Submit as a Slurm array}"
