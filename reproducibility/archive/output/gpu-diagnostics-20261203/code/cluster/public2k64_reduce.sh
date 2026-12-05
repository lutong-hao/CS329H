#!/usr/bin/env bash
# Submit only subset preparation and new geometry, never full training.
set -euo pipefail
export PICK_PUBLIC_TRAIN_PROMPTS="${PICK_PUBLIC_TRAIN_PROMPTS:-2000}"
case "$PICK_PUBLIC_TRAIN_PROMPTS" in
  1000|2000) ;;
  *) printf 'Reduction requires PICK_PUBLIC_TRAIN_PROMPTS=1000 or 2000.\n' >&2; exit 2 ;;
esac
export PICK_PUBLIC5K_MIN_TEACHER_IMAGES=14
export PICK_PUBLIC5K_TEACHER_POLICY=student_resolution
source "$(dirname "${BASH_SOURCE[0]}")/public5k64_env.sh"
cd "$PICK_REPO_ROOT"
[[ $# == 0 ]] || { printf 'Usage: bash cluster/public2k64_reduce.sh (after the old geometry job has stopped)\n' >&2; exit 2; }
: "${PICK_ACCOUNT:?Set your Slurm account}"
: "${PICK_PARTITION:?Set your Slurm partition}"
pick_default_source="$PICK_OUTPUT_ROOT/public5k64-inputs-256-min14-fp32"
[[ "$PICK_PUBLIC_EVAL_PROMPTS" == 500 ]] || pick_default_source="$PICK_OUTPUT_ROOT/public1k64-inputs-256-min14-fp32"
pick_source="${PICK_SUBSET_SOURCE:-$pick_default_source}"
[[ "$pick_source" == /* && "$PICK_PUBLIC5K_INPUTS" == /* && "$pick_source" != "$PICK_PUBLIC5K_INPUTS" ]] || {
  printf 'Old and new source roots must be distinct absolute paths.\n' >&2; exit 2;
}
[[ -f "$pick_source/resolved-config.json" && -f "$pick_source/prepared-models.json" ]] || {
  printf 'Existing prepared source is missing.\n' >&2; exit 1;
}
[[ ! -e "$PICK_PUBLIC5K_INPUTS" ]] || {
  printf 'Reduced inputs already exist; inspect their status instead of submitting duplicate preparation.\n' >&2; exit 1;
}
# The geometry entry point does not hold a run-wide lock. Refuse an active old
# geometry job belonging to this user before publishing a snapshot of its caches.
pick_jobs=$(squeue --noheader --user="$(id -un)" --format='%j')
if [[ "$pick_jobs" == *public5k64-geometry* ]]; then
  printf 'Wait for the old public5k64-geometry job to leave squeue before reducing.\n' >&2
  exit 1
fi
if [[ "$PICK_PUBLIC_EVAL_PROMPTS" != 500 ]]; then
  pick_active=$(squeue --noheader --user="$(id -un)" --states=RUNNING,COMPLETING,CONFIGURING --format='%j')
  [[ "$pick_active" != *public1k64-geometry* ]] || {
    printf 'Wait for the current public1k64 geometry writer to stop before reducing its development bank.\n' >&2; exit 1;
  }
fi
mkdir -p logs
pick_response=$(sbatch --parsable --account="$PICK_ACCOUNT" --partition="$PICK_PARTITION" \
  --export=ALL --job-name="$PICK_PUBLIC_PREFIX-subset" cluster/subset_public2k.sbatch "$pick_source" "$PICK_PUBLIC5K_INPUTS")
pick_prepare="${pick_response%%;*}"
[[ "$pick_prepare" =~ ^[0-9]+$ ]] || { printf 'Invalid subset-preparation job response.\n' >&2; exit 1; }
printf 'Subset preparation: %s\n' "$pick_prepare"
pick_response=$(sbatch --parsable --account="$PICK_ACCOUNT" --partition="$PICK_PARTITION" \
  --export=ALL "${pick_public5k_gpu_args[@]}" --job-name="$PICK_PUBLIC_PREFIX-geometry" \
  --time="${PICK_GEOMETRY_WALLTIME:-2-00:00:00}" \
  --dependency="afterok:$pick_prepare" --kill-on-invalid-dep=yes \
  cluster/public5k64_gpu.sbatch geometry)
pick_geometry="${pick_response%%;*}"
[[ "$pick_geometry" =~ ^[0-9]+$ ]] || { printf 'Invalid geometry job response; inspect the submitted preparation job.\n' >&2; exit 1; }
printf 'Subset geometry: %s\nInputs: %s\n' "$pick_geometry" "$PICK_PUBLIC5K_INPUTS"
