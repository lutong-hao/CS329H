#!/usr/bin/env bash
# Shared data/geometry resolution profile for grouped-bank OT and Diffusion DPO.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
export PICK_PUBLIC_TRAIN_PROMPTS="${PICK_PUBLIC_TRAIN_PROMPTS:-5000}"
case "$PICK_PUBLIC_TRAIN_PROMPTS" in
  5000) export PICK_PUBLIC_PREFIX=public5k64 PICK_PUBLIC_UPDATES=625 PICK_PUBLIC_ACCUMULATION_STEPS=8 ;;
  2000) export PICK_PUBLIC_PREFIX=public2k64 PICK_PUBLIC_UPDATES=250 PICK_PUBLIC_ACCUMULATION_STEPS=8 ;;
  1000) export PICK_PUBLIC_PREFIX=public1k64 PICK_PUBLIC_UPDATES=250 PICK_PUBLIC_ACCUMULATION_STEPS=4 ;;
  *) printf 'PICK_PUBLIC_TRAIN_PROMPTS must be 1000, 2000 or 5000.\n' >&2; return 2 ;;
esac
export PICK_PUBLIC_EVAL_PROMPTS="${PICK_PUBLIC_EVAL_PROMPTS:-500}"
case "$PICK_PUBLIC_EVAL_PROMPTS" in
  200|250|500) ;;
  *) printf 'PICK_PUBLIC_EVAL_PROMPTS must be 200, 250 or 500.\n' >&2; return 2 ;;
esac
pick_benchmark_default=20
[[ "$PICK_PUBLIC_TRAIN_PROMPTS" != 1000 ]] || pick_benchmark_default=10
export PICK_BENCHMARK_UPDATES="${PICK_BENCHMARK_UPDATES:-$pick_benchmark_default}"
case "$PICK_BENCHMARK_UPDATES" in
  10|20) ;;
  *) printf 'PICK_BENCHMARK_UPDATES must be 10 or 20.\n' >&2; return 2 ;;
esac
export PICK_PUBLIC5K_TEACHER_POLICY="${PICK_PUBLIC5K_TEACHER_POLICY:-student_resolution}"
case "$PICK_PUBLIC5K_TEACHER_POLICY" in
  student_resolution) export PICK_PUBLIC5K_TAG='-256' ;;
  native) export PICK_PUBLIC5K_TAG='' ;;
  *) printf 'PICK_PUBLIC5K_TEACHER_POLICY must be student_resolution or native.\n' >&2; return 2 ;;
esac
export PICK_PUBLIC5K_MIN_TEACHER_IMAGES="${PICK_PUBLIC5K_MIN_TEACHER_IMAGES:-16}"
case "$PICK_PUBLIC5K_MIN_TEACHER_IMAGES" in
  16) ;;
  14) export PICK_PUBLIC5K_TAG="${PICK_PUBLIC5K_TAG}-min14" ;;
  *) printf 'PICK_PUBLIC5K_MIN_TEACHER_IMAGES must be 14 or 16.\n' >&2; return 2 ;;
esac
if [[ "$PICK_PUBLIC_TRAIN_PROMPTS" != 5000 && ( "$PICK_PUBLIC5K_TEACHER_POLICY" != student_resolution || "$PICK_PUBLIC5K_MIN_TEACHER_IMAGES" != 14 ) ]]; then
  printf 'Reduced prompt profiles require student_resolution and PICK_PUBLIC5K_MIN_TEACHER_IMAGES=14.\n' >&2
  return 2
fi
if [[ "$PICK_PUBLIC_EVAL_PROMPTS" != 500 ]]; then
  [[ "$PICK_PUBLIC_TRAIN_PROMPTS" == 1000 && "$PICK_PUBLIC5K_TEACHER_POLICY" == student_resolution && "$PICK_PUBLIC5K_MIN_TEACHER_IMAGES" == 14 ]] || {
    printf 'Reduced development profiles require 1000 training prompts, student_resolution and minimum 14.\n' >&2
    return 2
  }
  export PICK_PUBLIC5K_TAG="${PICK_PUBLIC5K_TAG}-dev${PICK_PUBLIC_EVAL_PROMPTS}"
fi
export PICK_PUBLIC5K_BANK="${PICK_PUBLIC5K_BANK:-$PICK_OUTPUT_ROOT/public5k64-bank}"
export PICK_PUBLIC5K_INPUTS="${PICK_PUBLIC5K_INPUTS:-$PICK_OUTPUT_ROOT/$PICK_PUBLIC_PREFIX-inputs${PICK_PUBLIC5K_TAG}-fp32}"
pick_materialized_default="$PICK_PUBLIC5K_BANK"
[[ "$PICK_PUBLIC5K_MIN_TEACHER_IMAGES" != 14 ]] || pick_materialized_default="$PICK_PUBLIC5K_BANK/finalized-min14"
[[ "$PICK_PUBLIC_TRAIN_PROMPTS" == 5000 ]] || pick_materialized_default="$PICK_PUBLIC5K_INPUTS"
export PICK_PUBLIC5K_MATERIALIZED="${PICK_PUBLIC5K_MATERIALIZED:-$pick_materialized_default}"
pick_images_default="$PICK_PUBLIC5K_BANK/data"
[[ "$PICK_PUBLIC_TRAIN_PROMPTS" == 5000 ]] || pick_images_default="$PICK_PUBLIC5K_INPUTS/data"
export PICK_PUBLIC_IMAGES="${PICK_PUBLIC_IMAGES:-$pick_images_default}"
export PICK_PUBLIC5K_CONFIG="${PICK_PUBLIC5K_CONFIG:-$PICK_REPO_ROOT/distillation/configs/$PICK_PUBLIC_PREFIX-inputs${PICK_PUBLIC5K_TAG}-fp32.json}"

# Applied explicitly to GPU submissions; CPU preparation must not inherit a
# scheduler-wide SBATCH_GRES setting just to select a training GPU model.
pick_public5k_gpu_args=(--gres=gpu:1)
if [[ -n "${PICK_PUBLIC5K_GPU_TYPE:-}" ]]; then
  [[ "$PICK_PUBLIC5K_GPU_TYPE" =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$ ]] || {
    printf 'PICK_PUBLIC5K_GPU_TYPE must be a GPU type name, for example h200nvl.\n' >&2
    return 2
  }
  pick_public5k_gpu_args=("--gres=gpu:$PICK_PUBLIC5K_GPU_TYPE:1")
fi
