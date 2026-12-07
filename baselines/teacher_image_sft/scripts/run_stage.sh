#!/usr/bin/env bash
# Common entry point for Slurm jobs or an already allocated cloud GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
spot_stage="${1:?Usage: run_stage.sh STAGE [smoke|pilot]}"
spot_profile="${2:-smoke}"
case "$spot_profile" in smoke|pilot) ;; *) echo 'Profile must be smoke or pilot' >&2; exit 2 ;; esac
spot_config="configs/$spot_profile.json"
spot_data="${SPOT_DATA_ROOT:-$PWD/data}"
spot_runs="${SPOT_RUN_ROOT:-$PWD/runs}/$spot_profile"
spot_prompts="$spot_data/prompts/$spot_profile"
export PYTHONUNBUFFERED=1
mkdir -p "$spot_runs"
generate() {
  local role="$1" split="$2" label="$3"
  shift 3
  python scripts/generate.py --config "$spot_config" --model "$role" --split "$split" \
    --prompts "$spot_prompts/$split.jsonl" --output-dir "$spot_runs/$label" "$@"
}
printf 'Starting %s / %s at %s\n' "$spot_profile" "$spot_stage" "$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
case "$spot_stage" in
  teacher-train) generate teacher train teacher_train ;;
  teacher-validation) generate teacher validation teacher_validation ;;
  student-validation) generate student validation student_validation ;;
  teacher-test) generate teacher test teacher_test ;;
  student-test) generate student test student_test ;;
  sft)
    spot_resume=()
    if [[ -n "${SPOT_RESUME:-}" ]]; then spot_resume=(--resume-from-checkpoint "$SPOT_RESUME"); fi
    python scripts/train_sft.py --config "$spot_config" --dataset-dir "$spot_runs/teacher_train" \
      --validation-prompts "$spot_prompts/validation.jsonl" --test-prompts "$spot_prompts/test.jsonl" \
      --output-dir "$spot_runs/sft" "${spot_resume[@]}"
    ;;
  sft-validation) generate student validation sft_validation --lora "$spot_runs/sft" ;;
  sft-test) generate student test sft_test --lora "$spot_runs/sft" ;;
  *) echo 'Stages: teacher-train, teacher-validation, student-validation, sft, sft-validation, teacher-test, student-test, sft-test' >&2; exit 2 ;;
esac
printf 'Completed %s / %s at %s\n' "$spot_profile" "$spot_stage" "$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
