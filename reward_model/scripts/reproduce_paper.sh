#!/usr/bin/env bash
# Re-run every experiment behind the reward-model and preference-geometry results in the report, in order.
# Each stage only reads what earlier stages wrote, so you can run them one at a time:
#
#   bash scripts/reproduce_paper.sh data features      # ~10 min + ~20 h (feature extraction streams 100k pairs)
#   bash scripts/reproduce_paper.sh pilot              # ~30 min, laptop CPU/MPS is fine
#   bash scripts/reproduce_paper.sh judges figures     # ~1-2 h
#   bash scripts/reproduce_paper.sh all
#
# Stages (README, "Reproducing the paper", has the runtime and output of each):
#   data      Pick-a-Pic v2 pair table, split by prompt            prepare_pickapic.py
#   features  frozen CLIP-L features for all 100k pairs            extract_clip_features.py, check_features.py
#   pilot     30k-pair pilot: judges, H, structure tests           make_feature_subset.py, train_reward.py, ...
#   anchors   SDXL / SD 1.5 anchor images + teacher check (GPU)    generate_anchor_bank.py, anchor_analysis.py
#   pickscore PickScore geometry on validation_unique              pickscore_geometry.py, discriminative_geometry.py
#   judges    final 100k-pair judge scaling + H controls           judge_scaling.py, judge_h_controls.py
#   images    experiments that need the saved JPEGs (optional)     finetune_clip.py, pickscore_h_coordinates.py, ...
#   figures   report figures from the saved results (no compute)   explain_figs.py, plot_*.py
#
# Environment variables:
#   IMAGES=path      where extract_clip_features.py saves JPEGs (needed only for the "images" stage;
#                    default data/images/pickapic, ~0.3 MB per pair)
#   COMPARISON=path  teammate comparison file for pickscore_geometry.py --comparison; without it the
#                    discriminative_geometry.py step (PickScore accuracy vs. k) is skipped
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1

IMAGES="${IMAGES:-data/images/pickapic}"
COMPARISON="${COMPARISON:-}"
PY="uv run python"

step() { echo; echo "===== $(date '+%H:%M:%S') $* ====="; }

stage_data() {
  step "data: clean + split Pick-a-Pic v2 (prompts and labels only)"
  $PY scripts/prepare_pickapic.py
}

stage_features() {
  step "features: CLIP-L features for all pairs (resumable; also saves JPEGs to $IMAGES)"
  $PY scripts/extract_clip_features.py --save-images "$IMAGES"
  $PY scripts/check_features.py --features data/features/pickapic
}

stage_pilot() {
  step "pilot: cut the 30,570-pair subset the early experiments used"
  $PY scripts/make_feature_subset.py
  step "pilot: reward heads (Table 1 pilot row, teacher check judges)"
  $PY scripts/train_reward.py --out outputs/reward
  step "pilot: H and accuracy inside top-k / PCA / random subspaces"
  $PY scripts/subspace_analysis.py --head mlp_medium --out outputs/subspace_mlp
  step "pilot: structure tests (image-only judge, learning curve, top-k vs PCA)"
  $PY scripts/structure_tests.py
}

stage_anchors() {
  step "anchors: SD 1.5 (50 prompts x 4) and SDXL (45 prompts x 1) images, then the teacher check"
  $PY scripts/generate_anchor_bank.py --model sd15 --n-prompts 50 --per-prompt 4
  $PY scripts/generate_anchor_bank.py --model sdxl --n-prompts 50 --per-prompt 1 --limit-images 45
  $PY scripts/anchor_analysis.py
}

stage_pickscore() {
  step "pickscore: one shared direction? (PickScore, zero-shot CLIP-H, our judge)"
  if [[ -n "$COMPARISON" ]]; then
    $PY scripts/pickscore_geometry.py --comparison "$COMPARISON"
    step "pickscore: which directions carry the ranking (accuracy vs. k)"
    $PY scripts/discriminative_geometry.py
  else
    $PY scripts/pickscore_geometry.py
    echo "COMPARISON not set: skipping discriminative_geometry.py (it needs the teammate comparison images)."
  fi
}

stage_judges() {
  step "judges: data and head-size scaling on all 100k pairs (Table 1, Fig. 1)"
  $PY scripts/judge_scaling.py
  step "judges: where the dominant direction comes from (untrained-head controls)"
  $PY scripts/judge_h_controls.py
}

stage_images() {
  step "images: partial CLIP-L fine-tune (2 h budget), H in two coordinate systems, frozen CLIP-H heads"
  $PY scripts/finetune_clip.py --images "$IMAGES"
  $PY scripts/pickscore_h_coordinates.py --images "$IMAGES"
  $PY scripts/frozen_backbone_heads.py --images "$IMAGES"
}

stage_figures() {
  step "figures: report figures from saved results"
  $PY scripts/explain_figs.py
  $PY scripts/plot_judge_scaling.py
  $PY scripts/plot_pickscore_evidence.py
}

ALL=(data features pilot anchors pickscore judges images figures)
[[ $# -eq 0 ]] && { sed -n '2,24p' "$0"; exit 1; }
[[ "$1" == "all" ]] && set -- "${ALL[@]}"
for s in "$@"; do
  declare -F "stage_$s" >/dev/null || { echo "unknown stage '$s' (choose from: ${ALL[*]} all)"; exit 1; }
done
for s in "$@"; do "stage_$s"; done
step "done: $*"
