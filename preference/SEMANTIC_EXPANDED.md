# Expanded semantic study

Requested extension of the November 28 prompt-only control. Frozen before the
expanded results: 40 concepts × 24 pairs (3 wording families × 8 contexts), 4,096
text-control prompts, all 6,000 validation comparisons, and the three saved
9.93M-parameter reward heads' validation-selected best checkpoints. No training
or test-set evaluation. The validation set was already used to select these
checkpoints, so this is exploratory analysis, not a new generalization estimate.

The script records exact checkpoint hashes and selection steps. The native
SigLIP score is evaluated on the same cached features; the learned branch is
the full trained score minus its explicitly additive weighted native score.

## Analyses

- Encode the expanded bank with the exact SigLIP checkpoint used by the heads.
  Validate context length, hold out whole wording families, and report concept
  cosine overlap. Separately encode with PickScore for its expanded text control.
- For every real image pair under the same prompt, compare differences in
  semantic projection with full reward margins, learned-branch margins, and
  human-preferred versus rejected projections. Weight prompts equally and
  bootstrap whole prompts. Intervals are exploratory and uncorrected for the
  number of concepts/models inspected.
- Split validation prompts deterministically 70/30 for explanatory regression.
  Fit preprocessing and ridge on the 70% only. On the remaining 30%, compare
  native-only prediction of reward gaps to native plus concepts and native plus
  equally many seeded random directions. This controls for added feature count.
- Compare photo-requesting and illustration-requesting prompt subgroups when
  at least 20 held-out prompt clusters are available. These subgroups may overlap.
- For 64 explanatory-evaluation prompts (two images each), differentiate the
  actual reward in its 576 × 1152 patch-token coordinates. Define semantic readout
  s_a(v)=normalize(MAP_pool(v))·t_a and the local Euclidean ascent direction
  u_a(v)=grad_v(s_a)/||grad_v(s_a)||. Measure L(a)=E[(grad_v(r)·u_a(v))²], signed
  derivatives and gradient cosines. Compare full, learned and native branches,
  including the cross term. The local directions depend on the anchor: this is
  **not** the original fixed-direction quadratic form t_aᵀHt_a. It is explicitly
  coordinate-consistent and checked by finite differences, but need not describe
  a realizable image edit.
- Export matched-prompt thumbnails for model/native corrections, errors,
  regularization disagreements and extreme concept differences. Examples are
  selected extremes, not a representative sample. Inspect visually before
  presenting them; a text-derived score does not guarantee the named attribute.

## Execution and safeguards

`run_semantic_expanded.sh` runs 14 numerical tests and a tiny actual-model smoke
test before the full study. Its two process limits total 52 minutes. The existing
VM retains a one-hour native STOP limit, automatic restart off, and a no-op
startup script. Outputs are isolated in a new home-directory folder; caches,
images and checkpoints are only read. Download results and verify shutdown.
The session is intended to fit inside the remainder of the user's original $1
budget (prior pilot conservatively below $0.07; this CPU VM about $0.403216/hour).
No VM upgrade, new storage, or model download is required.

## Observed trained-head results (November 28, 2026)

The 6,000 validation pairs contain 1,472 prompts. The explanatory split is
1,030 fit prompts and 442 evaluation prompts. PickScore's separate 4,096-prompt
text control includes those 1,472 validation prompts plus 2,624 cached training
prompts; it is not a held-out image evaluation.

| Head | Pairwise validation accuracy | Native-only explanatory R² | Native + 40 concepts | Native + 40 random axes |
|---|---:|---:|---:|---:|
| Continuation | 66.58% | .375 | .561 | .462 |
| Scratch | 68.03% | .292 | .421 | .359 |
| Regularized scratch | 67.58% | .284 | .419 | .351 |

Native SigLIP accuracy is 58.43%. These are exploratory validation figures from
previously selected checkpoints, not new test-set generalization estimates.
For the scratch head, the concept-over-random explanatory R² gain is .062
(95% prompt-bootstrap interval .003–.117); this compares one frozen random
basis. A supplementary post-result check using all seeds 330–349 finds that
concepts beat every additional random basis for every head. Scratch-model
random R² averages .350 (range .308–.389), versus .421 for concepts. The range
describes random-basis variability, not data-sampling confidence.

Anatomical-coherence and legible-text readouts correlate positively with all
three learned branches. Dramatic-lighting readouts correlate negatively. A
post-result robustness check retains all three original wording families and
finds consistent association signs for these probes. Nevertheless, many text
axes have weak family-held-out cosine stability, and the image examples show
that their names are not reliable attribute labels. In particular, all trained
heads prefer the human-rejected image for a sign requesting “Big QBS,” despite
the positive aggregate legible-text association.

Full local geometry is mostly driven by the additive native branch. Across
the 40 probes, median learned/full squared sensitivity is 1.33% for the scratch
head. This is a ratio of local metrics, not an explained-variance fraction;
cross terms and correlated directions preclude that interpretation. The
learned head nevertheless corrects 1,311 native errors and introduces 735 new
errors. Standard and regularized scratch heads disagree on 219 pairs (3.65%).

Gradient decomposition relative error was 7.3e-7; the best central finite
difference relative error was 4.5e-5; all 128 reconstructed pool embeddings had
cosine ≥.999963 with their cached counterparts. Local auditing independently
recomputes correlations, checks prompt separation and verifies decompositions.

The initial 24 example candidates were visually inspected; 23 are retained in
the gallery after content screening. Input images, caches and checkpoints are
unchanged. The exact executed bank/source bundle is preserved separately from
later reporting and export-screening changes.

Artifacts live under `output/preference/semantic-expanded/`: `report.html`,
`selected-examples.png`, `concept-associations.png`,
`explanation-and-geometry.png`, and machine-readable results in `run/full/`.
Execution/shutdown receipts are in `execution.json`.

The full run succeeded at 23:53:51 UTC, and Google Cloud confirmed the VM stopped
by 23:57:23 UTC (5:57 PM Chicago time). All 95 exported artifact hashes matched.
Conservative expansion compute is below $0.27; combined with the earlier pilot,
below $0.34 of the original $1 budget. Existing persistent storage is separate.
The PickScore control also passed independent numerical verification: 4,096
unique prompts, 163 anchor prompts truncated to its 77-token context, and zero
images evaluated. No concept descriptions were truncated.

To reproduce local analysis and plots after downloading the run:

```sh
bash scripts/python.sh preference/audit_semantic_expanded.py output/preference/semantic-expanded/run/full
bash scripts/python.sh preference/render_semantic_expanded.py output/preference/semantic-expanded/run/full --out output/preference/semantic-expanded
```

This study does not perform teacher–student feature attribution. That extension
requires paired teacher/student representations and a justified shared space;
the current results concern trained reward heads and their native SigLIP branch.

## Confidence and direction-agreement extension

Computed locally from the saved arrays, without restarting the VM. Run:

```sh
bash scripts/python.sh preference/semantic_uncertainty.py --run output/preference/semantic-expanded/run/full --out output/preference/semantic-expanded/uncertainty
bash scripts/python.sh preference/render_semantic_expanded.py output/preference/semantic-expanded/run/full --out output/preference/semantic-expanded
```

The updated report shows 95% percentile intervals from 2,500 whole-prompt
bootstrap draws for accuracy, explanatory R², paired differences, held-out
correlations and full/learned local sensitivity. Accuracy uses 1,472 prompt
clusters and preserves its pair-weighted ratio estimand; a separate
prompt-balanced result is saved. R² uses 442 held-out explanatory prompts,
holding the regression fit fixed. Geometry uses 64 prompt clusters. Approximate
simultaneous correlation bands use the 95th percentile of the bootstrap maximum
standardized deviation over 40 concepts within each head. These bounds do not
include training-seed, checkpoint-selection or concept-bank uncertainty. The
20-random-seed range is explicitly not a data confidence interval.

Scratch-model concept R² is .421 [.340, .493]; its paired gain over native is
.129 [.067, .189], and over the original random seed is .062 [.005, .119].
Regularized-minus-scratch pair accuracy is −0.45 percentage points
[−0.98, +0.06], so this comparison includes zero.

Agreement compares each unit positive-minus-negative vector with the others,
not just the original descriptions' similarities. Per-concept outputs include
pairwise cosines, within/across wording-family means, opposed-pair fractions,
leave-pair/family/context-out agreement, and original description similarities.
The experiment's axis remains the normalized mean of unnormalized differences.

The expanded bank is crossed (3 wordings × 8 scenes). Independently resampling
these factors gives the 95th percentile of angular change in the mean direction;
scene-only resampling isolates sensitivity to context. These are authored-bank
resampling dispersion diagnostics, not calibrated population confidence cones.
Three wording families cannot establish robustness to arbitrary new language.
The original 8-pair PickScore bank is also analyzed descriptively; its wording
and scene effects are confounded and cannot be separated.

For SigLIP, warmth has within/across wording mean cosines .888/.710 and 95th
angular shifts of 7.9° (scenes) / 25.2° (both factors). Subject separation has
.662/−.005 and 18.0°/58.5°; 30.1% of its individual direction pairs have negative
cosine. Thus weaker concepts cluster by phrasing even when scenes agree.
Anatomy and text proxies are intermediate: stable reward associations do not
mean their paraphrase directions are geometrically interchangeable.

Artifacts are in `output/preference/semantic-expanded/uncertainty/`, including
machine-readable confidence bounds and agreement metrics, exact least-agreeing
description pairs, cosine matrices, and PNG/PDF figures. All 19 semantic tests
pass; new point estimates reproduce archived results. Numerical tests cover
identical and orthogonal directions, wording opposition, shared-scene confounds,
cluster weighting, and simultaneous-band construction.

## Paired trained-model comparison

`preference/compare_semantic_heads.py` computes paired contrasts from saved image
scores without cloud execution. Run with `--run` pointing to `run/full` and
`--out` to `head-comparison`, then rerun the report renderer. It resamples the
same prompt clusters across heads and forms approximate simultaneous 95% bands
across all 120 learned-correlation differences (40 concepts × 3 model pairs).
Accuracy differences retain pointwise 95% intervals. These are conditional on
the frozen bank and selected checkpoints, not fresh test-set estimates.

Scratch minus continuation accuracy is +1.45 percentage points [.22, 2.70],
with 999 differing choices. Regularized minus continuation is +1.00
[-.27, 2.26], with 992 differing choices. Regularized minus scratch is
−.45 [-.98, .06], with 219 differing choices. Two concept-correlation differences
between scratch and continuation exclude zero under the 120-comparison bands:
backlighting (+.091) and shadow consistency (−.100). Four do for regularized
versus continuation; none do for regularized versus scratch. All six detected
contrasts retain their signs across the three authored wording families, but
this does not validate the concepts or demonstrate arbitrary paraphrase robustness.

Recommended next experiments: independently label image examples to validate
concept readouts; broaden independent wordings for unstable concepts; score
matched, visually checked image edits under identical prompts; and freeze the
analysis before evaluating untouched prompt-disjoint data. For the original
teacher–student objective, obtain actual teacher image scores on identical pairs
first. Feature attribution additionally needs a justified shared representation.
The report now includes `head-comparison/comparison.json` and PNG/PDF figures.
All 20 semantic tests pass, including paired cancellation and contrast reversal.


## Actual PickScore teacher comparison — completed November 28, 2026 (Chicago)

The frozen PickScore checkpoint was scored on exactly the same 6,000 validation
pairs / 1,472 prompts (8,282 unique images), preserving image order and labels.
The teacher matches human preference on 75.77% [74.12, 77.50], versus Scratch
68.03% [66.05, 69.90], Regularized 67.58% [65.61, 69.49], and Continuation
66.58% [64.66, 68.44]. Paired teacher-minus-Scratch gain is 7.73 percentage
points [5.84, 9.76]. There are 689 pairs where PickScore alone beats all three
heads, and 376 with the reverse outcome. Bounds use 2,500 whole-prompt bootstrap
draws. Selected validation data and possible PickScore training overlap prevent
claims of uncontaminated test performance.

Forty concepts, three wording families and eight scenes, paired correlation
contrasts, human-oriented correctness-advantage associations, local geometry,
random controls, and held-prompt regression are included. No individual concept
advantage association survives the simultaneous bands in either readout space.
In common SigLIP space, concepts improve teacher reward-margin R² over the
seed-329 random control by .114 [.050, .175]. In PickScore's own space, concepts
achieve R² .456 versus random .462: paired difference −.006 [−.057, .045].
Thus reward predictability does not establish a privileged semantic explanation.
Twenty additional random bases are included. PickScore wording agreement is
high for monochrome (.749 mean across-wording cosine) and photorealism (.637),
but weak for subject separation (.028) and depth/perspective (−.068).

PickScore geometry uses its post-layernorm pooled CLS coordinates and the same
128 image anchors; raw sensitivity values cannot be compared to student patch
coordinates. BF16 encoding uses FP32 projection/scoring; 771 initially close
pairs were refined in FP32 (1,361 images, 28 changed decisions). Identity,
score reconstruction, and finite-difference geometry checks passed. Twenty new
example pairs were visually inspected, plus three prior diagnostics revisited.
The sign example shows a teacher rescue; the clock sheet is a counterexample
where a literal prompt match disagrees with human preference.

Reproduce the local numerical analysis and reports from downloaded artifacts:

```sh
bash scripts/python.sh preference/analyze_pickscore_pairs.py --run output/preference/semantic-expanded/run/full --teacher output/preference/semantic-expanded/pickscore
bash scripts/python.sh preference/audit_pickscore_pairs.py --run output/preference/semantic-expanded/run/full --teacher output/preference/semantic-expanded/pickscore
bash scripts/python.sh preference/render_pickscore_comparison.py output/preference/semantic-expanded/pickscore
bash scripts/python.sh preference/render_semantic_expanded.py output/preference/semantic-expanded/run/full --out output/preference/semantic-expanded
```

The full inference source is `preference/score_pickscore_pairs.py`; the exact
remote executed copy and input hashes are archived. Main execution took 94.4
minutes, approximately $0.32 compute equivalent; conservative analysis compute
allowance is $0.50, within $5. This excludes ongoing shared resources for other
work. No VM lifecycle settings were changed; the VM was left running per the
user's explicit instruction. See `pickscore/execution.json` and `verification.json`.


## Top-64 / top-128 PickScore H subspaces — November 29, 2026

Completed in `pickscore/subspace/`. Fit uncentered raw pooled-coordinate reward
H on 2,060 anchors / 1,030 explanatory fit prompts; evaluate on 884 anchors /
442 disjoint prompts. The leading pooled eigenvectors U are mapped into shared
text/image coordinates using Q = orth(W U). All 40 concepts and 40 random
controls are restricted to that same transported space. The local geometry
probe projects actual per-image semantic gradients directly into U. The two
coordinate calculations are reported separately. Student rewards are targets
in the common teacher space; their own token-coordinate H matrices are not
estimated by this experiment.

PickScore reward-margin R² (concept / random) is .456/.462 full, .540/.559 at
64 dimensions, and .503/.490 at 128. Paired concept-minus-random differences
are −.019 [−.062, .018] and +.013 [−.030, .056]. Concept R² rises relative to
full by .084 [.035, .139] and .047 [.014, .081], but random directions improve
too. No correctness-advantage association survives the joint 240-test bands.
All three trained reward targets also show higher concept R² at 64 than full.
These are explanatory fits; no model score, accuracy, or image choice changes.

Held-prompt gradient energy captured is 77.99% [77.17, 78.75] for 64 and
83.41% [82.78, 83.99] for 128. Split-half fitted-basis mean squared principal
cosines are about .495/.496, indicating appreciable basis-estimation variability;
reported bootstrap intervals condition on a fixed basis. Across-wording cosine
for photorealism rises .637 → .841/.784 and legible text .481 → .669/.617;
depth/perspective stays negative (−.068 → −.099/−.095).

Reproduce after obtaining the archived pooled-input export:

```sh
bash scripts/python.sh preference/analyze_pickscore_subspace.py --run output/preference/semantic-expanded/run/full --teacher output/preference/semantic-expanded/pickscore
bash scripts/python.sh preference/audit_pickscore_subspace.py --run output/preference/semantic-expanded/run/full --teacher output/preference/semantic-expanded/pickscore
bash scripts/python.sh preference/render_pickscore_subspace.py output/preference/semantic-expanded/pickscore/subspace
```

On Apple Silicon, the local run can use the installed native interpreter via
`SYNTHETIC_PYTHON=/opt/homebrew/bin/python3.11` before the wrapper command.
Three targeted mathematical tests and the independent artifact audit pass.
The original full-space teacher R² reproduces within 1.4e-8. The bounded cloud
VM session was capped by its existing one-hour STOP policy; maximum compute
equivalent $0.404, keeping the combined conservative analysis estimate below $1
of the existing $5 budget. VM lifetime settings were not changed.
