# Semantic geometry pilot

Status: the PickScore prompt-only control completed on Google Compute Engine on
November 28, 2026. Real embeddings, reports and a figure are in
[the results directory](../output/preference/semantic-cloud-pilot/RESULTS.md).
It covers eight concepts and 512 prompts; no images or trained SigLIP heads were
evaluated. All seven numerical tests passed locally and on the VM, and the
downloaded results passed an independent local recomputation. The VM was stopped
and provider-side status verified afterward. Visual validation and the main
trained-head/teacher–student experiment remain pending.

## Definitions

Normalize each text embedding, average the positive-minus-negative differences,
then normalize that average: `u_a = mean_k(e_plus - e_minus) / norm(mean_k(...))`.
Use `I(a) = u_a.T H u_a`. For an unnormalized direction the equivalent denominator
is **the squared norm**, not the norm. For the existing uncentered reward-gradient
geometry, `H = E[g g.T]`, so `I(a) = E[(g.dot(u_a))**2]` without constructing H.
This is not the Hessian of reward. Report `E[g.dot(u_a)]` separately for sign.

The implementation weights prompts equally and anchors equally within each
prompt. This matches mean-over-all-anchors H only when anchor counts are balanced.
Confidence intervals resample whole prompts and condition on the fixed text bank.
The report also includes split-half wording stability, concept cosine overlap,
256 random-unit-direction controls, and `I / (trace(H)/D)` enrichment.

The starter bank has 8 concepts x 8 context-matched pairs (128 descriptions):
photorealism, balanced composition, saturation, warmth, sharpness, lighting
softness, background blur, and contrast. Positive means the named direction,
not a claim of preference. The four wording families per concept repeat over
eight scenes. Expand to 32 pairs and hold out entire wording families before
confirmatory work. Composition is especially likely to need finer concepts.

## Coordinate compatibility is mandatory

The saved SigLIP attention geometry uses patch tokens; PickScore pooled geometry
uses a 1280-dimensional preprojection CLS vector. Neither is the shared projected
space of text embeddings. Multiplying either by a CLIP text direction is invalid,
even if an unrelated encoder happens to have a matching dimension. A saved anchor
Gram matrix alone also lacks the feature-space orientation needed to evaluate a
new semantic direction.

The first runnable control below uses PickScore's normalized shared space with
the **same checkpoint** for text and image features. In these coordinates,
`r(z,c) = exp(s) z.dot(t(c))`, so the ambient gradient is `exp(s) t(c)`: it depends
only on the prompt. A concept ranking from this control reflects prompt alignment,
not evidence that the image-sensitive pooled geometry has learned that concept.
These ambient derivatives also do not impose a tangent constraint to the unit
sphere. Do not substitute them for the existing pooled geometry.

For the main attention/pooled experiment, collect visually verified matched image
edits and estimate concept directions directly in the reward model's feature
coordinates, or specify and validate an explicit local lift through the image
pooling/projection Jacobian. Those are additional experiments, not implemented
by this pilot. A transpose projection is generally a pulled-back covector, not
a uniquely determined feature displacement.

## Run the real-embedding control

Use an environment with the project's PyTorch and Transformers dependencies and
a local PickScore directory containing both model weights and processor files.
The command is local-only: it will fail rather than download a model.

```bash
python -m preference.semantic_geometry pickscore-control \
  --model /path/to/local/pickscore \
  --anchors output/preference/pretrained-geometry/anchors-1024/pickscore-normalized/anchors.jsonl \
  --output output/preference/semantic-pickscore-control
```

This writes `inputs.npz` and `report.json`, hashes weights and source files,
and labels the result as a prompt-only control. The encoder path was tested with
the cached real PickScore weights on the VM. Anchor prompts use the original
77-token truncation policy; concept descriptions must fit without truncation.

For another reward differentiable in this same shared space, construct a safe
NumPy NPZ (no object/pickle arrays) containing:

| Key | Shape / meaning |
| --- | --- |
| `positive`, `negative` | `[concepts, K, D]` text embeddings; normalized by analysis |
| `concept_names` | `[concepts]` unique strings |
| `gradients` | `[anchors, D]` raw scalar-reward gradients in shared coordinates |
| `anchor_prompt_ids` | `[anchors]` prompt cluster IDs |
| `direction_coordinates`, `gradient_coordinates` | Scalar string `l2_normalized_projected_shared_embedding` |
| `direction_encoder`, `gradient_encoder` | Identical nonempty checkpoint identities, preferably weight hashes |

Optional `teacher`, `student` arrays `[pairs, D]` must already be normalized,
projected features. Pair rows by prompt and a declared sampling rule; supply
`pair_prompt_ids`, `pair_encoder`, and `pair_coordinates`. The tool trusts the
caller to match rows and declare provenance correctly. It reports
`mean_prompt mean_pair ((z_teacher-z_student).dot(u_a))` and prompt bootstrap
intervals. This is descriptive alignment, not an additive attribution of reward.
Correlated axes and nonlinear reward interactions prohibit that interpretation.

```bash
python -m preference.semantic_geometry analyze inputs.npz report.json
python3 -m unittest discover -s tests -p 'test_semantic_geometry.py' -v
```

## Smallest useful empirical study

### Existing Google Compute Engine environment

The pilot ran on `cs329h-siglip-attention-d` in `us-east1-d`, project
`project-d7740101-852d-4c59-87c`, with the user's $1 additional compute budget.
Access was restored through the signed-in sidebar browser and SSH at the new
ephemeral IP. Its native runtime limit was reduced from 88 hours to one
hour with STOP at expiry and automatic restart off. Its old extraction startup
script was preserved in `semantic-pilot-previous-startup-script` metadata and
replaced by a no-op evaluation message. No training services were running.
The pilot completed, its artifacts were copied and hash-verified locally, and
Google Cloud confirmed the VM stopped by 22:58:34 UTC on November 28. Trained
checkpoints and disks were retained. See the result receipt for the compute estimate.

`run_semantic_cloud.sh` reuses the recorded `/opt/siglip-attention/env` environment,
cached PickScore model, and 1,024-anchor prompt manifest. It checks required paths,
copies this pilot into a fresh run directory in the invoking user's home (or an
optional second-argument output parent), hashes source files, runs offline
with two numerical-library threads and a 30-minute process timeout, and saves an
exit code and log. It does not manage VM uptime; arrange a bounded VM session
separately after checking current jobs and startup behavior.

Once the VM is accessible, upload/extract the pilot source bundle into a new
directory and run from that directory:

```bash
bash preference/run_semantic_cloud.sh /opt/siglip-attention
```

The cloud runner completed successfully with real cached weights. Its first
result is the shared-space prompt-only control described above. Having trained
attention checkpoints available does not itself resolve the coordinate mismatch.

### Main experiment

1. Freeze the concept bank before observing reward rankings. Encode descriptions
   with the exact reward-compatible encoder. Inspect stability and overlaps;
   revise unstable concepts on development data only.
2. Use 64 held-out prompts with 2 teacher and 2 original-student images per prompt
   (256 images). Reuse genuine saved generations if available. Keep resolution
   and sampling differences explicit. Existing Pick-a-Pic pairs are not a
   substitute for teacher/student generations.
3. Check visual validity by inspecting images at both ends of each axis, within
   matched prompts when possible. Freeze axes before analyzing held-out images.
4. Report sensitivity, signed derivative, teacher/student projection, actual
   reward gap, concept overlap, and prompt bootstrap intervals separately. Test
   whether paired concept shifts predict held-out reward gaps; this association
   still does not establish causation. Matched image interventions are the next
   step for causal evidence.

The language-guided direction idea is inspired by
[StyleCLIP (Patashnik et al., ICCV 2021)](https://openaccess.thecvf.com/content/ICCV2021/html/Patashnik_StyleCLIP_Text-Driven_Manipulation_of_StyleGAN_Imagery_ICCV_2021_paper.html).
The multi-context bank and reward-gradient sensitivity analysis here are proposed
extensions, not claims that StyleCLIP performed this experiment.
