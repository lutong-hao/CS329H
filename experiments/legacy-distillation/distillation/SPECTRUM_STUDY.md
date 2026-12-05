# Generated teacher/student spectrum comparison

This study estimates the same raw, uncentered PickScore gradient second moment
as the distillation code, without training or adapting SD1.5.

- 256 distinct prompts: 250 screened prompts from the project's Pick-a-Pic bank
  and six neutral replacements. Selection provenance is saved alongside prompts.
- Two SDXL and two original SD1.5 generations per prompt: 1,024 gradients.
- Same inexpensive pilot settings: SDXL 512px, SD1.5 256px, ten DDIM steps,
  bf16 generation, FP32 PickScore gradients, FP64 second moments/eigensystems.
- Pin all four model/processor revisions to resolved commit hashes before sampling.
- Fit directions on 192 prompts; evaluate on 64 disjoint prompts. All images from
  a prompt stay in the same split. Directions are never fitted on evaluation data.
- Report top-64/top-128 energy on fit anchors and held-out prompts, separately
  for teacher/student and their balanced mixture. Also report their paired gain.
- 2,000 prompt-cluster bootstrap replicates give conditional 95% intervals for
  held-out energy and the gain. These do not include uncertainty in fitting U.
- Refit with 64 and 128 fit prompts to inspect sensitivity to fit-set size.
- Save each completed 32-prompt batch. The workload stops within 45 minutes;
  partial results are labeled and insufficient-rank comparisons rejected.

Run in the isolated GPU environment:

```bash
python -m distillation.spectrum run --config distillation/configs/gce_spectrum.json
```

Recompute the CPU analysis from saved compact batches:

```bash
python -m distillation.spectrum analyze --output output/distillation/gce_spectrum
```

`spectrum.pt` contains raw gradients, H_all, H_fit, eigenvalues, fitted U_128,
and prompt split IDs. `spectrum-report.json` contains the comparisons and
intervals; `study.json` contains the requested and pinned protocols. A partial
result is useful only for its completed prompt population; inspect the status.
The spectrum depends on prompt distribution, resolution, and sampling settings;
it does not establish preference accuracy or the rank needed at full resolution.

Cloud plan: one disposable g2-standard-4 L4 in us-central1-b, 100 GB balanced
boot disk, maximum lifetime one hour with DELETE and boot-disk auto-delete.
No existing jobs/disks modified, no restart or automatic replacement, no backup.
About $0.73 maximum compute+disk+IP before tax/very small result egress, or about
$1.03 including the previous approximately $0.30 smoke check. Keep the original
$2 cumulative limit. This is a runtime cost bound, not a billing-enforced cap.

The user approved a temporary external-IP exception for only the resource below.
Restore the inherited Denied All policy after the run:
`projects/project-d7740101-852d-4c59-87c/zones/us-central1-b/instances/cs329h-spectrum-20261119`.
Approval received and the isolated VM launched at 2026-11-20 03:46:14 UTC.
See `output/distillation/gce-spectrum/launch-plan.json` for lifecycle evidence.

Sources: https://cloud.google.com/products/compute/pricing/accelerator-optimized
and https://docs.cloud.google.com/compute/docs/instances/limit-vm-runtime.

Create a standalone scientific plot after analysis:

```bash
python -m distillation.plot_spectrum --output output/distillation/gce_spectrum
```
