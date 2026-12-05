# Tiny Google Compute Engine check

Updated November 19, 2026. Billing is paid and the one-GPU quota is approved.
The isolated L4 VM launched in `us-central1-b` at 03:08:07 UTC on November 20
(7:08:07 PM Pacific on November 19). **The two-update GPU smoke check passed.** The temporary VM and boot disk
were deleted, no test disks remained in the disk inventory, and the original
inherited external-IP policy (Denied All) was restored. Estimated incremental
cost: about $0.30 before tax; this is an estimate, not an invoice.
The existing reward-model workers were inspected read-only and left running.
See `output/distillation/gce-check/launch-plan.json` for the current status.

## Observed GPU result

- Python 3.10.12, PyTorch 2.9.1+cu129, NVIDIA L4.
- Four SDXL teacher images and four original SD1.5 anchors generated.
- PickScore pooled dimension 1280; H shape 1280 x 1280; reconstruction
  from saved gradients matched exactly (maximum absolute error 0).
- Eight anchor gradients; numerical rank 8; top four retained 99.9588% of
  this tiny sample’s gradient energy. This is not a full-data spectrum estimate.
- Two finite nonzero-gradient optimizer updates; gradient norms 85.091 and
  643.781 before clipping. Peak allocated CUDA memory 7.9212 GiB.
- Exported LoRA changed between updates (squared change 0.00403397), loaded
  successfully, and generated original/adapted preview PNGs.
- The test verifies execution, memory use, gradients, and checkpoint loading;
  it does not demonstrate improved image quality or converged training.
- Runtime fixes: Python 3.10-compatible SHA256, venv creation without ensurepip,
  and the Transformers 4.57.1 vision encoder call signature.
- Local results: `output/distillation/gce-check/results/`; full H/gradients and
  setup/run logs: `output/distillation/gce-check/evidence/`.

## Existing VM inventory

Project: `project-d7740101-852d-4c59-87c`.
Existing VM: `cs329h-siglip-attention-d`, `us-east1-d`, CPU-only `c3-standard-8`.
Data/model root: `/opt/siglip-attention`.

| Present on existing VM | Location relative to root |
| --- | --- |
| PickScore weights and processor | `pretrained-geometry/models/pickscore` |
| ImageReward weights | `pretrained-geometry/models/imagereward` |
| BERT tokenizer/config | `pretrained-geometry/models/bert` |
| SigLIP weights and processor | `model` |
| 40,245 cached Pick-a-Pic image files | `overnight-data/images` |
| 512 HPDv3 images | `hpdv3-geometry/images` |
| 1,024 x 1,280 PickScore pooled gradients and spectrum | `pretrained-geometry/anchors-1024/pickscore-pooled` |
| 512 x 1,280 HPDv3 pooled gradients and spectrum | `hpdv3-geometry/results/pickscore-pooled` |

Four `train_frozen_sweep.py` workers were alive (PIDs 1171-1174). The disk had
about 13 GB free. No SDXL or SD1.5 checkpoints were found in the model/cache
locations inspected. This is an inventory of those locations, not a whole-disk
content search. No packages or files were changed on that VM.

## Isolated check and cost envelope

- New disposable `g2-standard-4` in `us-central1-b`: one NVIDIA L4 (24 GB VRAM),
  four vCPUs, 16 GB host RAM. Standard pricing avoids Spot interruption/retry costs.
- Official Google PyTorch DLVM image and a separate Python environment.
- Fresh 100 GB balanced boot disk; no existing disks attached.
- No bucket, snapshots, or reserved IP. The console retry restored its default
  service account with default API scopes; the workload does not use it.
- An inherited external-IP restriction initially blocked model downloads. The
  user approved a temporary project allowlist containing only this VM; the
  original inherited policy was restored after the check.
- **GCE-enforced maximum runtime: 60 minutes; termination action: DELETE.**
  Boot disk is also auto-deleted. The workload itself has a 45-minute timeout.
- No automatic restart, retry, or replacement instance.
- Two prompts; four SDXL images and four original SD1.5 images; geometry rank 4;
  two optimization updates; 10 denoising steps with gradients through the last 8.
- SDXL 512px / SD1.5 256px; bf16 on L4; fp16 checkpoint files reduce downloads.
- Check finite gradients/losses, explicit `H = G.T @ G / n`, orthonormal U,
  changing adapter weights, and loading the exported adapter for a paired preview.

Google's Iowa L4 machine price is about $0.7068/hour. A 100 GB balanced disk at
$0.10/GB-month adds about $0.0137/hour, and an ephemeral external IPv4 about
$0.005/hour. The one-hour subtotal is approximately **$0.73**, with substantial
room below $2 for a small result download and tax. Expected billed time may be
lower if results are retrieved and the disposable VM is deleted early.

This is a runtime-based cost bound, not a provider-enforced dollar spending cap.
Google billing budgets alone do not stop spending. Do not change region, machine,
disk, duration, or launch a retry without recalculating the cumulative cost.
Recheck pricing at launch if the setup is used on a later date. Only the new check
is covered by this estimate; unrelated existing VMs continue their normal billing.

Pricing sources: [accelerator pricing](https://cloud.google.com/products/compute/pricing/accelerator-optimized),
[disk pricing](https://cloud.google.com/compute/disks-image-pricing),
[network pricing](https://cloud.google.com/vpc/network-pricing).
Runtime guard: [limit VM runtime](https://docs.cloud.google.com/compute/docs/instances/limit-vm-runtime).

## Prerequisites and launch

For future launches, use a paid billing account and verify **GPUs (all regions) >= 1**, at least one available **NVIDIA L4 GPU**
quota in `us-central1`, and sufficient G2/global CPU quota for four additional CPUs.
The user completed the billing upgrade; GPU quota was approved through the console.
The launch script checks quotas before creating anything. Quota approval does not
guarantee physical GPU availability; a failed capacity attempt must not create
automatic replacement VMs.

From the repository root in an authenticated gcloud environment:

```bash
python3 -m distillation.build_gce_startup
bash distillation/gce_launch.sh
```

The startup script carries the small source bundle in instance metadata; it does
not need a bucket or access to the existing training VM. Public pretrained models
are downloaded on the temporary VM. The old comparison data is not needed for
this check. The PyTorch image must already have Python 3.10+ and CUDA PyTorch;
otherwise the startup fails promptly instead of installing a large new runtime.

Monitor with `gcloud compute instances get-serial-port-output` or SSH. The working
directory is `/opt/cs329h-distillation-check`. It writes `startup.log`, `exit-code`,
and (on success) `results.tgz`. Pull results/logs **before** automatic deletion.
The controller should delete the VM and its auto-delete boot disk as soon as the
check finishes or fails. If the controller disconnects, GCE still enforces the
one-hour deletion. Serial output includes the concise verification result, but
does not replace downloading the adapter/results.

This tiny run cannot support a 64/128-direction spectrum comparison: it has only
eight anchor gradients, so its empirical H has rank at most eight. The saved
large-anchor spectra remain the evidence for those earlier comparisons. A larger
generated-anchor spectrum should be a separately budgeted experiment.
