# Bounded Google Cloud diagnostic pilot

## Dense-anchor timing benchmark

The revised timing run uses `distillation/configs/gce-benchmark.json`: four
training prompts and two separate diagnostic prompts, each with 64 unique cached
SDXL-family images and 128 original SD1.5 anchors. It pools teacher/student
gradient second moments with equal source mass, then averages prompts equally.
Geometry and local metric calculations use the same weights. The number of
student anchors is included in the frozen geometry protocol.

The main trainer accumulates four distinct prompts (without replacement within
each prompt-bank pass), with eight fresh student samples and 64 teacher targets
per prompt. The benchmark runs a CUDA numerical check, followed by eight real
optimizer updates; the first two updates are excluded from steady-state timings.
It records synchronized teacher encoding, student anchor generation/encoding,
full update wall time, parameter movement and peak CUDA memory. The model remains
256px, ten DDIM steps, gradients through the final eight, BF16, LoRA rank eight.
This small timing subset does not establish convergence or full-bank subspace
stability. It does not automatically start longer training.

When L4 capacity is unavailable, the launcher accepts `n1-standard-4` as its
sixth argument and attaches one T4. The benchmark then uses FP16 with gradient
scaling, retains the CUDA numerical gate, and records GPU model and precision
in the throughput report. T4 timings must not be presented as L4 measurements.

Prepare a local unlabeled manifest with four `train` and two `heldout` records,
64 images each, and an `images/` directory. The payload builder verifies distinct
UIDs and decoded pixels across all records before packaging:

```bash
python -m distillation.build_gce_pilot --benchmark \
  --data output/benchmark-input --output benchmark-payload.sh
```

Use the existing bounded launcher and collector. The three-hour VM deletion
limit remains in force, including failures or a disconnected browser. The $10
budget is a ceiling; this first measurement is bounded to approximately $2.12
of on-demand L4 compute plus disk/IP and transfer charges. Do not interpret the
outer cap as a forecast of useful training time. `output/throughput-report.json`
is emitted only after successful, finite updates with nonzero parameter changes.

The sections below describe the earlier two-image diagnostic pilot, which remains
available separately.

This pilot is separate from long training. It uses the Pick-a-Pic pinned revision
already specified by `distillation.comparisons`: 64 training prompts and 8 held-out
prompts, two SDXL-family images per prompt. The held-out prompts are excluded from
fitting rank-64 geometry. Balanced geometry uses two teacher and two original
student anchors per prompt. This is a small diagnostic subset, not the previous
four-image Stanford teacher corpus or a final quality evaluation.

Seven controls use the same two fixed training prompts and initialization:
two/four student samples crossed with preservation weights 0, 0.001, 0.01,
plus direct PickScore optimization. Each requests 20 updates at learning rate
1e-5, clipping threshold 1, BF16, checkpointing on, 256px and 10 DDIM steps,
backpropagating through the final 8. The first control also runs numerical probes.
The direct-reward control runs second. Global/mixture/Euclidean and the full
precision/checkpointing matrix remain in the full suite for a later run.

The suite stops on failure or deadline and preserves partial logs. These short
same-prompt experiments cannot establish held-out image quality. An omitted
independent evaluator is explicit in the pilot config; longer model selection
must restore independent evaluation and run the held-out protocol.

## Budget and lifecycle

One `g2-standard-4` L4 in `us-central1-b`, 150GB balanced disk, no service account.
The selected official image requires at least 100GB; the additional space is for
downloaded weights and results. The launcher verifies free SSD quota before
creating resources. No existing disks are resized or removed.
The November 29, 2026 [Google price table](https://cloud.google.com/products/compute/pricing/accelerator-optimized)
lists $0.706832276/hour for this VM. Three hours is $2.12 compute; allow about
$0.10 for disk/IP, $0.25 for small result transfers, and additional tax margin.
The target is below $5 incremental spend, excluding existing project resources.
This is a runtime bound, not a billing-account dollar cap.

GCE independently deletes the VM and boot disk after three hours. The startup
workload has a 150-minute timeout (including downloads and geometry), and the
diagnostic suite has its own 75-minute timeout. There are no automatic replacement
VMs, long training, reservations, or paid storage buckets. A controller must collect
`results.tgz` before expiry, then delete this disposable VM early. If collection
fails, the cost bound takes priority over retaining the disposable disk.

The existing project denies external IPs and has no Cloud NAT. Before using the
launch script, obtain approval for a temporary exception allowing ONLY the new
VM's resource path. Preserve the original project policy and restore it after
collection or failure. Never change organization-wide policy. The launch script
adds VM-tagged rules allowing SSH from IAP only and denying other ingress ahead
of the default network's broad SSH/RDP rules. Remove the two pilot rules after
deleting the VM. No existing instances are started or changed.

## Prepare before paid time

In Cloud Shell, clone the pushed branch at a fixed commit into a fresh directory.
Install only `numpy`, `Pillow`, and `datasets` into a small CPU environment, then:

```bash
python -c "from distillation.comparisons import data; data('output/source', 64, 8)"
python -m distillation.build_gce_pilot --data output/source/data --output pilot-payload.sh
```

Data selection imports no PyTorch or model code. Verify the selection JSON and
image hashes before creating a VM. The payload includes these images and source
code; it is transferred through IAP, not placed into size-limited VM metadata.
Resolve a current official image from family
`pytorch-2-9-cu129-ubuntu-2204-nvidia-580`, then pass the explicit image name:

```bash
bash distillation/gce_pilot_launch.sh PROJECT us-central1-b NEW_VM IMAGE pilot-payload.sh
```

The GPU image must already provide CUDA PyTorch. Installation constraints preserve
its torch/torchvision versions. Public model revisions are pinned before geometry
and cached before offline diagnostic execution. Collect startup logs, environment,
geometry reports, suite report, each control's report/train/evaluation logs, and
final adapters. Inspect errors, numerical probes, clipping, parameter movement,
loss/reward changes, and diversity before deciding on longer training.

CPU validation on this change: 111 tests passed, including timeout/failure stops,
shared control initialization, and actual export/reload of updated tiny-model
LoRA tensors. This does not establish CUDA runtime compatibility or GPU stability.
