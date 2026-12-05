# Pick-a-Pic reward models

Semantic interpretation pilot: [protocol and commands](SEMANTIC_GEOMETRY.md),
[starter concept pairs](semantic_concepts.json), and
[analysis tool](semantic_geometry.py). The [cloud PickScore control](../output/preference/semantic-cloud-pilot/RESULTS.md)
completed with real embeddings for eight concepts and 512 prompts. Numerical
checks pass; visual validation and trained-head interpretation remain pending. Existing pooled/token
geometries cannot be directly combined with projected CLIP text directions.

## Training stopped at the user's request

On November 22 at 20:35 PST (`2026-11-23T04:35:09Z`), all three workers were
gracefully paused. Full `last.pt` files were loaded and verified to include
weights, optimizer state, RNG, configuration, and history at the reported steps:
continuation 11,988; standard fresh 11,988; strong fresh 11,627. Each `best.pt`
and epoch 1–4 checkpoint was also verified present. Data was synced before
`sudo shutdown -h now`; the VM closed the SSH connection. Cloud Console
requires CMU sign-in, so provider-side stop status and other VM status could
not be verified in this check. No disks, model files, or VM resources were deleted.

The full remote receipt is `/mnt/pickapic360k/train-360k-v1/user-stop-receipt.json`.
A local summary is `output/preference/train-360k-v1/user-stop-receipt.json`.
Best saved validation accuracy is 66.58% for continuation, 68.03% for standard
fresh, and 67.58% for strong fresh (selected by lowest scheduled validation BCE).
Persistent disks retain the files while the VM is stopped; storage remains billed.
The configuration and running-history sections below describe the prior session.

## 360k training: three parallel eight-epoch runs

All three runs use **360,000 training comparisons**, the unchanged 6,000
validation / 2,000 test split, and the same **9,925,378-parameter** reward head
on frozen SigLIP2 features. Each run has **eight epochs**, effective batch
**128**, microbatch 8, and **22,504 updates** (2,813 per epoch).

| Run | Initialization | Base LR | Dropout | AdamW matrix weight decay |
| --- | --- | --- | --- | --- |
| `continue-final-lr1e-5` | Lowest-LR previous final checkpoint; stronger regularization after step 5,125 | 1e-5 | 0.40 | 0.20 |
| `scratch-lr3e-5` | Fresh seed-329 weights and AdamW | 3e-5 | 0.10 | 0.02 |
| `scratch-lr3e-5-reg` | Identical fresh weights to the other scratch run, fresh AdamW | 3e-5 | 0.20 | 0.10 |

Vector parameters remain exempt from weight decay. All runs share the data order,
100-update warmup, cosine schedule, and evaluation protocol. The continuation's
source is `lr-1e-5/last.pt`, step 1,876, verified against `epoch-04.pt`; the
expanded-data LR schedule restarts while retaining the source AdamW moments.

Run root: `/mnt/pickapic360k/train-360k-v1`. Production code for the three-run
configuration is isolated in `code-v3-phase`; earlier code and source
checkpoints are retained. Original preflight passed full feature coverage,
parent-cache equality, pair swapping, nonzero updates, and exact checkpoint
resume for both initializations. The regularized variant additionally passed
identical initial weights/evaluation logits, dropout-module checks, its actual
AdamW weight decay check, and exact interrupted/resumed weights, optimizer, and
RNG state. Receipts are in `preflight-regularized-v2/` on the VM.

The first two production runs launched at 01:10 PST on November 21. They were
later gracefully checkpointed at **step 70** to add the third run and extend the
VM runtime. The activation receipt confirms both full checkpoints match their
reported steps and retain dropout 0.10 / weight decay 0.02. The third run uses a
new W&B ID and fresh initialization; smoke checkpoints never initialize production.
All three production workers launched at **01:43:13 PST on November 21**.
The current VM IP is `34.26.172.94` (ephemeral). The checkpoint/shutdown deadline
is **November 24, 17:32 PST** (`2026-11-25T01:32:02Z`), ten minutes before
the native 88-hour limit.
Verified all three were updating and their training metrics were present on the
W&B server at `2026-11-21T09:49:15Z`: continue-final-lr1e-5 step 96, scratch-lr3e-5 step 96, scratch-lr3e-5-reg step 5. No OOM failures.

The VM is `c3-standard-8` (8 vCPUs / four physical cores, 32 GB), with **three
workers and two CPU threads per worker**. A live third-worker probe increased
CPU activity from approximately 32% to 59%, left 23 GiB memory available, and
slowed production updates from 11.48 to 13.11 seconds (14%). The estimate for
three runs is **83–85 hours**, approximately 10.5 hours per epoch, subject to
sustained throughput. The configured new session window is **88 hours**, capped
at **$35.48 compute**; earlier compute and separately approved persistent storage
are additional. Final live IP, deadline, and verification are in the local
`output/preference/train-360k-v1/launch.json` receipt.

W&B project: <https://forge.coreweave.com/wandb/egarcial-cmu/329h>, group
`siglip2-10m-360k-b128-e8-20261120`. Run IDs: continuation phase `2577906cb8e1`
(previous phase `86bda784442d`),
scratch `3fc12022d12b`, regularized scratch `c14d0d04e52e`. Online initialization
is required before optimizer updates. Full validation runs initially and every
epoch; checkpoints save every 50 updates and at evaluation boundaries. The
supervisor waits for **all three runs**, then evaluates the validation-selected
winner once on the unchanged test set. Existing data, feature caches, and source
checkpoints are mounted read-only in the worker service.

The launcher is `run_expanded_training.sh`, with services `cs329h-train360k`
and `cs329h-train360k-workers`. These survive SSH disconnection. The VM stops
after completion/failure, with checkpointing before the bounded deadline. Old
startup scripts remain masked.

Checkpoint retention was added on November 21 without restarting training.
`cs329h-checkpoint-archive.service` preserves an immediate full snapshot of each
run, then full checkpoints at every **500 updates**, epoch boundaries, and the
final observed save. These include weights, optimizer, and RNG state and are
retained at `/mnt/pickapic360k/train-360k-v1/checkpoint-archive/<trial>/step-NNNNNN.pt`.
`checkpoint-archive/index.json` records exact steps and SHA256 hashes. The
archiver pins completed `last.pt` files using hard links; training atomically
replaces `last.pt`, so later saves do not change archived snapshots. It polls
only changed files, uses one thread, and is capped at 20% of one CPU and 1 GiB RAM.
A systemd dependency starts the archiver with future launches of the worker
service. The existing every-50-update rolling save remains unchanged. This
retention begins now: earlier overwritten checkpoints, including step 2,000,
are not recoverable from these files. Approximately 15–18 GiB will be retained
across all three eight-epoch runs; this fits the existing disk allocation.
 Check `supervisor-progress.json`, each
`trials/*/progress.json`, `wandb-status.json`, and W&B for live progress.

Earlier preparation did not launch production: at 00:58 PST on November 21 the
VM had been idle about 15 hours, costing roughly $6 in compute. That history is
preserved in local launch receipts and is separate from the current session.

### Manual validation check, November 21 at 14:28 PST

Pinned the latest complete checkpoints at 14:21:42 PST and evaluated all three
on the same 6,000 validation pairs, with dropout disabled and the same two-thread
CPU BF16 inference as production. Training continued with its original process.

| Run | Saved step | Validation accuracy | Validation BCE |
| --- | ---: | ---: | ---: |
| Continuation, 1e-5 | 3,500 | 65.55% | 0.640069 |
| Fresh, 3e-5 | 3,500 | 66.42% | 0.634533 |
| Fresh, stronger regularization | 3,350 | 67.28% | 0.614236 |

For comparison, epoch-1 accuracies were 66.58%, 66.87%, and 66.60%, respectively.
These manual results do not replace the live training processes' epoch-based
`best.pt` state or W&B streams. The exact full checkpoints, per-pair predictions,
and report are retained on the VM under
`/mnt/pickapic360k/train-360k-v1/validation-checks/20261121T222142Z/`.
The local report is
`output/preference/train-360k-v1/validation-checks/20261121T222142Z/report.json`.
The separate 2,000-pair test set was not evaluated.

### Manual validation check, November 21 at 19:38 PST

Repeated the same full 6,000-pair validation evaluation on the latest complete
checkpoints pinned at 19:32:06 PST. All three training runs continued with their
original supervisor process. No test-set evaluation was performed.

| Run | Saved step | Validation accuracy | Validation BCE | Accuracy change since prior manual check |
| --- | ---: | ---: | ---: | ---: |
| Continuation, 1e-5 | 5,000 | 65.88% | 0.640397 | +0.33 percentage points |
| Fresh, 3e-5 | 5,000 | 67.02% | 0.618399 | +0.60 percentage points |
| Fresh, stronger regularization | 4,750 | 67.72% | 0.629016 | +0.43 percentage points |

The regularized snapshot has the highest accuracy in this check; the ordinary
fresh snapshot has the lowest BCE among these latest snapshots. Regularized BCE
increased from 0.614236 at step 3,350 despite its accuracy improvement.
Full checkpoints, predictions, and the report remain on the VM under
`/mnt/pickapic360k/train-360k-v1/validation-checks/20261122T033206Z/`.
Local report: `output/preference/train-360k-v1/validation-checks/20261122T033206Z/report.json`.
These independent evaluations do not overwrite the live training runs' epoch-based
best-checkpoint state or W&B streams.

### Continuation regularization change, November 21 at 19:53 PST

At the user's request, continuation switched from dropout 0.10 / matrix weight
decay 0.02 to **dropout 0.40 / matrix weight decay 0.20** after update **5,125**.
This exceeds the fresh regularized run's 0.20 / 0.10 settings. The continuation
retains its weights, AdamW moments, RNG, data position, validation history, best
checkpoint, base LR 1e-5, and existing cosine schedule. Eight epochs remains the
total target, rather than eight additional epochs. A separate W&B phase records
the change: <https://forge.coreweave.com/wandb/egarcial-cmu/329h/runs/2577906cb8e1>.

Because the supervisor owns all workers, the group was gracefully checkpointed
and resumed: continuation and fresh at step 5,125, regularized fresh at 4,881.
The two fresh runs retained their settings, W&B IDs, and exact full checkpoints.
The VM did not restart; its deadline and cost cap are unchanged. All three were
verified advancing with online W&B connections after the switch; no OOM events.

Full pre-change checkpoints and configuration receipts are retained on the VM
under `phase-transitions/20261122T035324Z/` in the run root. The local receipt is
`output/preference/train-360k-v1/very-strong-phase-receipt.json`. The isolated
preflight proved state preservation and bitwise-equal full checkpoint state
after two uninterrupted updates versus an interrupted/resumed pair of updates.
Production resumes from its own latest checkpoint, not the preflight result.
Existing best checkpoints may still refer to the earlier phase; stronger
regularization has not yet undergone its next full validation.

### Manual validation check, November 21 at 22:49 PST

Evaluated the latest full checkpoints pinned at 22:42:58 PST on all 6,000
validation pairs. Dropout was disabled for evaluation. The training supervisor
remained PID 41483, and all three runs advanced without restarting.

| Run | Saved step | Epoch | Validation accuracy | Validation BCE | Change since prior manual check |
| --- | ---: | ---: | ---: | ---: | ---: |
| Continuation, very strong regularization | 5,900 | 2.10 | 64.98% | 0.683691 | -0.90 percentage points |
| Fresh, standard regularization | 5,900 | 2.10 | 66.32% | 0.669573 | -0.70 percentage points |
| Fresh, strong regularization | 5,626 | 2.00 | 67.58% | 0.614513 | -0.13 percentage points |

The continuation checkpoint includes 775 updates after the regularization
change. Its accuracy and BCE are worse than the prior manual snapshot, so this
check does not demonstrate a benefit from the change. The strong fresh run leads
these snapshots on both metrics, but is at an earlier step. Its result exactly
matches the scheduled evaluation of that same step-5,626 checkpoint. The standard
fresh run's saved epoch-two checkpoint scored 68.03% with BCE 0.614085, better
than its newer step-5,900 snapshot. Earlier checkpoints remain retained.

Report: `output/preference/train-360k-v1/validation-checks/20261122T064258Z/report.json`.
Full pinned checkpoints and predictions remain in the corresponding directory
under `/mnt/pickapic360k/train-360k-v1/validation-checks/` on the VM. The test set
was not evaluated; manual results do not replace live best-checkpoint tracking.

## Completed: 300k additional random comparisons

The expansion completed successfully on **November 20 at 08:34:06 AM PST**,
about 5 hours 52 minutes after launch and ahead of the eight-hour target.
All 300,000 additional comparisons are materialized, giving **360,000 training
pairs**, with the existing **6,000 validation and 2,000 test pairs unchanged**.
The final audit passed decoded-pixel, UID, prompt, and duplicate-pair checks.
Seed: 329360. Forty excluded candidates were replaced from the same ranked
random sample. The parent manifest hash is unchanged.

All ten eight-thread feature workers exited successfully. Completion flags
were checked directly: **367,313/367,313 new image features** and
**17,935/17,935 new text features** are complete. Both launcher exit codes are
zero and `/mnt/pickapic360k/run/complete` exists. The final manifest SHA256 is
`e83906145b67a801e5f1b76532c92f3baebca376c301138026d090ef543e4e42`.
Existing datasets, feature caches, checkpoints, and geometry outputs are
unchanged. This job prepared data/features; it did not train a new reward head.

Artifacts are retained on the 1,200 GB data disk attached to
`cs329h-siglip-attention-d` in `us-east1-d`:
- Dataset and audit: `/mnt/pickapic360k/run/data/`.
- New cache shards: `/mnt/pickapic360k/run/cache/worker-*/`.
- Cache index/status: `/mnt/pickapic360k/run/cache/`.
- Controller log: `/opt/siglip-attention/expand-360k-v1/session.log`.

The job used `c3-standard-88` (88 vCPUs, 352 GB RAM) and automatically stopped
the VM around **08:36 AM PST**. Estimated main-session compute was about **$26.33**,
excluding earlier setup, the brief verification boot, and disk retention.
The approved additional disk retention is approximately $120/month while retained.
The disk has about 517 GiB used and 664 GiB available.

A brief verification boot at about 09:46 AM PST retrieved the audits,
completion flags, timestamps, and manifest hashes; shutdown was requested
immediately afterward and Cloud Console confirmed it stopped. The native maximum runtime is now **15 minutes** from
that inspection boot. Startup scripts remain masked and the completed job
must not be restarted for inspection. Any future production session needs an
appropriate new bounded runtime. The last inspection IP was `35.237.45.70`
(ephemeral; recheck after starting).

Local receipts: `output/preference/expand-360k-v1/check-20261120/status.json`,
`completion-verification.txt` in that directory, plus `dataset-audit.json`,
`cache-status.json`, and updated `launch.json` in the expansion output directory.

## Previous sweep: four learning rates, 9.93M transformer, four epochs

The November 19 request to increase batch size and sweep learning rates launched
under `/opt/siglip-attention/transformer-10m-sweep-v1`. The user shortened the
target from ten to **four epochs before production training began**. Four fresh,
identically initialized 9,925,378-parameter heads run concurrently on the existing VM, upgraded at the user’s request to
`c3-standard-8` (8 vCPUs, 32 GB RAM). Four trials each use one CPU thread, an effective batch of **128
comparisons**, and microbatches of 8. Learning rates are **1e-5, 3e-5, 1e-4, 3e-4**;
all other training settings and data order are shared. A 100-update warmup is
followed by cosine decay to 10% of peak over the complete four-epoch target.
There are **469 updates per epoch, 1,876 per trial, and 240,000 comparison
presentations per trial**. All 60,000 training pairs appear once per epoch.

The head retains two learned-query resampler blocks and 64 visual latents, with
width 256, eight attention heads, three bidirectional image/text fusion blocks,
SwiGLU width 1024, RMSNorm, dropout 0.1, and the learned native-score residual.
The encoder is frozen. The existing 60k/6k/2k split and complete original/expanded
feature caches are reused read-only. No new extraction or storage expansion was
needed. The common initialization SHA256 is
`5292db7d9f297f233e9f2bf92bf734e1160c2839aa6c5be795d2fbc01a47e065`.

Metrics are sent to **egarcial-cmu/329h** in W&B, group
`siglip2-10m-b128-e4-20261120`:
<https://forge.coreweave.com/wandb/egarcial-cmu/329h>.
Run IDs, settings, and launch details are saved locally in
`output/preference/transformer-10m-sweep-v1/`. W&B 0.31.0 and its dependencies
are isolated in this run's `vendor` directory; the previous experiment environment
was not upgraded. Credentials are held in an owner-readable file outside experiment
artifacts and are never stored in configuration or logs. Logs contain scalar
metrics and configuration; image/token data and model weights are not uploaded.

Every update records training loss/accuracy, learning rate, gradient norm, and
timing. Full 6,000-pair validation is measured at initialization and each epoch.
A fixed, seeded 2,048-pair training subset is evaluated with dropout disabled at
initialization, half-epochs, and epoch boundaries. Checkpoints preserve optimizer
and RNG state every 50 updates and at evaluation boundaries, plus each epoch's
head weights and each trial's best validation checkpoint. The best validation-BCE
checkpoint across the whole sweep is selected before one evaluation on the unchanged
2,000-pair test set. The previous 55.77M/3.16M checkpoints and all geometry results
are protected by the job's read-only mount configuration.

Four concurrent one-thread workers with microbatch 8 achieved about **14.06 seconds
per 128-pair update per worker**, or **36.4 pairs/second aggregate**. This was faster
than four workers with microbatch 16 or two two-thread workers. The short benchmark underestimated sustained memory usage: the initial four-worker
launch on 16 GB hit the cgroup limit during validation before any optimizer update.
A two-worker recovery was gracefully checkpointed. At the user's request the same
VM was upgraded to **32 GB RAM, c3-standard-8**, keeping its eight vCPUs and disk.
Four-worker concurrency is restored, with an estimated **8–9 hours** for the sweep.
The initial deadline is **2026-11-20 12:43:56 UTC / 04:43:56 AM PST**, with a
12-hour session bound and shutdown 15 minutes after completion/failure. The native
24-hour VM cap remains. Google lists the upgraded compute at $0.403216/hour; including the existing
240 GB disk ($24/month) and $0.005/hour external IPv4 allowance,
the 12-hour session plus shutdown grace is approximately **$5.40**, within the existing
$40 authorization. The retained 240 GB disk and its existing charges are unchanged.

Service: `cs329h-frozen-10m-sweep.service`; worker group:
`cs329h-frozen-10m-sweep-workers.service`. The service is not enabled at boot.
The launcher is `run_frozen_sweep.sh`; the supervisor is `run_frozen_sweep.py`.
All states are resumable with the same settings and a newly bounded deadline.
Check `supervisor-progress.json`, each `trials/lr-*/progress.json`, and W&B.
The post-upgrade IP is `104.196.45.239` (ephemeral; recheck after a restart).

Preflight checks passed image-pair swap, padding invariance, prompt/image
sensitivity, both cross-attention gradient paths, and microbatch gradient
equivalence. A 32-pair memorization test reached 100% accuracy and BCE 0.05705
after 15 updates. Interrupted/resumed training reproduced uninterrupted head
weights, optimizer tensors, and RNG state exactly. These diagnostics used separate
fresh models and never initialized the production trials.

## Completed expansion: 60k frozen-encoder training comparisons

The November 19 request to use more images completed under
`/opt/siglip-attention/large-frozen-60k-v1`. Frozen-feature extraction started
at approximately 09:53 UTC and completed at 19:17:59 UTC, followed by head
training. All 1,875 updates / 60,000 comparisons completed at 22:05:04 UTC;
final validation and test evaluation completed successfully afterward. The user
approved the storage expansion and raised the session budget to **$40**.
The VM is now `c3-highcpu-8` (8 vCPUs / 4 physical cores, 16 GB RAM), with a
240 GB balanced disk. The last results-retrieval IP was `35.231.211.99` (ephemeral;
check the Console before connecting after another start). Other VMs were stopped
when inspected; no other workloads were changed for this upgrade.

Selected best checkpoint: **step 1,875**, validation BCE **0.61273265** and
accuracy **66.0333%** on 6,000 pairs. Before expanded-data training, validation
BCE was 0.61822712 and accuracy was also 66.0333%. Final selected-checkpoint
test BCE is **0.60600311**, with **66.70% accuracy** on 2,000 pairs, compared
with 64.95% for the original 3.16M head (+1.75 percentage points). Test pair IDs
were verified identical. This comparison changes both head size and training
data and does not isolate the architecture effect. No additional epoch is queued.
Final reports, validation/test predictions, full training history and loss plots
are saved locally under `output/preference/large-frozen-60k-v1/results`.
Best checkpoint SHA256:
`b3906fb1a14aa0d2121755cb37b7265dbbbd5fcb72612dd14d2acff09ce1ae4f`;
optimizer/RNG checkpoint SHA256:
`afbba36da3966d939215a34da6ba5f0d9410ffad55052b76b09a57aecb5d1afb`.
Both weights and the full feature cache remain on the persistent disk.

The November 19 checkpoint audit is saved locally and remotely under
`large-frozen-60k-v1/checkpoint-audit-20261119`. It independently reevaluated
the immutable warm start and final checkpoint on the same 6,000 validation
pairs and a uniformly sampled fixed 4,096-pair training subset (seed 20261119),
with dropout off and production BF16 forward passes. No test data were used.
All saved final validation predictions and both logged validation losses were
reproduced exactly (float32 loss reduction tolerance). On validation, 460
decisions flipped: 230 wrong-to-right and 230 right-to-wrong, explaining the
identical 66.0333% endpoint accuracies. Fixed-training loss improved from
0.62976933 to 0.60693365 and accuracy from 65.6738% to 67.0166%. Native SigLIP
alone scores 58.4333% on this validation set; the learned head contributes.
55,770,585 of 55,770,626 parameter values changed. All 171 optimizer states
record 1,875 updates; the only unchanged tensor is the scalar output bias,
which cancels in pairwise reward differences. Final best and last head weights
are identical because the final update has the lowest validation BCE.

The audit supports modest learning, with no duplicated-checkpoint/reporting
bug and no large train/validation gap. It does not establish a meaningful
generalization improvement or prove the learning rate is optimal. A descriptive
paired bootstrap over 1,471 validation prompt clusters gives a 95% interval
of [-0.01136, +0.00083] for final-minus-initial BCE; it does not account for
checkpoint selection. The one-epoch schedule peaks at 5e-5 after 50 updates
and decays to 5e-6. A multi-epoch continuation should explicitly set its
schedule, retain optimizer state, and track the fixed training subset alongside
validation. The requested continuation was held when the user asked to
investigate the matching endpoint accuracy; no new training was launched.
Audit implementation: `audit_frozen_checkpoints.py`. Source weights, cache,
training results, and all geometry results were read-only during the audit.

The existing `large-attention-v1/data` manifest contains 60,000 training pairs
(105,635 unique training images), 6,000 validation pairs and the unchanged
2,000 test pairs. The original 18k/1.5k/2k memberships remain prefixes of their
respective splits. Dataset validation checks prompt, image and UID separation.
The manifest SHA256 is
`498f0fe9a890a66cb218421474b20bb34c0a6a91303a99bf8eaad80a5b5d355b`.
This provides 3.33 times the training comparisons and 3.05 times the training
images of the paused 18k run; it is no longer a matched-data capacity comparison.

`train_large_frozen.py --expanded --init-checkpoint PATH` retains the 55,770,626
parameter transformer and frozen original SigLIP2. The initialization is a
separate immutable copy of the selected step-600 checkpoint, SHA256
`13ea8381644d3a0c8bba932d16c4f4f238394d4a007ab11a39606badc3b98ba3`.
Only head weights are warm-started; optimizer and schedule start fresh at
LR 5e-5, batch 32, microbatch 2, 50-step warmup and cosine decay. Initial target
is one pass (1,875 updates), with full 6k validation every 200 updates and at
the epoch/session end, and optimizer/RNG checkpoints every 20 updates. Test
evaluation occurs only when the expanded training target completes.

`large_attention_cache.py` reuses the original read-only 52 GB token cache and
stores missing tokens separately. It needs 76,854 additional image entries
and roughly 16.8k text entries across training/validation; all raw JPEGs are
already present. The added cache requires about 105 GB decimal (98 GiB).
An available-space check rejects allocation without a 5 GiB reserve. Each
extraction batch is flushed before its completion flags are committed, so
interrupted extraction can resume without discarding completed rows. The
encoder is released before cached-feature head training begins. Progress is
in `cache/progress.json`, `results/phase.json`, `results/progress.json` and
`train.log`. Original model and geometry directories are read-only to the job.

The first real-image smoke test extracted 133 new images in 129 seconds and passed
pair-swap sign, padding invariance, prompt/image sensitivity, nonzero
cross-attention gradients, validation/test paths and checkpoint restoration.
Two training updates took 5.99 and 5.75 seconds. After upgrading to 8 vCPUs,
the same 133 new images took **62.11 seconds** (2.07x faster) and two updates
took 4.55 and 4.18 seconds. The second smoke test also passed all functional
checks, validation/test paths and checkpoint restoration. These tiny test
accuracies are pipeline checks, not generalization estimates. Allow about
10–11 hours for full feature extraction and about 3 hours per expanded epoch
including validation/checkpointing; actual throughput may vary. Extraction
uses 8 threads and training uses 4. The source checkpoint is first evaluated
on all 6k validation pairs at step 0 and remains eligible for best-checkpoint
selection. Feature and optimizer checkpoints remain resumable.

Launcher: `run_large_frozen_60k.sh`; completed service:
`cs329h-large-frozen-60k-run.service`. It is not enabled at boot. It requires a
passed smoke test, explicit `storage-approved` marker, and a valid `deadline`
file. Approval is recorded in `storage-approved`. Set any future deadline no
later than the VM's native maximum-runtime stop minus a shutdown margin, and
no later than 24 hours from launch. The existing native cap is 24 hours from
the November 19 09:49 UTC boot; restart the VM if a fresh full session is
authorized and needed. Keep `google-startup-scripts.service` masked and the
old training services disabled. The launcher schedules shutdown at its
deadline or five minutes after completion/failure. `finished` is written only
if the full expanded training target completes. This marker exists and the
exit code is zero. The experiment's deadline was November 20 09:34 UTC;
completion triggered an earlier shutdown. A brief restart retrieved the final
reports, followed by another explicit guest/cloud shutdown. The five-minute
shutdown grace period blocks new unprivileged SSH logins via PAM; for future
runs, collect final reports over an already-open connection or retrieve after
a bounded restart. Do not remove the completion marker or restart training
without a new requested training continuation.

The proposed 250 GB disk hit the regional SSD quota of 300 GB because another
disk uses 60 GB. Expanding to **240 GB succeeded**, adding approximately
$9/month while retained (within the approved $10/month storage increase).
The upgraded VM, full disk and external IP cost about $0.378/hour, or roughly
$9 for a full 24 hours, below the user's revised **$40** session budget. Billing
was checked November 19 at approximately 09:34 UTC: Free trial account,
$211 welcome credit, $0 billed. Do not upgrade the billing account.

## Active replacement: frozen SigLIP2 + 55.77M transformer head

On November 19 UTC the user replaced the joint-LoRA work with a frozen-encoder
large-head experiment. `train_large_frozen.py` trains a fresh
`LargeAttentionReward` with the existing read-only `attention-cache`, without
loading an encoder or any LoRA adapters. The model has width 512, six
bidirectional cross-attention fusion blocks, eight attention heads, SwiGLU
feed-forward layers and two learned-query resampler blocks (64 visual latents
from all 576 contextualized image patches). Masked text self-attention and
pooling exclude padding. The native SigLIP score remains a learned residual.

This first capacity comparison uses the **same 18,000 training, 1,500 validation,
and 2,000 test comparisons** as the original 3.16M head. It does not claim to
train on the expanded 60k dataset. The original cache is about 52 GB and fully
complete; reusing it avoids new feature extraction and additional large disks.
Three epochs match the number of passes at the selected small-head checkpoint.
This is a matched-data comparison, not a claim that every optimizer setting is
identical: AdamW LR is 8e-5, effective batch 32, microbatch 2, weight decay .02
on matrices only, dropout .1, 50-step warmup and cosine decay. Both architectures
use pairwise Bradley–Terry/BCE loss.

Full 1,500-pair validation every 100 updates and each epoch selects the lowest
validation-loss checkpoint. The fixed 2,000-pair test is evaluated at session
end. Checkpoints include optimizer/RNG state every 20 updates and on graceful
stop; every update logs training loss, accuracy, learning rate and elapsed time.
The original 64.95% small-head test result is the reference, not a promised target.

Remote run: `/opt/siglip-attention/large-frozen-v1`. The user-requested switch
stopped the LoRA memorization diagnostic at update 4; its last fixed-set
evaluation was at update 1, so do not treat that metric as update-4 accuracy.
Its checkpoint, the passed frozen diagnostic, original checkpoints and all
geometry results remain separate and read-only to the new training process.
`preserved-before-restart.json` records hashes of important existing artifacts.

A real-cache smoke test verified prompt/image sensitivity, padding invariance,
pair-swap sign, cross-attention gradients, validation/test paths and checkpoint
restoration. Two updates took about 6 seconds each. The VM is cleanly stopped
and started to renew its native 24-hour maximum; the new root launcher imposes
an **8-hour session bound**, disables its boot service when finished, and shuts
down five minutes after completion or failure. The Python trainer reserves
the final 30 minutes for evaluation. Source: `run_large_frozen.sh` and
`cs329h-large-frozen-run.service`. A budget-limited run remains resumable but
does not automatically start another paid session.

### Checkpoint-700 geometry pause

At the user's request, this run was gracefully paused at update 700 (1.243
epochs) before any further training. `results/last.pt` includes the optimizer
and RNG state; `geometry-step700/source-last.pt` is an immutable copy. The
runner's `finished` marker denotes this bounded **session**, not completion of
three epochs. The training boot service is disabled and does not auto-resume.

`attention_geometry.py --large-head --prompts 1024 --match-anchors
/opt/siglip-attention/geometry-analysis/best-expanded/anchors.jsonl` computes
the uncentered scalar-reward gradient spectrum in the same 576×1152 image-patch
coordinates and on the exact same 2,048 image anchors as the small-head analysis.
It includes derivatives through the native SigLIP MAP pooling branch. Head
weights are fixed, dropout is disabled, derivatives use FP32 and the dual Gram
eigendecomposition uses FP64. The dense 663,552×663,552 H is never constructed.
Anchor gradients, Gram matrix, numerical derivative checks, checkpoint hash,
sample-size checks, eigenvalues, and reports are preserved separately under
`large-frozen-v1/geometry-step700/results`. The empirical rank is limited by
the anchor count; it is not an estimate of intrinsic image-manifold dimension.

Validation at update 700 was interrupted for the pause. Its separate read-only
evaluation is stored as `geometry-step700/results/checkpoint-validation.json`
and does not alter training selection/history. Use `plot_large_frozen_loss.py
--ylim 0.54 0.71 --extra-validation PATH` for the zoomed, updated plot.

To resume after review, retain the existing model/optimizer/RNG checkpoint,
remove only the session `finished` marker, ensure a valid bounded deadline,
and start the frozen-run service. Do not restart the old LoRA pipeline. The
geometry analysis has a separate one-hour VM shutdown bound during the pause.

## Previous CPU experiment: large cross-attention head and SigLIP2 LoRA

The November 18 run uses `attention_large.py`, `siglip_lora.py`,
`prepare_large_attention.py`, and `train_large_lora.py`. Its local launch record is
`output/preference/large-attention-v1/launch.json` from the repository root.
This is separate from the earlier GPU proposal described below.

The head has 55,770,626 parameters: width 512, six bidirectional prompt–image
fusion blocks, eight attention heads, SwiGLU width 1536, and two learned-query
resampler blocks with 64 visual latents. All 576 image patches enter the
resampler. Standard rank-16 LoRA (alpha 32, dropout 0.05) adapts query/value
projections in the last four blocks of both SigLIP2 encoders, adding 589,824
trainable parameters. The original encoder weights stay frozen, but its
embeddings change through the adapters. Training therefore reads raw images
and prompts on every step; the old final-feature cache is not used.

The data target is 60,000 training, 6,000 validation, and the unchanged 2,000
test comparisons. All original split memberships are retained. HPDv3 is
reserved for geometry/generalization analysis. Dataset construction checks
prompt, image-ID, decoded-pixel, and pair separation before training starts.
Validation uses official validation shards first; if those cannot supply 6,000
disjoint comparisons, additional previously unused groups are reserved from
upstream training shards before any new training rows are selected. The audit
records that count. This remains a custom held-out split, not the published
PickScore benchmark split.
The head starts afresh; the old trained attention head remains preserved.

AdamW uses head LR 8e-5, adapter LR 1e-5, effective batch 32 with microbatch 1,
50 warmup steps, cosine decay, and a maximum of four epochs. The first session
has a 22-hour wall-clock budget including data preparation and evaluation.
CPU LoRA is slow: the target dataset size does not imply one complete pass in
the first session. Evaluation throughput determines a reserved validation/test
window of at least four hours. A 256-pair validation probe runs every 80 updates;
only full 6,000-pair validation selects the best checkpoint. Checkpoints are
saved atomically every 20 updates and at normal session boundaries. Unexpected
termination can lose updates since the most recent checkpoint.

On `cs329h-siglip-attention-d`, the root queue service
`cs329h-large-lora-queue.service` waits for successful HPDv3 geometry completion,
archives the results under `/opt/siglip-attention/preserved-geometry-20261118`,
and starts `cs329h-large-lora-training.service`. The training process runs as
`gabrielvisotsky`; `/opt/siglip-attention` is mounted read-only except for its
separate `large-attention-v1` directory. Original gradient arrays remain on the
VM, with hashes in the preservation manifest; the compact archive contains
reports, Gram matrices, anchor manifests, code, and old checkpoints.

Progress is in `/opt/siglip-attention/large-attention-v1/train.log` and, after
data preparation, `results/progress.json`, `steps.jsonl`, `curve.json`, and
`resource-plan.json`. `last.pt` includes optimizer/RNG state for resumption;
`best.pt` records full-validation selection. `session-report.json` distinguishes
completion from a resumable time-limited session. Resumption needs the same
dataset, settings, and code, plus a newly bounded session deadline and VM stop
schedule. Do not restart the original attention training service.

Online training-batch accuracy was added during the first LoRA session. Earlier
updates contain loss only; do not reconstruct or label those as accuracy.
`tracking-transition/change.json` records the first update with accuracy, and
the pre-change checkpoint is retained in that directory. Accuracy is measured
before the optimizer step on the current 32-pair batch, in training mode, with
ties counting as half correct. It differs from fixed-set evaluation accuracy.
`plot_large_training.py --root RUN_METRICS_DIRECTORY` plots `steps.jsonl` and
`curve.json`, explicitly distinguishing new training accuracy from the fixed
validation probe. Within-session logging restarts reuse the original deadlines.

### Tiny overfitting diagnostic (2026-11-19 UTC)

At this stage, further full-dataset training was placed on hold at the user's
request. The step-326 test evaluation was subsequently stopped, and the user
then replaced this diagnostic with the frozen large-head run described above.
`diagnose_large_overfit.py` compares the 55.77M head with a frozen encoder
against the same freshly initialized head with zero-initialized LoRA. Both
use the same 32 balanced training comparisons (unique prompts and images),
constant head/adapter learning rates of 8e-5/1e-5, no weight decay, and disabled
dropout. This is a memorization sanity check, not a generalization benchmark
or an exact reproduction of the regularized full-training recipe.

Both arms use effective batch 32, microbatch 1, and at most 60 updates. Fixed
training accuracy/loss are measured before training, after update 1, and every
5 updates. Success requires 100% accuracy and BCE <= 0.10 on two consecutive
checks. Compare curves at matched update counts; an arm stopped by its time
budget is inconclusive. Frozen encoder features are cached exactly; the LoRA
arm recomputes features from raw inputs. A two-pair smoke run checks identical
initial logits, nonzero head and appropriate adapter gradients, no base-weight
gradients, and both forward/backward/save paths before the actual run starts.

Remote directory: `/opt/siglip-attention/large-overfit-20261119`.
`queue_large_overfit.sh` waits for the prior evaluation and its queue to exit,
then replaces their completion shutdown with the diagnostic's bounded stop.
The deadline is 90 minutes beyond the previous 22-hour session deadline,
still below the native 24-hour VM limit. The service writes only its isolated
directory and powers down after completion/failure. It never resumes the
full-dataset run. `results/{frozen,lora}/` contain curves, gradient audits,
optimizer checkpoints, and reports; `results/membership.json` records the
exact training examples. Original geometry and trained checkpoints are read-only.

Run commands in this directory on Linux. Python 3.10 or 3.11 is suitable for the pinned wheels. Use a CUDA 12.8-compatible driver for GPU training.

## Shared dataset

`bash prepare_remote.sh` writes the selected JPEGs and `data/manifest.jsonl`. It resumes from completed shard receipts. Use a dedicated data directory for each revision of the selection algorithm. The current code samples shuffled shards from the published train, validation and test splits of `liuhuohuo2/pick-a-pic-v2` at `f602d48e244a68f04e9bcb6ca2a9ed5bcb578576`. Only binary preferences with decodable images qualify. The label is 1 when the left image is preferred. Split checks cover normalized prompts, upstream image IDs, decoded pixel hashes and unordered pairs.

## Training

Install the CUDA wheels and the versions in `requirements.txt` in a dedicated environment. Use the exact same manifest and images for both machines.

```sh
python siglip.py data results/siglip
python qwen.py smoke data results/qwen
cat results/qwen/smoke/benchmark.json
python qwen.py full data results/qwen
python evaluate.py data results/comparison.json --siglip results/siglip --qwen results/qwen/full
```

The smoke run fits 128 training pairs for 128 optimizer updates, checks adapter gradients, and records measured throughput and peak GPU allocation. The full run starts afresh. The SigLIP2 cache and all prediction files record the manifest digest. SigLIP2 uses the checkpoint's 384 px processor. Qwen keeps aspect ratio inside a 448 px box before processor alignment. Both pipelines use EXIF-corrected RGB originals without random crops or flips.

## Compute Engine startup

`build_startup.py` packages the code for the standard VM creation form. For example, generate the A100 script after downloading the manifest from the L4 or data-preparation run.

```sh
python build_startup.py qwen "$(sha256sum data/manifest.jsonl | cut -d' ' -f1)" qwen-startup.sh
```

The L4 uses `g2-standard-8` with a six-hour maximum runtime and termination action **Stop**. The A100 uses `a2-ultragpu-1g` with a separately configured runtime limit. Choose a GPU image with working NVIDIA drivers, a persistent boot disk of at least 100 GB, and disable automatic restart. Each startup script writes `/opt/pickapic/job.log` and serial port 1. It saves outputs in `/opt/pickapic/results`, writes `exit-code`, and powers off on exit. The boot disk retains artifacts when stopped.

To replicate artifacts to an existing private GCS bucket, pass the same `--bucket gs://BUCKET/PREFIX` when building both scripts and supply an instance identity with object access to that location. The L4 uploads the dataset under its SHA-256 digest. The A100 downloads that dataset and checks the digest. Without a bucket, each VM independently reproduces the same selection and keeps outputs on disk. Bring the prediction files together before the final evaluation.
