# Training diagnostic evidence

Start with the [three-run overview and plots](overview/README.md), [experiment interpretation](../../docs/PUBLIC_1K_RESULTS.md), and [validation notes](VALIDATION.md).

Snapshot captured: 2026-12-03T21:17:31.138404+00:00. Collection: captured_selected_files.

This bundle contains recorded reports, configurations, training/evaluation traces, and selected logs. A running status or partial JSONL prefix is a point-in-time observation, not a completed run. Weights, optimizer states, image banks, and private connection details are excluded.

| Run | Recorded status |
|---|---|
| public1k64-inputs-256-min14-dev200-fp32 | ready_for_training |
| public1k64-pres1e-2-256-min14-dev200-fp32 | complete |
| public1k64-pres5e-3-256-min14-dev200-fp32 | running |
| public1k64-dpo-cover-beta5000-lr1e-5-256-min14-dev200-fp32 | ready_for_evaluation |
| public1k64-pres1e-2-256-min14-dev200-fp32-benchmark-evaluation | unavailable |
| public1k64-pres5e-3-256-min14-dev200-fp32-benchmark-evaluation | unavailable |
| public1k64-dpo-cover-beta5000-lr1e-5-256-min14-dev200-fp32-benchmark-evaluation | unavailable |
| experiment-timings/public1k64-pres1e-2-256-min14-dev200-fp32 | unavailable |
| experiment-timings/public1k64-pres5e-3-256-min14-dev200-fp32 | unavailable |
| experiment-timings/public1k64-dpo-cover-beta5000-lr1e-5-256-min14-dev200-fp32 | unavailable |

See `manifest.json` for public and private-snapshot hashes, omissions, size limits, source-stat changes, and partial-record provenance. Original experiment fingerprints still refer to private original inputs; sanitized configurations are evidence, not directly runnable replacements.

Large JSON/JSONL files are losslessly gzip-compressed after redaction. Read them with `gzip.open(path, "rt")` in Python, or `gzip -dc FILE.jsonl.gz`. The manifest separately records compressed public hashes and redacted uncompressed hashes and sizes.

PickScore is an automatic reward. These development evaluations do not measure independent human preference. Clipping frequency alone does not establish optimizer failure; compare component gradients, actual parameter updates, and losses before/after a fixed-batch update.

A benchmark-evaluation directory can lack its own top-level status file while its checkpoint subdirectory contains a completed evaluation. The overview reads each checkpoint status and reports these separately. Timing directories likewise need no training status file.
