# Training evidence bundle

This is a **partial public collection** of recorded results. Personal filesystem roots, account names and connection targets have been replaced with portable placeholders. Private source downloads remain untouched. Public copies with redactions are explicitly identified; they are not claimed to be byte-identical originals.

## Available collections

| Collection | Source available when collected | Included files |
|---|---|---:|
| [generated-smoke](generated-smoke/manifest.json) | True | 39 |
| [generated-pilot](generated-pilot/manifest.json) | True | 44 |
| [generated-pilot-lr1e-5](generated-pilot-lr1e-5/manifest.json) | True | 44 |
| [generated-pilot-lr1e-5-pres1e-2](generated-pilot-lr1e-5-pres1e-2/manifest.json) | True | 42 |
| [generated-pilot-lr1e-5-pres1e-2-u1000](generated-pilot-lr1e-5-pres1e-2-u1000/manifest.json) | True | 44 |
| [analysis-100-vs-1000](analysis-100-vs-1000/manifest.json) | True | 3 |
| [method-audit](method-audit/manifest.json) | True | 3 |
| [scheduler-logs](scheduler-logs/manifest.json) | True | 19 |
| [sft](sft/manifest.json) | True | 1 |
| [sft-pickscore-evaluation](sft-pickscore-evaluation/manifest.json) | True | 4 |
| [sft-pickscore-analysis](sft-pickscore-analysis/manifest.json) | True | 4 |

The [local collection receipt](collection-summary.json) records the selected downloads and local file-size verification. The local archive includes final checkpoints and image data; this public bundle includes compact evidence only. The receipt does not claim remote content-hash verification.

## Provenance and availability

- Each manifest records public hashes and byte counts, private-original hashes where applicable, redaction status, derivation inputs, and missing artifacts. Embedded experiment fingerprints retain their original private-input meaning; they are not recomputed from sanitized paths.
- `input:repo/...` and `input:project/...` are portable source references. `/CLUSTER_STORAGE/...`, `/LOCAL_HOME/...` and `ACCOUNT@CLUSTER_HOST` are placeholders, not usable access credentials. No public mapping to private paths is provided.
- `summary.md`, `training.csv`, and metrics charts are derived convenience files where missing from the original run. Extracted geometry/evaluation reports are labeled DERIVED. Numerical experiment values are unchanged by privacy edits; numeric scheduler job IDs are the explicit identity-metadata exception and are replaced with `JOB_ID`.
- Missing resolved configurations, environment snapshots, data manifests, stage records and logs remain missing. Saved training configurations retain their original filenames but may contain redacted paths.
- Checkpoints, tensor banks and full image datasets belong in a separate private archive. Local absence does not establish remote absence, and recorded external references are unverified placeholders.

## Interpretation

OT runs use 256-pixel/10-step sampling; the saved SFT evaluation uses 512-pixel/30-step images and a different preprocessing path. Their effect sizes are not a controlled method comparison. Training curves change prompts/noise at each update; scalar loss ratios do not establish gradient balance. PickScore is automated, and reused validation results are development evidence. Synthetic controls do not prove a cause of image-level results.

## Reproduction

[Packaging script](../../scripts/package_training_artifacts.py) and [privacy transformations](../../scripts/artifact_privacy.py) build public bundles without changing source runs. Use `python scripts/package_training_artifacts.py --project-root /path/to/project --output /path/to/NEW_bundle`. Never package a source directory while its download is in progress.

Portable analysis entry points: [run comparison](../../scripts/compare_training_runs.py) and [synthetic objective controls](../../scripts/synthetic_transport_probe.py).
