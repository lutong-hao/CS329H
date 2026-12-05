# Source inventory and cleanup

`source_manifest.json` maps local research sources to their published paths and
SHA-256 hashes. Identical copies share one canonical file. The full preservation
commit is `ff11ae68fe88e95aed338d339bf09f03c84ab0ca` on this branch.

The working tree omits old runtime copies, superseded figure builders, duplicate
tests, and one-off VM launch/retry/monitoring/cleanup scripts. Their unique source
is preserved in that commit and remains recoverable. Current regression tests
are retained because they check numerical derivatives, sampling, checkpoint
restoration, geometry, and analysis statistics.

```bash
# Verify every inventoried source against its working-tree or historical copy.
python scripts/source_inventory.py verify

# Recover original sources beneath a new destination, without executing them.
python scripts/source_inventory.py restore \
  --prefix tmp/subspace-repeat-cloud/ --output restored-sources
```

Restore requires this branch's Git history, so use a full clone. Existing files
are never overwritten with different content. Sources adapted for portability
retain both their original source hash and their published hash.

Downloaded third-party libraries, virtual environments, compiler/Python caches,
raw datasets, model tensors, and unresolved merge-marker files are excluded.
Merge-marker exclusions are listed explicitly; valid historical source versions
are retained from the corresponding completed source snapshots. The unrelated
unfinished merge in the original local checkout was not modified.

The second submission review removes another 64 files from the working tree.
It drops retired VM wrappers and services, stale results/planning pages,
superseded figures and draft bookkeeping, and the unused 40 MB parameter archive
from the original single-split head benchmark. The repeated-CV fold predictions,
prompt-level statistics, 608 DPO endpoint records, and current figure inputs
remain. File-level reasons are recorded under `cleanup_reviews` in the inventory.

Data-dependent `preference/smoke_*` checks and the validation-selected test-set
evaluator are retained: they exercise resume and evaluation behavior rather than
temporary experiments. Scientific training, geometry, and ablation implementations
remain in their original module locations.
