# Source provenance and recovery

`source_manifest.json` preserves original workspace-source hashes and maps each
source to the retained file or its exact Git-history version. No history was
rewritten. The previous report snapshot is commit
`2eeabab07f13afc8612e27b76ffe389733ff4e45`; the earlier comprehensive preservation
commit is `ff11ae68fe88e95aed338d339bf09f03c84ab0ca`.

```bash
python scripts/source_inventory.py verify
python scripts/source_inventory.py restore --prefix output/gpu-diagnostics-20261203/ --output restored-sources
```

Recovery writes source files only and never executes them. Use a full clone;
external datasets, model weights, and original runtime inputs remain required.
The unused legacy `restored-sources/` destination is ignored by Git.

`paper/scope_cleanup.json` records every removal for the current PDF. Shared
runtime dependencies and numerical regression tests remain. Current figure and
evidence hashes are in `paper/reproduction_manifest.json`. The imported original
CLIP reward-head implementation has its own `reward_model/source_provenance.json`.
