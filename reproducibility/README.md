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

## Branches retained on main

| Contributor branch | Integrated commit | Location on main |
| --- | --- | --- |
| `pickscore-distillation` | `bdbf80d` | Team synthetic experiments, preference analyses, diagnostics and paper evidence at the top level. The previous reward package is preserved byte-for-byte under [project20/reward_model](project20/reward_model/). |
| `rhuang/pickscore-geometry` | `552e3a9` | [CLIP judges and checkpoints](../reward_model/) and [PickScore geometry study](../analysis/pickscore_geometry/). |
| `lhao/training-artifacts` | `823366c` | Full training branch under [experiments/diffusion_training](../experiments/diffusion_training/), including its scripts, tests, results and teacher-image SFT baseline. |

The December 5 draft PDF is available from the historical team commit. The submission checkout holds the evidence and figure sources. The earlier `paper/reproduction_manifest.json` and review notes describe the December 5 snapshot.
