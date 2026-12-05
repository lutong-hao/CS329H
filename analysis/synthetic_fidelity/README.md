# Teacher-fidelity analysis

These are the latest analysis scripts for the synthetic teacher-source audit.
The training/intervention implementation is `synthetic/oracle_teacher_audit.py`.
The cloud run was active during branch preparation; the scripts require completed
and independently verified endpoint artifacts before producing final summaries.

The original output layout is
`output/synthetic-fidelity-20261205/`, with a `remote/` subdirectory for collected
endpoints and normalization/verification records. The original OT comparison is
`output/synthetic-dpo-ablation-20261205/original-ot-results.json`. Restore these
inputs before running the scripts with `SYNTHETIC_FIDELITY_OUTPUT` set to the
absolute output directory. They perform saved-data analysis, not GPU training.

The original cloud launch, collection, and verification scripts can be recovered
using `scripts/source_inventory.py restore --prefix tmp/synthetic-fidelity-cloud/`.
The restore command also requires an explicit `--output` destination.
