# Validation at publication

- Local CPU suite: **564 tests, no failures, one skipped** (30.962 seconds). The skipped case requires optional PyArrow, which is absent from that local environment. Runtime: Python 3.12, PyTorch 2.8.0, ARM CPU; model downloads disabled.
- After the packaging cache optimization, all **19 artifact-handoff tests** passed again. They cover dictionary-key redaction, collision detection, numerical preservation, bounded capture, and hash verification.
- The **seven clipping-diagnostic CPU tests** also passed in the cluster environment (181.964 seconds including startup/import overhead). These validate saved Adam-state continuation, branch independence, RNG restoration, replay accumulation, and failure restoration; they do not replace the real-model GPU diagnostic.
- Python parsing and Bash syntax checks passed. The eleven imported scientific modules used by the isolated diagnostic were byte-identical to production when checked.

The separate real-model clipping diagnostic was submitted on an A6000 with a two-hour limit, using the completed preservation-0.01 checkpoint at update 200. Thresholds 1, 5 and 10 restore the same adapter and Adam state, and threshold 1 is repeated. No result from that GPU diagnostic is included in this snapshot. The preservation-0.005 production job was left running because its only saved checkpoint was update 10.

The additional cluster CPU sweep completed **549 tests in 337.495 seconds: one failure and seven skips**. Its only failure was a Mac AppleDouble metadata sidecar in the temporary code archive, which the shell-syntax test treated as an executable script. Four verified metadata sidecars were removed from that isolated copy; no scientific source or production files were changed. All seven cluster-profile tests then passed (1.700 seconds). No other cluster failures occurred. The seven skips concern adjacent-project fixtures absent from the isolated code copy; the PyArrow case skipped locally was exercised on the cluster. This records the original sweep and the targeted successful rerun, rather than claiming an additional full-suite rerun.

Reproduce the CPU suite with a working project environment:

```bash
python -m unittest discover -s tests
```

The evidence bundle verifies SHA256 and byte counts for every captured file, records hashes of untouched private originals, and verifies numerical fields during sanitization. Checkpoint tensors, image banks, credentials, personal accounts and connection details are excluded. Sanitized files are debugging evidence, not drop-in replacements for private run configurations.
