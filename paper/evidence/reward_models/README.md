# Evidence for the shared judge comparison

Table 1 compares models on the same 318 decisive, distinct-image `validation_unique` pairs. Figure 1 uses a separate prompt-disjoint test set of 10,006 pairs. The reference was the authors’ December 6 manuscript, SHA-256 `3a3e042a6a58f5414d490265c1042a83790510480fd2b804f97d1444ee2be5b5`.

- `shared_validation_table.csv` records the ten rows and their sources. The exporter checks the CLIP-L similarity and one-layer pilot MLP against correct counts in `clip_validation.json`. It checks PickScore against the bundled geometry evaluation. The three 80k CLIP-L rows use the published means over three seeds. The saved checkpoint counts describe seed zero.
- The four SigLIP rows use the reference manuscript's 318-pair results. Per-pair predictions for that exact comparison are unavailable here. The older `validation_uncertainty.json` covers a different evaluation cohort.
- `judge_scaling_display.csv` stores the 18 means and standard deviations encoded by the plotted lines and shaded bands on manuscript page 5. They were read from the PDF vector coordinates using the labeled linear accuracy axis and are rounded to four decimal places. Training sizes follow the six-size experiment grid. The final split contains 79,999 pairs.
- To compute Figure 1 from fresh seed measurements, run the CLIP training and plotting commands in the [submission README](../../../README.md#frozen-clip-l-judges-and-figure-1). The training JSON supplies the per-head means, population standard deviations and untrained test baseline.
