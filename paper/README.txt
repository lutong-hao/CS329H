REPORT REVISION - DECEMBER 5, 2026

CURRENT REPORT
PRIMARY PDF: analysis_preview.pdf includes sections 4.1 through 4.4, including
the entire Learning Preference Judge section and its original table.
This is the five-page complete Results excerpt in the available standard
10-point NeurIPS 2025 preview style. Original non-Results prose, the judge
introduction/architecture description, and the reward-model table are preserved.
The original OT table cells and diffusion-diagnostic text are preserved;
DPO columns are added to the side-by-side synthetic tables. No image-diffusion performance results are added.

requested_sections.pdf is an OPTIONAL shortened excerpt of sections 4.2-4.4.
It deliberately excludes section 4.1 and should not be used as the complete
Results PDF. Its selected sections still occupy less than four pages.

The synthetic setup now uses defined symbolic parameters for dimensions,
catalog/style sizes, probabilities, noise, dataset sizes, seeds, optimization
and evaluation budgets. The reported numerical results and tables are retained.

report_revised.tex: Full original source with revised Results integrated.
results_sections.tex: Complete Results replacement.
analysis_references.bib: Verified citation entries to merge without duplicate keys.
synthetic_ablation_table.tex: Side-by-side synthetic tables with new DPO columns.

COMPLETED EXTENDED EXPERIMENT
The report now contains the verified repeated nested prompt cross-validation:
3 repetitions x 5 outer folds, 16 dimensions, four bases and an uncompressed
reference. All 975 final heads and 32,175 inner tuning fits completed on a
dedicated Google Cloud CPU VM. The initial memory-loading bug was fixed before
the completed run. The temporary VM and its boot disk have been deleted;
both removals were verified, and the existing research VM was left untouched.
No partial or failed results appear in the report. See evidence/cloud_execution.json.

Evaluation covers 1,471 normalized prompt groups / 6,000 human comparisons.
The gradient basis is favorable at some intermediate ranks (rank 16 original-fit accuracy:
68.44% versus PCA 66.65%), but jointly adjusted intervals include zero at every
rank and metric. These data do not establish a general compression advantage
over PCA. The final sensitivity curve also excludes a duplicated held caption,
leaving 441 evaluation prompts. See linear_revision_notes.txt for scope and
uncertainty limitations. This experiment fits linear heads; it does not retrain
the encoder or image generator.

COMPLETED SYNTHETIC DPO ADDITION
All 304 DPO trajectories and 608 saved endpoints completed on a separate VM.
The original ablation inputs were matched by exact data/model hashes. The
original DPO loss and optimizer loop were reused; all displayed utility and
preservation metrics were independently recomputed from saved test samples.
The grid has 19 settings per world/seed, with checkpoints at 400 and 8000
updates. Temporary compute and cloned input resources have been deleted.
Raw runs are retained in a result snapshot; compact evidence and code are in
evidence/dpo_ablation/. See dpo_revision_notes.txt and its cloud-execution.json.
Reward corruption changes only OT's explicit reward and geometry, so DPO's
unchanged baseline values repeat across the corruption rows. This does not
measure DPO robustness to corrupted preference labels.

FIGURES
plots/synthetic_revision.pdf/png: Only the previous zoomed synthetic comparison,
regenerated from saved means with a teacher reference. No seed-level panel.
plots/geometry_revision.pdf/png: Sensitivity and linear-head compression results.
plots/semantic_revision.pdf/png: Absolute gradient, PCA and random concept
alignment for four contrasting cases (3D rendering is now borderline), plus
unchanged same-prompt kitchen and
mountain image examples. The old portrait assets remain historical only.
plots/concept_basis_support.pdf/png: Probe overlap, SVD energy, and a
rotation-invariant orthogonal-span comparison. See plot_provenance.txt for the
complete data-to-figure pipeline and the new analysis definitions.
All current main and supporting plots are Python/Matplotlib output and use
plot_style.py for consistent fonts, colors, lines and typography.
supporting_analysis.pdf: Five separate working pages: enlarged accuracy/log-loss
curves, paired gradient-minus-PCA comparisons with simultaneous uncertainty,
all 40 concept alignments, DPO/OT trade-off curves for all four style counts,
and the new concept-correlation/orthogonal-span check.
These pages are not appended to the report.

INTERPRETATION AND AUDIT
linear_revision_notes.txt: Model formula, preference-margin explanation, detailed
24-pair probe construction, PCA/random interpretation, uncertainty limitations,
explanation of the screenshot paragraph, and repeated-experiment protocol.
methods_audit.txt: Completed analyses, unperformed proposed evaluations, and
original claims that still need reconciliation. Protected Methods remain intact.
revision_decisions.txt: Historical memo review, explicitly superseded where the
latest request changes training scope or presentation.
report_changes.diff: Changes relative to the original pasted report.
linear_revision.diff: Changes relative to the previous research revision.
preservation_check.json: Checks for all protected text and tables.
visual_validation.json: Final page, figure, source and package checks.

EVIDENCE
The final benchmark is evidence/linear_heads_repeated.json and
repeated_head_metrics.csv; gradient_minus_pca.csv gives paired differences.
Saved fold predictions, tuning summaries and prompt metrics are included.
evidence/repeated_verification.json records checks of prompt/image separation,
regularization selection, optimizer convergence and recomputed saved-margin
metrics. The initial single-split benchmark is retained in linear_heads.json
and linear_head_metrics.csv as historical evidence, not the current result.
Earlier frozen-margin controls remain in evidence/revision_controls.json.
Original semantic refit percentiles remain in evidence/concept_alignment_bootstrap.json.
Current display statistics are in evidence/centered_plot_statistics.json. All
bootstrap plots use the mean of saved/reconstructed draws, with symmetric
mean +/- 1.96 bootstrap SD bands; paired joint bands use centered maximum
standardized deviations. Random-concept bars show the 20-seed mean +/- 1.96
seed SD. Semantic spreads are descriptive, not calibrated population CIs.
The 200 basis refits hold wording and encoder fixed. Original numerical
summaries are preserved; centered display CSVs have a centered_ prefix. Image provenance and hashes are
in evidence/pickscore_image_provenance.json.

REPRODUCTION
From this report directory, recreate all plots from the bundled measurements:
  python3 analyze_concept_basis.py
  python3 center_plot_intervals.py
  python3 build_linear_visuals.py
  python3 build_repeated_visuals.py
  python3 build_dpo_visuals.py
  python3 build_concept_basis_visuals.py
  python3 merge_support.py
Rebuild the integrated source, then compile the standalone preview:
  python3 build_draft.py
  tectonic analysis_preview.tex
  tectonic requested_sections.tex
Python requires NumPy, Matplotlib, Pillow and pypdf. The new analysis uses compact cached probe vectors, projection Gram matrices,
per-prompt coverage measurements, and saved preference metrics. It performs no model fitting or encoder inference. Figure generation
also performs no fitting or inference. build_draft.py integrates the bundled
original_report.tex and checks preservation of protected prose and tables.

Research scripts are included under research_code/ for reference. To rerun
fitting, place them in preference/ inside a project checkout on a REMOTE host,
with the cached pooled inputs, teacher scores, text embeddings and audited
cv-prompt-groups.json at their original project paths, then use:
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 preference/repeat_subspace_linear_heads.py --out output/report-analysis-linear-20261205/evidence/repeated_folds --workers 6 --repeats 3
Existing completed folds resume automatically; use a fresh output directory
for a new run. Large feature caches and historical fitted-parameter arrays
are not bundled. The final saved predictions and numerical summaries are.
The audited prompt-group mapping is bundled in evidence/ and should be copied
to output/preference/semantic-expanded/run/full/ when preparing that checkout.

PAGINATION
The four-page requested-sections PDF and five-page complete Results excerpt
are verified in the available 2025 style. The
integrated source retains the user's original 2026 preamble; that style and
complete bibliography were not supplied. Final original-template pagination
and the total under-eight-page paper still need checking when assembled.
The requested synthetic, subspace/semantic and training-diagnosis sections
occupy less than four pages; the entire Results excerpt, including the judge
section, is five pages after expanding the requested mathematical setup.
Standard fonts and margins are retained. The supporting PDF is separate.
