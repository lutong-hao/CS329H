# Final 512px diffusion results

The checkpoint study measures PickScore gain and feature drift against the original SD 1.5 student on **200 development prompts × four seeds**. The checkpoint-150 external comparison scores the same saved PNGs with both PickScore and HPSv3 on **187 prompts × four seeds**. Thirteen prompts were excluded during image regeneration. The report identifies the cohort, half-win tie rule, scoring domains and uncertainty estimates. [External evaluation report](report.md)

| Paper output | Saved evidence |
| --- | --- |
| [PickScore gain versus drift](figures/pickscore-checkpoint-drift.png) | [21 checkpoint rows](pickscore-checkpoints.csv), [per-prompt observations](checkpoint-observations.jsonl.gz), [update-250 comparisons](comparison-250.json) |
| [HPSv3 win rates at update 150](figures/hpsv3-win-rate-150.png) | [Summary and confidence intervals](external-summary.json), [748 per-seed records](scores-per-seed.jsonl) |
| [Two matched octopus examples](figures/octopus-six-panel-150.png) | [Twelve original PNGs and their manifest](octopus-examples.zip), including adapter checksums, sampler settings, floating-point scores and paired seeds |

The CSV records hashes of the original evaluation reports and per-prompt records. The compressed observations contain the score and drift fields used by the verifier. The update-250 comparison uses campaign-relative directory names and omits scheduler handoff records. Each of the four final-two-step series has checkpoints at updates 50, 100, 150, 200 and 250. The all-ten-step DPO series in this CSV has one endpoint at 250. The separate external study also evaluates that schedule at 150.

Follow the [CPU reproduction commands](../../README.md#reproduce-the-figures-on-cpu) for the figures and numerical checks. The two [manuscript inserts](paper/) use the generated PDFs by filename. For LaTeX, add the generated figure directory to the graphics search path. The quantitative insert already includes the paired-preference appendix table.
