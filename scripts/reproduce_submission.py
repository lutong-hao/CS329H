"""Regenerate the manuscript figures and tables from the observations supplied in this repository."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from assemble_submission_figures import paired_diffusion_figure, synthetic_figure
from submission_tables import diffusion_table, judge_table, synthetic_table, write_csv

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / "experiments/diffusion_training"
PAPER_PLOTS = {"synthetic_tradeoff.png": "figure2-synthetic.png",
               "sensitivity_accuracy.png": "figure5-sensitivity.png",
               "nonlinear_with_image_examples_and_bands.png": "figure6-semantic-responses.png"}


def build(destination, scratch):
    """Stage historical scripts in an isolated paper directory and collect their named outputs."""
    paper = scratch / "paper"
    for directory in ("python", "evidence", "examples"):
        shutil.copytree(ROOT / "paper" / directory, paper / directory)
    (paper / "plots").mkdir()
    figures = destination / "figures"
    tables = destination / "tables"
    figures.mkdir(parents=True)
    tables.mkdir()
    env = dict(os.environ, MPLBACKEND="Agg", MPLCONFIGDIR=str(scratch / "matplotlib"),
               PYTHONDONTWRITEBYTECODE="1")

    def run(script, *args):
        subprocess.run([sys.executable, str(script), *map(str, args)], cwd=ROOT, env=env, check=True)

    run(paper / "python/plot_judge_learning_curve.py", "--output", figures / "figure1-judge-scaling.png")
    run(paper / "python/reproduce_figures.py")
    run(paper / "python/verify_reported_diagnostics.py")
    for source, target in PAPER_PLOTS.items():
        shutil.copyfile(paper / "plots" / source, figures / target)
    scripts = TRAINING / "scripts/diffusion_512"
    run(scripts / "verify_results.py")
    run(scripts / "plot_metrics.py", "--output-dir", figures)
    run(scripts / "plot_examples.py", "--output-dir", figures)

    ablations = paper / "evidence/dpo_ablation"
    run(ROOT / "scripts/analyze_dpo_style_ablation.py", "--directory", ablations)
    dpo = json.loads((ablations / "matched-preservation.json").read_text())
    write_csv(tables / "table1-shared-validation.csv", judge_table(ROOT))
    ablation_rows = synthetic_table(paper / "evidence", dpo)
    write_csv(tables / "synthetic-ablations.csv", ablation_rows)
    synthetic_figure(figures / "figure2-synthetic.png", ablation_rows, figures / "figure2-synthetic.pdf")
    paired_diffusion_figure(figures / "pickscore-checkpoint-drift.pdf", figures / "hpsv3-win-rate-150.pdf",
                            figures / "figure3-image-preference.pdf")
    write_csv(tables / "appendix-a-paired-preference.csv", diffusion_table(TRAINING / "results/diffusion-512"))


def main():
    """Publish completed results under the output directory after all individual steps succeed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output/submission")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    with tempfile.TemporaryDirectory(prefix="spot-submission-") as temporary:
        scratch = Path(temporary)
        staged = scratch / "submission"
        build(staged, scratch)
        shutil.copytree(staged, output, dirs_exist_ok=True)
    print(f"Manuscript figures and tables are in {output}")


if __name__ == "__main__":
    main()
