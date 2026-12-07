"""Assemble the synthetic and image-comparison manuscript figures from generated panels."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pypdf import PdfReader, PdfWriter, Transformation


def synthetic_figure(frontier: Path, ablations, output: Path):
    """Place the four-seed frontier beside the two matched-error ablation tables."""
    fig = plt.figure(figsize=(10.2, 4.6), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=[1.85, 1])
    plot = fig.add_subplot(grid[:, 0])
    plot.imshow(plt.imread(frontier))
    plot.axis("off")
    groups = [("Style count", "Styles", []), ("Reward corruption", "Reward", [])]
    for row in ablations:
        if row["condition"] == "learned":
            label = row["world"].split("_")[0].removeprefix("styles")
            group = 0
        else:
            noise = row["condition"].removeprefix("oracle_noise")
            label = "Exact reward" if noise == "0" else f"σ = {noise}"
            group = 1
        groups[group][2].append([label] + [f"{row[key]:.1f}" for key in
                                          ("spot_pct", "isotropic_pct", "dpo_pct")])
    for i, (title, label, rows) in enumerate(groups):
        ax = fig.add_subplot(grid[i, 1])
        ax.axis("off")
        ax.set_title(title, fontsize=11)
        table = ax.table(cellText=rows, colLabels=[label, "SPOT", "Iso.", "DPO"],
                         colWidths=[0.40, 0.21, 0.18, 0.21], cellLoc="center", loc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.15)
        for (r, _), cell in table.get_celld().items():
            cell.visible_edges = "B" if r == 0 else ""
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def paired_diffusion_figure(gain: Path, wins: Path, output: Path):
    """Join the two original vector panels at equal height without rasterizing them."""
    panels = [PdfReader(path).pages[0] for path in (gain, wins)]
    height = min(float(page.mediabox.height) for page in panels)
    widths = [float(page.mediabox.width) * height / float(page.mediabox.height) for page in panels]
    gap = 10
    writer = PdfWriter()
    combined = writer.add_blank_page(width=sum(widths) + gap, height=height)
    offset = 0
    for page, width in zip(panels, widths):
        scale = height / float(page.mediabox.height)
        transform = Transformation().translate(-float(page.mediabox.left), -float(page.mediabox.bottom))
        combined.merge_transformed_page(page, transform.scale(scale).translate(offset, 0))
        offset += width + gap
    with output.open("wb") as stream:
        writer.write(stream)
