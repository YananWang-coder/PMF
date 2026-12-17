from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy.stats import mannwhitneyu

import config as cfg

HEALTHY, DISEASE = "Healthy (0)", "Disease (1)"


def p_value_label(p):
    """Format a p-value with conventional significance markers."""
    if p < 0.001:
        return "p < 0.001 ***"
    if p < 0.01:
        return f"p = {p:.3f} **"
    if p < 0.05:
        return f"p = {p:.3f} *"
    return f"p = {p:.3f} (ns)"


def load_labeled_data(path):
    """Read the matrix and map the first column to readable group labels."""
    frame = pd.read_excel(path)
    label_col = frame.columns[0]
    frame = frame.rename(columns={label_col: "Group"})
    frame["Group"] = frame["Group"].map({0: HEALTHY, 1: DISEASE})
    return frame


def draw_gene(ax, frame, gene):
    """Draw one gene's violin + strip plot with a p-value annotation."""
    group0 = frame[frame["Group"] == HEALTHY][gene].dropna()
    group1 = frame[frame["Group"] == DISEASE][gene].dropna()
    _, p = mannwhitneyu(group0, group1, alternative="two-sided")

    sns.violinplot(
        data=frame, x="Group", y=gene, hue="Group", palette=cfg.GROUP_COLORS,
        inner=None, ax=ax, alpha=0.7, linewidth=1.5, legend=False,
    )
    sns.stripplot(
        data=frame, x="Group", y=gene, color="black", alpha=0.4,
        size=4, jitter=True, ax=ax,
    )

    y_max = frame[gene].max()
    text_y = y_max + (y_max - frame[gene].min()) * 0.05
    ax.text(0.5, text_y, p_value_label(p), ha="center", va="bottom",
            fontsize=12, fontweight="bold", color="black")
    ax.set_title(f"{gene} Expression", pad=20, fontweight="bold")
    ax.set_ylabel("Expression Level")
    ax.set_xlabel("")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def run(data_path=cfg.DATA_PATH, output_dir=cfg.RESULTS):
    """Render the combined figure and save it to the results directory."""
    frame = load_labeled_data(data_path)
    genes = cfg.TARGET_GENES
    sns.set_theme(style="ticks", font_scale=1.2)
    fig, axes = plt.subplots(1, len(genes), figsize=(4 * len(genes), 6))
    if len(genes) == 1:
        axes = [axes]
    for ax, gene in zip(axes, genes):
        draw_gene(ax, frame, gene)
    plt.tight_layout()
    path = Path(output_dir) / "genes_validation_violin.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Validation figure saved: {path}")


if __name__ == "__main__":
    run()
