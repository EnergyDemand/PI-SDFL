"""Shared matplotlib style for the figures produced by the analysis scripts."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

FONT = "Arial" if any(f.name == "Arial" for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
plt.rcParams.update({
    "font.family": FONT, "font.size": 8, "axes.labelsize": 9,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.linewidth": 0.8, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})
FIG_WIDE = 7.2
VCOL = {"full": "#0072B2", "acc_only": "#CC79A7", "phys_only": "#009E73", "always_accept": "#D55E00",
        "frozen": "#4D4D4D"}
VLAB = {"full": "Full gate", "acc_only": "Accuracy-only", "phys_only": "Physics-only",
        "always_accept": "No gate", "frozen": "Frozen-Reference"}
VMARK = {"full": "o", "acc_only": "D", "phys_only": "^", "always_accept": "s", "frozen": None}


def style_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="0.88", linewidth=0.7)
    ax.set_axisbelow(True)


def panel_label(ax, text):
    ax.text(-0.10, 1.04, text, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def save_figure(fig, out_dir, stem):
    fig.savefig(f"{out_dir}/{stem}.png", dpi=600)
    fig.savefig(f"{out_dir}/{stem}.pdf")
    plt.close(fig)
