"""Shared style for the four figures (nf1-nf4). Plotting conventions only."""
import matplotlib as mpl
from pathlib import Path
SR = Path("/home/nuri/yuna/safe_repro"); FE = SR / "fullep_eval/out/full"; OUT = Path("/home/nuri/yuna/paper/figures")
TEXTW = 6.875  # CVPR \textwidth (in)
INK, INK2, MUTED, GRID = "#1f1f1e", "#52514e", "#9a9893", "#e6e5e1"
# condition colours (validated categorical palette, fixed order); Random = same hue, hatched/light
COND = {"base": ("π0.5 (no guidance)", "#6f6e69"), "A_full": ("Full", "#2a78d6"), "A_pos": ("Position (Masked)", "#1baf7a"),
        "A_pos+rot": ("Position + Rotation (Masked)", "#6250d6"), "B_pos": ("Position (Renormalized)", "#eb6834")}
RANDOM_OF = {"RA_pos": "A_pos", "RA_pos+rot": "A_pos+rot", "RB_pos": "B_pos"}
def light(hexc, f=0.55):
    h = hexc.lstrip("#"); r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4)); return "#%02x%02x%02x" % tuple(int(c + (255 - c) * f) for c in (r, g, b))
def apply():
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["TeX Gyre Heros", "Liberation Sans", "DejaVu Sans"], "mathtext.fontset": "dejavusans",
        "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "axes.linewidth": 0.6, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 300, "figure.facecolor": "white", "axes.facecolor": "white", "hatch.linewidth": 0.6})
def save(fig, name):
    for ext in ("pdf", "svg", "png"):
        p = OUT / f"{name}.{ext}"; fig.savefig(p, bbox_inches="tight", pad_inches=0.02, dpi=300, facecolor="white")
    print("saved", OUT / name)
def panel(ax, letter, x=-0.02, y=1.02):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="bottom", ha="right")
