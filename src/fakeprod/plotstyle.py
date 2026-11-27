"""Shared matplotlib style for report figures (validated categorical palette, recessive axes)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REAL = "#2a78d6"     # categorical slot 1 (blue)
FAKE = "#eb6834"     # categorical slot 2 (orange)
C3 = "#1baf7a"       # slot 3 (aqua)
C4 = "#eda100"       # slot 4 (yellow)
C5 = "#e87ba4"       # slot 5 (magenta)
C6 = "#008300"       # slot 6 (green)
C7 = "#6250d6"       # slot 7 (violet)
C8 = "#e34948"       # slot 8 (red)
CAT = [REAL, FAKE, C3, C4, C5, C6, C7, C8]
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"
SEQ_BLUE = ["#cfe0f6", "#94bdec", "#5a97e0", "#2a78d6", "#1c5aa6", "#123d73"]  # light -> dark

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "text.color": INK, "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
    "lines.linewidth": 2, "patch.linewidth": 0,
})
