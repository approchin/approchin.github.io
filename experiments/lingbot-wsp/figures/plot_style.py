"""Shared style and file locations for the published experiment figures."""

from pathlib import Path

import matplotlib as mpl

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parent / "evidence"
INK = "#192d42"
MUTED = "#465c71"
GRID = "#d6e0ea"
BLUE = "#255dab"
TEAL = "#167979"
ORANGE = "#a45826"
GRAY = "#798b9d"


def configure():
    mpl.use("Agg")
    mpl.rcParams.update({
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "pdf.fonttype": 42,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": INK,
        "xtick.major.size": 3,
        "ytick.major.size": 0,
    })


def save(figure, name):
    output = HERE / "output"
    output.mkdir(exist_ok=True)
    figure.savefig(output / f"{name}.png", dpi=160, facecolor="white")
    figure.savefig(output / f"{name}.pdf", facecolor="white")
