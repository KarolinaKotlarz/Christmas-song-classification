from pathlib import Path

import matplotlib.pyplot as plt

FIGURES = Path(__file__).resolve().parent / "figures"

CHRISTMAS = "#b3261e"
OTHER = "#2f6fb5"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
MUTED = "#8a8a8f"


def setup():
    plt.rcParams.update({
        "figure.figsize": (6.4, 3.8),
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#b0b0b5",
        "axes.grid": True,
        "grid.color": "#e6e6ea",
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "lines.linewidth": 2,
        "legend.frameon": False,
        "axes.prop_cycle": plt.cycler(color=SERIES),
    })
    FIGURES.mkdir(exist_ok=True)


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.png")
