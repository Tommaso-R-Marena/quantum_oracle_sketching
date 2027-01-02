# Copyright 2026 Tommaso R. Marena
# SPDX-License-Identifier: Apache-2.0
"""Shared paths, figure style and output helpers for the scripts."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parent.parent
RAW_DATA = ROOT / "results" / "raw_data"
FIGURES = ROOT / "results" / "figures"
TABLES = ROOT / "results" / "tables"

# Categorical colours, always used in this order within a figure.
COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600")
# One-hue ramp for ordered series (light to dark).
RAMP = ("#84b9f3", "#338ced", "#1b64be", "#0e3d7e")
INK = "#191919"
MUTED = "#666666"
GRID = "#e4e4e4"
MARKERS = ("o", "s", "^", "D")


def use_style() -> None:
    """Figure defaults: thin axes, light grid, fonts readable at column width."""
    plt.rcParams.update({
        "figure.dpi": 100,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 9,
        "axes.labelcolor": INK,
        "axes.edgecolor": MUTED,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "lines.linewidth": 2.0,
        "lines.markersize": 6.5,
        "lines.markeredgecolor": "white",
        "lines.markeredgewidth": 0.9,
        "lines.solid_capstyle": "round",
    })


def reference_line(ax: Axes, x: object, y: object, label: str) -> None:
    """A bound or a target: dashed and grey, never a series colour."""
    ax.plot(x, y, color=MUTED, linewidth=1.5, linestyle=(0, (5, 3)), marker="", label=label, zorder=1)


def save_figure(fig: Figure, name: str) -> None:
    """Write ``name`` as PDF and PNG."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(FIGURES / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"wrote results/figures/{name}.pdf and .png")


def save_csv(df: pd.DataFrame, name: str) -> None:
    """Write ``name`` with enough digits to be reproducible across platforms."""
    RAW_DATA.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_DATA / f"{name}.csv", index=False, float_format="%.6g")
    print(f"wrote results/raw_data/{name}.csv ({len(df)} rows)")
