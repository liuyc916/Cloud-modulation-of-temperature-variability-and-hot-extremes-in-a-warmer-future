from __future__ import annotations

import math
import argparse
from contextlib import closing
from pathlib import Path

from openpyxl import load_workbook

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rcParams
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm


# 输入设置。读取随包发布的 Source_Data_ED_Fig6.xlsx。
FIGURE = "ED_Fig6"
WORKBOOK = Path(__file__).resolve().parents[1] / "Source data" / f"Source_Data_{FIGURE}.xlsx"


MM_TO_INCH = 1 / 25.4
FIGSIZE = (183 * MM_TO_INCH, 160 * MM_TO_INCH)
OUTPUT_DPI = 450

FONT_SIZE = 6
TITLE_SIZE = 7
PANEL_SIZE = 8
TICK_SIZE = 5
LINE_WIDTH = 0.5

ROW_ORDER = [
    ("E. ASI", "East Asia"),
    ("E. NAM", "Eastern North America"),
    ("W. EUR", "Western Europe"),
    ("S. AFR", "Southern Africa"),
]
COLUMN_ORDER = [
    ("early", "JJA", "2015-2029 JJA"),
    ("late", "JJA", "2086-2100 JJA"),
    ("early", "DJF", "2015-2029 DJF"),
    ("late", "DJF", "2086-2100 DJF"),
]

COUNT_CMAP = "inferno"
COUNT_COLOR_MAX = 900.0

def weighted_percentile(values: np.ndarray, weights: np.ndarray, percentile: float) -> float:
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    values = values[valid]
    weights = weights[valid]
    if values.size == 0:
        return 180.0
    order = np.argsort(values)
    values = values[order]
    weights = weights[order]
    cumulative = np.cumsum(weights)
    cutoff = percentile / 100.0 * cumulative[-1]
    return float(values[np.searchsorted(cumulative, cutoff, side="left")])


def density_axis_limit(density_counts: np.ndarray, centers: np.ndarray, edges: np.ndarray) -> float:
    x_weights = density_counts.sum(axis=(0, 1, 3))
    y_weights = density_counts.sum(axis=(0, 1, 2))
    values = np.concatenate([np.abs(centers), np.abs(centers)])
    weights = np.concatenate([x_weights, y_weights])
    q = weighted_percentile(values, weights, 99.85)
    upper = max(abs(float(edges[0])), abs(float(edges[-1])))
    if not np.isfinite(q) or q <= 0:
        return min(upper, 120.0)
    return float(min(upper, max(120.0, math.ceil(q / 10.0) * 10.0)))


def count_ticks(max_count: float) -> list[float]:
    if not np.isfinite(max_count) or max_count <= 1:
        return [1.0]
    max_power = int(math.ceil(math.log10(max_count)))
    ticks = [10.0**power for power in range(max_power + 1) if 10.0**power <= max_count]
    if not np.isclose(ticks[-1], max_count):
        ticks.append(max_count)
    return ticks


def count_tick_labels(ticks: list[float]) -> list[str]:
    labels: list[str] = []
    for tick in ticks:
        power = round(math.log10(tick))
        if tick < 10000:
            labels.append(f"{int(tick)}")
        else:
            labels.append(rf"$10^{power}$")
    return labels


def setup_style() -> None:
    rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": FONT_SIZE,
            "axes.labelsize": FONT_SIZE,
            "axes.titlesize": TITLE_SIZE,
            "xtick.labelsize": TICK_SIZE,
            "ytick.labelsize": TICK_SIZE,
            "legend.fontsize": TICK_SIZE,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.linewidth": LINE_WIDTH,
            "xtick.major.width": LINE_WIDTH,
            "ytick.major.width": LINE_WIDTH,
            "savefig.dpi": OUTPUT_DPI,
            "savefig.facecolor": "white",
        }
    )


def save_figure(fig, output_dir, dpi, **kwargs):
    # 以论文图号命名，输出三种格式。
    output_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf", "svg"):
        target = output_dir / f"{FIGURE}.{suffix}"
        fig.savefig(target, dpi=dpi, facecolor="white", **kwargs)
        print(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path.cwd(),
                        help="Figure output directory (default: current directory).")
    args = parser.parse_args()

    setup_style()
    # 将每个面板的非空分箱放回完整网格。两个坐标使用同一组分箱边界。
    with closing(load_workbook(WORKBOOK, read_only=True, data_only=True)) as book:
        density_edges = np.asarray([val for val, in book["Bin edges"].iter_rows(min_row=2, values_only=True)])
        panels = list(book["Panels"].iter_rows(min_row=2, values_only=True))
        size = len(density_edges) - 1
        density_counts = np.zeros((4, 4, size, size), dtype=np.uint32)
        for i, panel in enumerate(panels):
            x, y, cases = np.asarray(list(book[panel[1]].iter_rows(min_row=2, values_only=True))).T
            x_index = np.searchsorted(density_edges, x) - 1
            y_index = np.searchsorted(density_edges, y) - 1
            row, col = divmod(i, 4)
            density_counts[row, col, x_index, y_index] = cases.astype(np.uint32)
    density_centers = (density_edges[:-1] + density_edges[1:]) / 2

    color_max = COUNT_COLOR_MAX
    axis_limit = density_axis_limit(density_counts, density_centers, density_edges)
    norm = LogNorm(vmin=1.0, vmax=color_max, clip=True)
    cmap = plt.get_cmap(COUNT_CMAP).copy()
    cmap.set_bad(color="white", alpha=0.0)

    fig, axes = plt.subplots(
        len(ROW_ORDER),
        len(COLUMN_ORDER),
        figsize=FIGSIZE,
        sharex=True,
        sharey=True,
        constrained_layout=False,
    )
    fig.patch.set_facecolor("white")


    for irow, (region, _) in enumerate(ROW_ORDER):
        for icol, _column in enumerate(COLUMN_ORDER):
            letter, _, _, period, season, slope, intercept, corr, n, _binned = panels[irow * 4 + icol]
            column_label = f"{period} {season}"
            ax = axes[irow, icol]
            counts = density_counts[irow, icol]
            counts = np.ma.masked_where(counts <= 0, counts)
            ax.pcolormesh(
                density_edges,
                density_edges,
                counts.T,
                cmap=cmap,
                norm=norm,
                shading="flat",
                rasterized=True,
                zorder=1,
            )

            if np.isfinite(slope) and np.isfinite(intercept):
                xs = np.asarray([-axis_limit, axis_limit])
                ax.plot(xs, slope * xs + intercept, color="#D55E00", linewidth=0.85, zorder=3)

            ax.axhline(0, color="0.78", linewidth=0.35, zorder=0)
            ax.axvline(0, color="0.78", linewidth=0.35, zorder=0)
            ax.set_xlim(-axis_limit, axis_limit)
            ax.set_ylim(-axis_limit, axis_limit)
            ax.tick_params(direction="out", length=2.2, width=LINE_WIDTH, pad=1.0)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            if irow == 0:
                ax.set_title(column_label, pad=2.0)
            if irow == len(ROW_ORDER) - 1:
                ax.set_xlabel(r"$\mathrm{RHS}' + \mathrm{THF}'$ (W m$^{-2}$)")
            if icol == 0:
                ax.set_ylabel(r"$G'$ (W m$^{-2}$)")
                ax.text(
                    -0.36,
                    0.5,
                    region,
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    rotation=90,
                    fontsize=FONT_SIZE,
                )

            ax.text(
                0.08,
                0.15,
                letter,
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=PANEL_SIZE,
                fontweight="bold",
            )

            alpha = slope
            corr_abs = abs(corr)
            text = (
                f"$\\alpha$ = {alpha:.2f}\n"
                f"|r| = {corr_abs:.2f}\n"
            )
            ax.text(
                0.96,
                0.96,
                text,
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=5,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 1.6},
            )

            if n == 0:
                ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center", va="center")

    tick_values = count_ticks(color_max)
    tick_labels = count_tick_labels(tick_values)
    fig.subplots_adjust(left=0.085, right=0.885, bottom=0.065, top=0.965, wspace=0.12, hspace=0.18)

    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cax = fig.add_axes([0.915, 0.20, 0.018, 0.60])
    cbar = fig.colorbar(
        sm,
        cax=cax,
        ticks=tick_values,
    )
    cbar.ax.set_yticklabels(tick_labels)
    cbar.minorticks_off()
    cbar.ax.tick_params(labelsize=TICK_SIZE, length=2, width=LINE_WIDTH, pad=1.0)
    cbar.outline.set_linewidth(LINE_WIDTH)
    save_figure(fig, args.output_dir, OUTPUT_DPI, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


if __name__ == "__main__":
    main()
