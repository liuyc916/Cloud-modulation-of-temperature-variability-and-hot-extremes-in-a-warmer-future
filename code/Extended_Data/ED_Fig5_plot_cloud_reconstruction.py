from __future__ import annotations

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


# 输入设置。读取随包发布的 Source_Data_ED_Fig5.xlsx。
FIGURE = "ED_Fig5"
WORKBOOK = Path(__file__).resolve().parents[1] / "Source data" / f"Source_Data_{FIGURE}.xlsx"


MM_TO_INCH = 1 / 25.4
FIGSIZE = (89 * MM_TO_INCH, 82 * MM_TO_INCH)
OUTPUT_DPI = 450

FONT_SIZE = 6
TITLE_SIZE = 7
PANEL_SIZE = 7
TICK_SIZE = 5
LINE_WIDTH = 0.5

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


def draw_fixed_bins(ax, x, y, counts, limit, cmap, norm):
    # Pool on actual output pixels; a non-empty bin remains visible even below a pixel.
    x0, y0, x1, y1 = ax.bbox.extents
    left, bottom = np.floor((x0, y0)).astype(int)
    right, top = np.ceil((x1, y1)).astype(int)
    fx = np.floor(x0 + (x + limit) * (x1 - x0) / (2 * limit)).astype(int)
    fy = np.floor(y0 + (y + limit) * (y1 - y0) / (2 * limit)).astype(int)
    peak = np.zeros((top - bottom, right - left), dtype=np.uint32)
    np.maximum.at(peak, (fy - bottom, fx - left), counts)
    expected = np.unique((fy - bottom) * (right - left) + (fx - left)).size
    assert np.count_nonzero(peak) == expected
    pixels = cmap(norm(peak), bytes=True)
    pixels[peak == 0, 3] = 0
    # Align the image edges to the figure pixel grid for PNG and embed it in the PDF.
    extent = (
        -limit + (left - x0) * 2 * limit / (x1 - x0),
        -limit + (right - x0) * 2 * limit / (x1 - x0),
        -limit + (bottom - y0) * 2 * limit / (y1 - y0),
        -limit + (top - y0) * 2 * limit / (y1 - y0),
    )
    ax.imshow(pixels, origin="lower", interpolation="none", aspect="auto",
              extent=extent, zorder=1, clip_on=True)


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
    # 0.5 W m⁻² 的分箱和基于未分箱数据的相关系数分别读取。
    with closing(load_workbook(WORKBOOK, read_only=True, data_only=True)) as book:
        panels = list(book["Panels"].iter_rows(min_row=2, values_only=True))
        coordinates = [
            np.asarray(list(book[name].iter_rows(min_row=2, values_only=True)), dtype=float).T
            for _, name, *_metadata in panels
        ]
    axis_limit = 150

    norm = LogNorm(vmin=1.0, vmax=1000.0, clip=True)
    cmap = plt.get_cmap("jet").copy()

    fig, axes = plt.subplots(
        2,
        2,
        figsize=FIGSIZE,
        dpi=OUTPUT_DPI,
        sharex=True,
        sharey=True,
        constrained_layout=False,
    )
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.125, right=0.845, bottom=0.11, top=0.93, wspace=0.13, hspace=0.23)

    axis_ticks = np.linspace(-axis_limit, axis_limit, 5)
    for i, (letter, _name, period, season, corr, r_squared, _all_cases, _binned_cases) in enumerate(panels):
        row, col = divmod(i, 2)
        ax = axes[row, col]
        x, y, count = coordinates[i]
        draw_fixed_bins(ax, x, y, count.astype(np.uint32), axis_limit, cmap, norm)

        xs = np.asarray([-axis_limit, axis_limit])
        ax.plot(xs, xs, color="#000000", linewidth=0.85, linestyle="-", zorder=3)
        ax.axhline(0, color="0.82", linewidth=0.35, zorder=0)
        ax.axvline(0, color="0.82", linewidth=0.35, zorder=0)
        ax.set_xlim(-axis_limit, axis_limit)
        ax.set_ylim(-axis_limit, axis_limit)
        ax.set_xticks(axis_ticks)
        ax.set_yticks(axis_ticks)
        ax.tick_params(direction="out", length=2.2, width=LINE_WIDTH, pad=1.0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_title(f"{period} {season}", pad=2.0)

        if row == 1:
            ax.set_xlabel(r"Eq.6 derived $R_{\mathrm{cld}}^{\prime}$ (W m$^{-2}$)")
        if col == 0:
            ax.set_ylabel(r"Eq.5 derived $R_{\mathrm{cld}}^{\prime}$ (W m$^{-2}$)")

        ax.text(
            0.04,
            0.96,
            letter,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=PANEL_SIZE,
            fontweight="bold",
        )

        ax.text(
            0.96,
            0.04,
            f"r = {corr:.2f}\nR$^2$ = {r_squared:.2f}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=5,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 1.6},
        )


    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cax = fig.add_axes([0.885, 0.23, 0.025, 0.54])
    cbar = fig.colorbar(sm, cax=cax, ticks=[1, 10, 100, 1000])
    cbar.ax.set_yticklabels(["1", "10", r"$10^2$", r"$10^3$"])
    cbar.minorticks_off()
    cbar.ax.tick_params(labelsize=TICK_SIZE, length=2, width=LINE_WIDTH, pad=1.0)
    cbar.outline.set_linewidth(LINE_WIDTH)

    save_figure(fig, args.output_dir, OUTPUT_DPI)
    plt.close(fig)


if __name__ == "__main__":
    main()
