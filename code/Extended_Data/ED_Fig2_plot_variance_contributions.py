from __future__ import annotations

import argparse
from contextlib import closing
from pathlib import Path

from openpyxl import load_workbook

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm


# 输入设置。读取随包发布的 Source_Data_ED_Fig2.xlsx。
FIGURE = "ED_Fig2"
WORKBOOK = Path(__file__).resolve().parents[1] / "Source data" / f"Source_Data_{FIGURE}.xlsx"


MM_TO_INCH = 1 / 25.4

PERIODS = ["The difference between 2086-2100 and 2015-2029", "2015-2029", "2086-2100"]
REGIONS = ["E. ASI", "E. NAM", "W. EUR", "S. AFR"]

Y_LABELS = [
    r"$R_{\mathit{cldsw}}$",
    r"$R_{\mathit{cldlw}}$",
    r"$F_{\mathit{Ta}}$",
    r"$\lambda_{\mathit{Ta}}$",
    "-LHF",
    "-SHF",
    r"$R_{\mathit{RH}}$",
    r"$R_{\mathit{alb}}$",
    r"$\epsilon_{\mathit{N}}$",
    r"$\epsilon_{\mathit{K}}$",
]
X_LABELS = list(reversed(["Contribution", *Y_LABELS]))

DIVERGING_CMAP = LinearSegmentedColormap.from_list(
    "nature_blue_white_red",
    ["#2166AC", "#F7F7F7", "#D6604D"],
    N=256,
)
DIVERGING_CMAP.set_bad("#FFFFFF")

OUTER_FRAME_LINEWIDTH = 0.85
CONTRIBUTION_SEPARATOR_LINEWIDTH = 0.75

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 6,
        "axes.labelsize": 6,
        "axes.titlesize": 7,
        "xtick.labelsize": 5,
        "ytick.labelsize": 5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.linewidth": 0.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "savefig.dpi": 450,
    }
)


def save_figure(fig, output_dir, dpi, **kwargs):
    # 以论文图号命名，输出三种格式。
    output_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf", "svg"):
        target = output_dir / f"{FIGURE}.{suffix}"
        fig.savefig(target, dpi=dpi, facecolor="white", **kwargs)
        print(target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path.cwd(),
                        help="Figure output directory (default: current directory).")
    args = parser.parse_args()

    # 四个区域各读取三个时期面板，顺序按 Panels 表排列。
    data = np.empty((10, 11, 4, 3))
    with closing(load_workbook(WORKBOOK, read_only=True, data_only=True)) as book:
        for i, (_, name, *_metadata) in enumerate(book["Panels"].iter_rows(min_row=2, values_only=True)):
            rows = book[name].iter_rows(min_row=2, min_col=2, values_only=True)
            region, period = divmod(i, 3)
            data[:, :, region, period] = np.asarray(list(rows), dtype=float)

    fig = make_figure(data)
    save_figure(fig, args.output_dir, 450)
    plt.close(fig)


def make_figure(plot_data: np.ndarray) -> plt.Figure:
    fig = plt.figure(figsize=(183 * MM_TO_INCH, 122 * MM_TO_INCH), facecolor="white")

    nrow, ncol = 4, 3
    margin_left = 0.09
    margin_right = 0.02
    margin_top = 0.08
    margin_bottom = 0.10
    inter = 0.02
    width = (1 - (margin_left + margin_right + (ncol - 1) * inter)) / ncol
    height = (1 - (margin_top + margin_bottom + (nrow - 1) * inter)) / nrow

    panel_ord = ord("a")
    for region_idx in range(nrow):
        for period_idx in range(ncol):
            left = (inter + width) * period_idx + margin_left
            bottom = 1 - (height * (region_idx + 1) + inter * region_idx + margin_top)
            ax = fig.add_axes([left, bottom, width, height])
            draw_panel(
                ax,
                plot_data[:, :, region_idx, period_idx],
                panel_label=chr(panel_ord),
                region_label=REGIONS[region_idx] if period_idx == 0 else None,
                period_label=PERIODS[period_idx] if region_idx == 0 else None,
                show_y_labels=period_idx == 0,
                show_x_labels=region_idx == nrow - 1,
            )
            panel_ord += 1

    return fig


def draw_panel(
    ax: plt.Axes,
    values: np.ndarray,
    panel_label: str,
    region_label: str | None,
    period_label: str | None,
    show_y_labels: bool,
    show_x_labels: bool,
) -> None:
    color_values = values.copy()
    color_values[:, :10][blank_upper_right_mask()] = np.nan

    max_abs = np.nanmax(np.abs(values[:, 10]))
    if not np.isfinite(max_abs) or max_abs == 0:
        max_abs = 1.0
    norm = TwoSlopeNorm(vmin=-max_abs, vcenter=0.0, vmax=max_abs)

    x_edges = np.arange(0.5, 12.5, 1.0)
    y_edges = np.arange(0.5, 11.5, 1.0)
    ax.pcolormesh(
        x_edges,
        y_edges,
        color_values,
        cmap=DIVERGING_CMAP,
        norm=norm,
        shading="flat",
        linewidth=0,
        antialiased=False,
    )

    ax.set_xlim(0.5, 11.5)
    ax.set_ylim(10.5, 0.5)
    ax.set_aspect("auto")
    ax.axvline(10.5, color="black", linewidth=CONTRIBUTION_SEPARATOR_LINEWIDTH)

    ax.set_xticks(np.arange(1, 12))
    ax.set_yticks(np.arange(1, 11))
    ax.tick_params(direction="out", length=0, width=0.5, pad=1.5)

    if show_x_labels:
        ax.set_xticklabels(X_LABELS, rotation=28, ha="right", rotation_mode="anchor")
    else:
        ax.set_xticklabels([])

    if show_y_labels:
        ax.set_yticklabels(Y_LABELS)
    else:
        ax.set_yticklabels([])

    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontweight("normal")

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(OUTER_FRAME_LINEWIDTH)
        spine.set_color("black")

    add_cell_text(ax, values)

    if region_label is not None:
        ax.set_ylabel(region_label, fontsize=7, fontweight="normal", labelpad=6)

    if period_label is not None:
        ax.set_title(period_label, fontsize=7, fontweight="normal", pad=2.5)

    ax.text(
        0.84,
        0.10,
        panel_label,
        transform=ax.transAxes,
        fontsize=8,
        fontweight="bold",
        ha="center",
        va="center",
        color="black",
    )


def blank_upper_right_mask() -> np.ndarray:
    mask = np.zeros((10, 10), dtype=bool)
    for row_idx in range(10):
        mask[row_idx, 10 - row_idx :] = True
    return mask


def add_cell_text(ax: plt.Axes, values: np.ndarray) -> None:
    blank_mask = blank_upper_right_mask()
    for row_idx in range(10):
        for col_idx in range(11):
            if col_idx < 10 and blank_mask[row_idx, col_idx]:
                continue
            text = format_cell_value(values[row_idx, col_idx])
            if not text:
                continue
            ax.text(
                col_idx + 1,
                row_idx + 1,
                text,
                fontsize=5.0,
                ha="center",
                va="center",
                color="#222222",
            )


def format_cell_value(value: float) -> str:
    if not np.isfinite(value):
        return ""
    rounded = np.round(value, 2)
    if rounded == 0:
        return "0.00"
    return f"{rounded:.2f}".rstrip("0").rstrip(".")


if __name__ == "__main__":
    main()
