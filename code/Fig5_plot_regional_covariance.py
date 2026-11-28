from __future__ import annotations

import math
import argparse
from contextlib import closing
from pathlib import Path

from openpyxl import load_workbook

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


# 输入设置。读取随包发布的 Source_Data_Fig5.xlsx。
FIGURE = "Fig5"
WORKBOOK = Path(__file__).resolve().parents[1] / "Source data" / f"Source_Data_{FIGURE}.xlsx"


MM_TO_INCH = 1 / 25.4
AREAS = [
    ("CHNeast", "E. ASI"),
    ("USeast", "E. NAM"),
    ("EURwest", "W. EUR"),
    ("AFsouth", "S. AFR"),
]
PROFILE_VARIABLES = [
    ("dta", r"$\mathsf{\Delta}\overline{(Ta^{\mathcal{\prime}}\cdot T^{\mathcal{\prime}})}$ (K$\cdot$K)"),
    ("dhur", r"$\mathsf{\Delta}\overline{(RH^{\mathcal{\prime}}\cdot T^{\mathcal{\prime}})}$ (%$\cdot$K)"),
    ("dwap", r"$\mathsf{\Delta}\overline{(\mathsf{\omega}^{\mathcal{\prime}}\cdot T^{\mathcal{\prime}})}$ (hPa$\cdot$day$^{-1}\cdot$K)"),
]
PLEV_TICKS = [0, 180, 310, 440, 560, 680, 800, 1000]

CLOUD_X_LABELS = [
    r"$\mathsf{\Delta}\overline{(C^{\mathcal{\prime}}\cdot T^{\mathcal{\prime}})}$",
]

BAR_COLORS = [
    "#9ECAE1",
]
PROFILE_MARKER = "#0072B2"
PROFILE_ERROR = "#5B9BD5"
PROFILE_LINE = "#D55E00"
BAR_EDGE = "#2F2F2F"
ZERO_GREY = "#4A4A4A"
GRID_GREY = "#E6E6E6"
SPINE_GREY = "#3A3A3A"

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 6,
        "axes.labelsize": 7,
        "axes.titlesize": 7,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "legend.fontsize": 6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        # Use the Symbol face only for explicitly marked Greek letters.
        "mathtext.fontset": "custom",
        "mathtext.sf": "DejaVu Sans",
        "mathtext.rm": "DejaVu Sans",
        "mathtext.it": "DejaVu Sans:italic",
        "mathtext.bf": "DejaVu Sans:bold",
        "mathtext.bfit": "DejaVu Sans:italic:bold",
        "mathtext.tt": "DejaVu Sans Mono",
        # Keep prime marks in their original Computer Modern face.
        "mathtext.cal": "cmsy10",
        "axes.linewidth": 0.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "lines.linewidth": 0.9,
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

def math_font(path):
    if path is None:
        return "DejaVu Sans"
    return font_manager.FontProperties(fname=path).get_fontconfig_pattern()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path.cwd(),
                        help="Figure output directory (default: current directory).")
    parser.add_argument("--symbol-font", type=Path, help="Optional Unicode Symbol font.")
    args = parser.parse_args()

    mpl.rcParams["mathtext.sf"] = math_font(args.symbol_font)
    with closing(load_workbook(WORKBOOK, read_only=True, data_only=True)) as book:
        cloud_values, profiles = read_panels(book)

    fig = plt.figure(figsize=(180 * MM_TO_INCH, 170 * MM_TO_INCH))
    grid = fig.add_gridspec(
        nrows=4,
        ncols=4,
        height_ratios=[1.08, 1.08, 1.08, 0.72],
        left=0.055,
        right=0.995,
        bottom=0.12,
        top=0.975,
        wspace=0.18,
        hspace=0.42,
    )

    cloud_axes = [fig.add_subplot(grid[0, col]) for col in range(4)]
    profile_axes = [[fig.add_subplot(grid[row + 1, col]) for col in range(4)] for row in range(3)]
    apply_panel_layout(profile_axes, cloud_axes)

    plot_cloud_row(cloud_axes, cloud_values)
    plot_profile_rows(profile_axes, profiles)
    fig.align_ylabels()
    save_figure(fig, args.output_dir, 450)
    plt.close(fig)


def read_panels(book):
    # a–d 使用逐模式值，e–p 使用压力层上的均值、区间和 P 值。
    panels = [row[1] for row in book["Panels"].iter_rows(min_row=2, values_only=True)]
    clouds = [
        np.asarray([row[1] for row in book[name].iter_rows(min_row=2, values_only=True)], dtype=float)[None, :]
        for name in panels[:4]
    ]
    profiles = [
        np.asarray([row[:5] for row in book[name].iter_rows(min_row=2, values_only=True)], dtype=float).T
        for name in panels[4:]
    ]
    return clouds, profiles


def set_cloud_ylim(axes: list[plt.Axes], value_list: list[np.ndarray]) -> None:
    parts = [np.array([0.0])]
    for values in value_list:
        finite = values[np.isfinite(values)]
        if finite.size:
            parts.append(finite.ravel())
    finite = np.concatenate([part for part in parts if part.size])
    ymin = float(np.nanmin(finite))
    ymax = float(np.nanmax(finite))
    pad = max(0.08 * (ymax - ymin), 1.0) if not np.isclose(ymin, ymax) else 1.0
    for ax in axes:
        ax.set_ylim(ymin - pad, ymax + pad)


def plot_cloud_row(axes: list[plt.Axes], values_by_panel: list[np.ndarray]) -> None:
    x = np.arange(len(CLOUD_X_LABELS))

    set_cloud_ylim(axes, values_by_panel)
    for panel_idx, ax in enumerate(axes):
        values = values_by_panel[panel_idx][0, :]
        values = values[np.isfinite(values)]
        ax.boxplot(
            [values],
            positions=x,
            widths=0.324,
            whis=(0, 100),
            showfliers=False,
            patch_artist=True,
            medianprops={"color": BAR_EDGE, "linewidth": 0.9},
            boxprops={"facecolor": BAR_COLORS[0], "edgecolor": BAR_EDGE, "linewidth": 0.65, "alpha": 0.92},
            whiskerprops={"color": BAR_EDGE, "linewidth": 0.65},
            capprops={"color": BAR_EDGE, "linewidth": 0.65},
            zorder=2,
        )

        ax.axhline(0, color=ZERO_GREY, linewidth=0.55, zorder=1)
        ax.set_title(AREAS[panel_idx][1], pad=4, fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels(CLOUD_X_LABELS, fontsize=7)
        ax.set_xlim(-0.53, 0.53)
        if panel_idx == 0:
            ax.set_ylabel(r"Covariance (%$\cdot$K)", labelpad=3)
        style_full_frame_axis(ax)
        ax.tick_params(labelleft=panel_idx == 0)
        add_panel_label(ax, chr(ord("a") + panel_idx))


def nice_symmetric_limit(max_abs: float) -> float:
    if not np.isfinite(max_abs) or max_abs == 0:
        return 1.0
    raw = max_abs * 1.08
    exponent = math.floor(math.log10(raw))
    base = raw / (10**exponent)
    for step in (1, 2, 3, 5, 10):
        if base <= step:
            return step * (10**exponent)
    return 10 ** (exponent + 1)


def plot_profile_rows(axes, profiles):
    for i, (plev, mean, low, high, p_value) in enumerate(profiles):
        row, col = divmod(i, 4)
        ax = axes[row][col]
        limit = nice_symmetric_limit(np.nanmax(np.abs(np.concatenate((mean, low, high)))))
        plot_profile_panel(ax, mean, low, high, p_value, plev, limit)
        if col == 0:
            ax.set_ylabel("Pressure (hPa)")
        ax.tick_params(labelleft=col == 0)
        ax.set_xlabel(PROFILE_VARIABLES[row][1], fontsize=7, labelpad=2)
        add_panel_label(ax, chr(ord("e") + i))


def plot_profile_panel(
    ax: plt.Axes,
    mean: np.ndarray,
    ci_low: np.ndarray,
    ci_high: np.ndarray,
    p_value: np.ndarray,
    plev: np.ndarray,
    x_limit: float,
) -> None:
    xerr = np.vstack([mean - ci_low, ci_high - mean])
    ax.errorbar(
        mean,
        plev,
        xerr=xerr,
        fmt="none",
        ecolor=PROFILE_ERROR,
        elinewidth=0.65,
        capsize=2.0,
        capthick=0.65,
        alpha=0.95,
        zorder=1,
    )
    ax.plot(mean, plev, "--", color=PROFILE_LINE, linewidth=1.15, dashes=(3.6, 2.4), zorder=2)

    significant = p_value < 0.05
    ax.scatter(
        mean[~significant],
        plev[~significant],
        s=24,
        facecolor="white",
        edgecolor=PROFILE_MARKER,
        linewidth=0.75,
        zorder=3,
    )
    ax.scatter(
        mean[significant],
        plev[significant],
        s=25,
        facecolor="white",
        edgecolor=PROFILE_MARKER,
        linewidth=0.75,
        zorder=4,
    )
    ax.scatter(mean[significant], plev[significant], s=8, facecolor=PROFILE_MARKER, edgecolor="none", zorder=5)

    ax.axvline(0, color=ZERO_GREY, linestyle="--", linewidth=0.65, dashes=(4, 2.4), zorder=0)
    ax.set_xlim(-x_limit, x_limit)
    ax.set_ylim(1050, -100)
    # ax.set_box_aspect(1.04)
    ax.set_yticks(PLEV_TICKS)
    ax.set_yticklabels([f"{int(tick)}" for tick in PLEV_TICKS])
    ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
    ax.grid(axis="y", color=GRID_GREY, linewidth=0.32, alpha=0.85)
    style_full_frame_axis(ax)


def style_full_frame_axis(ax: plt.Axes) -> None:
    ax.tick_params(direction="in", length=2.3, width=0.45, top=True, right=True, colors="#262626")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.48)
        spine.set_color(SPINE_GREY)


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        0,
        1.02,
        label,
        transform=ax.transAxes,
        fontsize=8,
        fontweight="bold",
        fontstyle="normal",
        va="bottom",
        ha="left",
    )


def apply_panel_layout(profile_axes: list[list[plt.Axes]], cloud_axes: list[plt.Axes]) -> None:
    # Publication geometry in mm; profile width:height = 33.12:33.
    profile_width = 33.12 / 180
    profile_height = 33 / 170
    profile_gap = 6.4 / 180
    profile_top = 165.2 / 170
    profile_row_gap = 11.9 / 170
    # Cloud labels lack the numeric x-tick row used by profiles; use a smaller
    # frame gap so the visible content gaps match across all four rows.
    cloud_profile_gap = 8.7 / 170

    left = 20 / 180
    centers = [left + profile_width / 2 + idx * (profile_width + profile_gap) for idx in range(len(cloud_axes))]

    cloud_width = profile_width
    cloud_height = 24.2 / 170
    cloud_y0 = profile_top - cloud_height
    for col, ax in enumerate(cloud_axes):
        ax.set_position([centers[col] - cloud_width / 2, cloud_y0, cloud_width, cloud_height])

    first_profile_y0 = cloud_y0 - cloud_profile_gap - profile_height
    for row, axes_row in enumerate(profile_axes):
        y0 = first_profile_y0 - row * (profile_height + profile_row_gap)
        for col, ax in enumerate(axes_row):
            ax.set_position([centers[col] - profile_width / 2, y0, profile_width, profile_height])


if __name__ == "__main__":
    main()
