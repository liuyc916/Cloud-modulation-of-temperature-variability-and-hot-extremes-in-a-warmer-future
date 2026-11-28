import argparse
from contextlib import closing
from pathlib import Path

from openpyxl import load_workbook

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# 输入设置。读取随包发布的 Source_Data_ED_Fig3.xlsx。
FIGURE = "ED_Fig3"
WORKBOOK = Path(__file__).resolve().parents[1] / "Source data" / f"Source_Data_{FIGURE}.xlsx"


MM_TO_INCH = 1 / 25.4
FIG_WIDTH = 183 * MM_TO_INCH
FIG_HEIGHT = 168 * MM_TO_INCH

PERIODS = ("2015-2029", "2086-2100")
REGIONS = (
    "E. ASI",
    "E. NAM",
    "W. EUR",
    "S. AFR",
)
LINE_COLOR = "#D55E00"
DISPLAY_LAG = np.arange(-3, 4)
DISPLAY_TICKS = DISPLAY_LAG
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 6,
        "axes.labelsize": 6,
        "axes.titlesize": 7,
        "xtick.labelsize": 5,
        "ytick.labelsize": 5,
        "legend.fontsize": 5.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.linewidth": 0.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "lines.linewidth": 1.25,
        "savefig.dpi": 450,
    }
)


def load_summary():
    # 直接读取各时滞的中位数和四分位数。逐模式数据可用于独立核算。
    with closing(load_workbook(WORKBOOK, read_only=True, data_only=True)) as book:
        rows = list(book["Inter-model summary"].iter_rows(min_row=2, values_only=True))
    return pd.DataFrame(rows, columns=["panel", "region", "season", "period", "lag",
                                       "median", "q25", "q75", "models"])


def apply_axis_style(
    ax: plt.Axes,
    y_limit: float,
    show_x_labels: bool,
    show_y_labels: bool,
    show_direction_labels: bool = False,
) -> None:
    ax.set_xlim(-3.5, 3.5)
    ax.set_ylim(-y_limit, y_limit)
    ax.set_xticks(DISPLAY_TICKS)
    ax.set_xlabel(r"$\tau$ (day)" if show_x_labels else "", labelpad=1.5)
    ax.set_ylabel(
        r"$\delta R'_{\mathrm{cld}}(t+\tau)\,/\,\delta T'(t)$ (W m$^{-2}$ K$^{-1}$)"
        if show_y_labels
        else "",
        labelpad=2,
    )
    ax.tick_params(
        direction="out",
        pad=1.5,
        labelbottom=show_x_labels,
        labelleft=show_y_labels,
    )
    for spine in ax.spines.values():
        spine.set_visible(True)
    ax.set_box_aspect(1 / 1.618)
    ax.axhline(0, color="#777777", linewidth=0.45, linestyle="--", zorder=0)
    ax.axvline(0, color="#777777", linewidth=0.65, alpha=0.5, zorder=0)
    if show_direction_labels:
        ax.text(
            0.23,
            0.92,
            r"net cloud radiation leads $T$",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=5,
            color="#CC79A7",
        )
        ax.text(
            0.77,
            0.92,
            r"$T$ leads net cloud radiation",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=5,
            color="#009E73",
        )


def draw_figure(summary: pd.DataFrame) -> plt.Figure:
    plotted_bounds = summary[["q25", "median", "q75"]].to_numpy(dtype=float)
    maximum = np.nanmax(np.abs(plotted_bounds))
    y_step = 1.0 if maximum >= 5 else 0.5
    y_limit = np.ceil(maximum * 1.08 / y_step) * y_step

    fig, axes = plt.subplots(4, 2, figsize=(FIG_WIDTH, FIG_HEIGHT))

    for row_index, row_label in enumerate(REGIONS):
        for column_index, period in enumerate(PERIODS):
            ax = axes[row_index, column_index]

            letter = "abcdefgh"[row_index * 2 + column_index]
            curve = summary.loc[summary["panel"] == letter].sort_values("lag")
            median = curve["median"].to_numpy(dtype=float)
            y_error = np.vstack(
                [
                    median - curve["q25"].to_numpy(dtype=float),
                    curve["q75"].to_numpy(dtype=float) - median,
                ]
            )
            ax.errorbar(
                curve["lag"],
                median,
                yerr=y_error,
                color=LINE_COLOR,
                linestyle="-",
                marker="o",
                markersize=2.7,
                elinewidth=1.0,
                capsize=3.0,
                capthick=1.0,
                zorder=2,
            )

            apply_axis_style(
                ax,
                y_limit,
                show_x_labels=(row_index == len(REGIONS) - 1),
                show_y_labels=(column_index == 0),
                show_direction_labels=(row_index == 0 and column_index == 0),
            )
            if row_index == 0:
                ax.set_title(period, pad=2)
            ax.text(
                -3.45,
                1.01,
                letter,
                transform=ax.get_xaxis_transform(),
                fontsize=8,
                fontweight="bold",
                fontstyle="normal",
                ha="left",
                va="bottom",
            )

        axes[row_index, 0].text(
            -0.20,
            0.5,
            row_label,
            transform=axes[row_index, 0].transAxes,
            rotation=90,
            fontsize=7,
            fontweight="normal",
            fontstyle="normal",
            ha="center",
            va="center",
        )

    fig.subplots_adjust(
        left=0.175,
        right=0.825,
        bottom=0.055,
        top=0.97,
        hspace=0.11,
        wspace=0.08,
    )
    return fig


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

    fig = draw_figure(load_summary())
    save_figure(fig, args.output_dir, 450)
    plt.close(fig)


if __name__ == "__main__":
    main()
