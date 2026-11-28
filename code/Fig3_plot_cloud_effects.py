from __future__ import annotations

import logging
import argparse
from contextlib import closing
from pathlib import Path

from openpyxl import load_workbook

import matplotlib

matplotlib.use("Agg")

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.util import add_cyclic_point
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullLocator
from matplotlib import font_manager, rcParams
import numpy as np


# 输入设置。读取随包发布的 Source_Data_Fig3.xlsx。
FIGURE = "Fig3"
WORKBOOK = Path(__file__).resolve().parents[1] / "Source data" / f"Source_Data_{FIGURE}.xlsx"


TITLES = [
    r"$\mathsf{\Delta} \overline{R}_{\mathrm{cld,HE}}$",
    r"Contribution of $R_{\mathrm{cld}}$ to $\mathsf{\Delta} \overline{T}_{\mathrm{HE}}$",
    r"$\mathsf{\Delta} \overline{R}_{\mathrm{cld}}$",
    r"Contribution of $R_{\mathrm{cld}}$ to $\mathsf{\Delta} \overline{T}$",
    r"$\mathsf{\Delta} \overline{R}_{\mathrm{cld,HE}} - \mathsf{\Delta} \overline{R}_{\mathrm{cld}}$",
    r"Contribution of $R_{\mathrm{cld}}$ to $(\mathsf{\Delta} \overline{T}_{\mathrm{HE}}-\mathsf{\Delta} \overline{T})$",
]
LETTERS = list("abcdef")

RAD_LEVELS = np.arange(-15.0, 15.0001, 1.5)
CONTRIB_LEVELS = np.arange(-3.0, 3.0001, 0.3)
LAT_LIMITS = (-60.0, 60.0)

FIGSIZE = (180.0 / 25.4, 142.0 / 25.4)
OUTPUT_DPI = 450

TITLE_FONTSIZE = 7
TEXT_FONTSIZE = 6
TICK_FONTSIZE = 5
PANEL_FONTSIZE = 8
LINE_WIDTH = 0.45
CBAR_HEIGHT = 0.022
CBAR_PAD = 0.04
CBAR_WIDTH_SCALE = 0.90


def read_grid(sheet):
    """Read a latitude-by-longitude table as a longitude-by-latitude array."""
    rows = iter(sheet.values)
    lon = np.asarray(next(rows)[1:], dtype=float)
    data = np.asarray(list(rows), dtype=float)
    return lon, data[:, 0], data[:, 1:].T


def read_colour_map(book, name):
    rgb = [row[1:4] for row in book[name].iter_rows(min_row=2, values_only=True)]
    return mcolors.ListedColormap(rgb)

def read_panel_maps(book):
    # 按面板顺序读取格点值及对应的模式一致性打点位置。
    fields, masks = [], []
    for letter, name, _units in book["Panels"].iter_rows(min_row=2, values_only=True):
        lon, lat, field = read_grid(book[name])
        _, _, mask = read_grid(book[f"{letter} Model agreement"])
        fields.append(field)
        masks.append(mask == 1)
    return lon, lat, fields, masks


def to_minus180(lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lon_new = ((lon + 180.0) % 360.0) - 180.0
    order = np.argsort(lon_new)
    return lon_new[order], order


def field_to_latlon(field_lonlat: np.ndarray, order: np.ndarray) -> np.ndarray:
    return np.asarray(field_lonlat, dtype=float).T[:, order]


def mask_to_latlon(mask_lonlat: np.ndarray, order: np.ndarray) -> np.ndarray:
    return np.asarray(mask_lonlat, dtype=bool).T[:, order]


def add_map_base(ax):
    ax.set_extent([-180, 180, LAT_LIMITS[0], LAT_LIMITS[1]], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, facecolor="#f3f3ef", edgecolor="none", zorder=0)
    ax.coastlines(resolution="110m", color="0.15", linewidth=0.28, zorder=4)


def add_equator_shadow(ax):
    ax.add_patch(
        mpatches.Rectangle(
            (-180, -5),
            360,
            10,
            transform=ccrs.PlateCarree(),
            facecolor="0.84",
            edgecolor="none",
            alpha=0.82,
            zorder=3.2,
        )
    )


def plot_panel(
    fig,
    gs,
    panel_num: int,
    field_latlon: np.ndarray,
    agreement_latlon: np.ndarray | None,
    lon: np.ndarray,
    lat: np.ndarray,
    cmap,
    norm,
):
    row = panel_num // 2
    col = panel_num % 2
    ax = fig.add_subplot(gs[row, col], projection=ccrs.Robinson())
    add_map_base(ax)

    field_cyc, lon_cyc = add_cyclic_point(field_latlon, coord=lon, axis=1)
    mesh = ax.pcolormesh(
        lon_cyc,
        lat,
        field_cyc,
        cmap=cmap,
        norm=norm,
        shading="auto",
        transform=ccrs.PlateCarree(),
        zorder=2,
    )
    add_equator_shadow(ax)

    if agreement_latlon is not None:
        valid_dots = agreement_latlon & np.isfinite(field_latlon)
        yy, xx = np.where(valid_dots)
        ax.scatter(
            lon[xx],
            lat[yy],
            s=2,
            marker=".",
            color="black",
            linewidths=0,
            transform=ccrs.PlateCarree(),
            zorder=5,
        )

    ax.set_title(TITLES[panel_num], fontsize=TITLE_FONTSIZE, pad=2.0)
    ax.text(
        0.02,
        1.075,
        LETTERS[panel_num],
        transform=ax.transAxes,
        fontsize=PANEL_FONTSIZE,
        fontweight="bold",
        ha="left",
        va="center",
    )
    return mesh


def format_g(value, _):
    return f"{value:g}"


def nice_tick_step(raw_step: float) -> float:
    if raw_step <= 0 or not np.isfinite(raw_step):
        return 1.0
    exponent = np.floor(np.log10(raw_step))
    base = 10.0**exponent
    fraction = raw_step / base
    for nice in (1.0, 1.5, 2.0, 2.5, 5.0, 7.5, 10.0):
        if fraction <= nice:
            return nice * base
    return 10.0 * base


def colorbar_ticks(levels: np.ndarray, target_count: int = 7) -> np.ndarray:
    levels = np.asarray(levels, dtype=float)
    vmin = float(np.nanmin(levels))
    vmax = float(np.nanmax(levels))
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
        return np.array([vmin, vmax])

    step = nice_tick_step((vmax - vmin) / max(target_count - 1, 1))
    start = np.ceil(vmin / step) * step
    stop = np.floor(vmax / step) * step
    interior = np.arange(start, stop + step * 0.5, step)
    tol = max(abs(step), abs(vmax - vmin), 1.0) * 1e-8
    interior = interior[(interior > vmin + tol) & (interior < vmax - tol)]
    ticks = np.concatenate(([vmin], interior, [vmax]))
    ticks[np.isclose(ticks, 0.0, atol=tol)] = 0.0
    decimals = max(0, int(np.ceil(-np.log10(abs(step)))) + 2)
    ticks = np.round(ticks, decimals)
    return ticks


def colorbar_axis_for_map(fig, ax):
    pos = ax.get_position()
    width = pos.width * CBAR_WIDTH_SCALE
    x0 = pos.x0 + (pos.width - width) / 2.0
    y0 = max(0.045, pos.y0 - CBAR_PAD)
    return fig.add_axes([x0, y0, width, CBAR_HEIGHT])


def add_colorbar(fig, mappable, cax, ticks, label):
    cbar = fig.colorbar(
        mappable,
        cax=cax,
        orientation="horizontal",
        extend="both",
        drawedges=False,
        ticks=ticks,
    )
    cbar.ax.xaxis.set_major_formatter(FuncFormatter(format_g))
    cbar.ax.xaxis.set_minor_locator(NullLocator())
    cbar.ax.tick_params(
        axis="x",
        which="major",
        labelsize=TICK_FONTSIZE,
        length=2,
        width=LINE_WIDTH,
        pad=1.5,
        bottom=True,
        top=False,
    )
    cbar.ax.tick_params(axis="x", which="minor", length=0, bottom=False, top=False)
    if cbar.solids is not None:
        cbar.solids.set_edgecolor("face")
        cbar.solids.set_linewidth(0)
    cbar.outline.set_linewidth(LINE_WIDTH)
    cbar.set_label(label, fontsize=TEXT_FONTSIZE, labelpad=1)
    return cbar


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path.cwd(),
                        help="Figure output directory (default: current directory).")
    parser.add_argument("--symbol-font", type=Path, help="Optional Unicode Symbol font.")
    args = parser.parse_args()
    logging.getLogger("fontTools").setLevel(logging.ERROR)
    rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": TEXT_FONTSIZE,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "mathtext.fontset": "custom",
            "mathtext.rm": "DejaVu Sans",
            "mathtext.it": "DejaVu Sans:italic",
            "mathtext.bf": "DejaVu Sans:bold",
            # Only Greek Delta uses mathsf; keep other math text as before.
            "mathtext.sf": math_font(args.symbol_font),
            "savefig.bbox": None,
            "savefig.dpi": OUTPUT_DPI,
            "savefig.facecolor": "white",
        }
    )

    with closing(load_workbook(WORKBOOK, read_only=True, data_only=True)) as book:
        lon_raw, lat, fields, masks = read_panel_maps(book)
        cmap_rad = read_colour_map(book, "Radiation colours")
        cmap_contrib = read_colour_map(book, "Contribution colours")
    lon, order = to_minus180(lon_raw)

    norm_rad = mcolors.BoundaryNorm(RAD_LEVELS, cmap_rad.N, clip=False)
    norm_contrib = mcolors.BoundaryNorm(CONTRIB_LEVELS, cmap_contrib.N, clip=False)

    fig = plt.figure(figsize=FIGSIZE, dpi=OUTPUT_DPI)
    gs = fig.add_gridspec(
        3,
        2,
        left=0.03,
        right=0.985,
        top=0.955,
        bottom=0.16,
        wspace=0.08,
        hspace=0.18,
    )

    left_mappable = None
    right_mappable = None
    for panel_num, (values, stippling) in enumerate(zip(fields, masks)):
        field = field_to_latlon(values, order)
        agreement = mask_to_latlon(stippling, order)

        if panel_num % 2 == 0:
            left_mappable = plot_panel(
                fig, gs, panel_num, field, agreement, lon, lat, cmap_rad, norm_rad
            )
        else:
            right_mappable = plot_panel(
                fig, gs, panel_num, field, agreement, lon, lat, cmap_contrib, norm_contrib
            )

    fig.canvas.draw()
    add_colorbar(
        fig,
        left_mappable,
        colorbar_axis_for_map(fig, left_mappable.axes),
        colorbar_ticks(RAD_LEVELS),
        r"W$\cdot$m$^{-2}$",
    )
    add_colorbar(
        fig,
        right_mappable,
        colorbar_axis_for_map(fig, right_mappable.axes),
        colorbar_ticks(CONTRIB_LEVELS),
        "K",
    )

    save_figure(fig, args.output_dir, OUTPUT_DPI)
    plt.close(fig)


if __name__ == "__main__":
    main()
