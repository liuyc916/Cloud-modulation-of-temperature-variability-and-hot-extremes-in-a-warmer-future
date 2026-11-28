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
from matplotlib import rcParams
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter
import numpy as np


# 输入设置。读取随包发布的 Source_Data_Fig4.xlsx。
FIGURE = "Fig4"
WORKBOOK = Path(__file__).resolve().parents[1] / "Source data" / f"Source_Data_{FIGURE}.xlsx"


MM_TO_INCH = 1 / 25.4
LAT_LIMITS = (-60.0, 60.0)
PROFILE_LAT_LIMITS = (-45.0, 60.0)
FIGSIZE = (183.0 * MM_TO_INCH, 108.0 * MM_TO_INCH)
OUTPUT_DPI = 450

TITLE_FONTSIZE = 7
TEXT_FONTSIZE = 6
TICK_FONTSIZE = 5
PANEL_FONTSIZE = 8
LINE_WIDTH = 0.45
PROFILE_WIDTH_TO_HEIGHT = 0.32
PROFILE_GAP = 0.024

TITLES = [
    r"$\mathsf{\Delta}\overline{(R^{\mathcal{\prime}}_{\mathrm{cld}}\cdot T^{\mathcal{\prime}})}$",
    r"$\mathsf{\Delta}\overline{(C^{\mathcal{\prime}}\cdot T^{\mathcal{\prime}})}$",
    r"$\mathsf{\Delta}\overline{(R^{\mathcal{\prime}}_{\mathrm{cld,SW}}\cdot T^{\mathcal{\prime}})}$",
    r"$\mathsf{\Delta}\overline{(R^{\mathcal{\prime}}_{\mathrm{cld,LW}}\cdot T^{\mathcal{\prime}})}$",
]
UNITS = [
    r"W $\cdot$ m$^{-2}$ $\cdot$ K",
    r"% $\cdot$ K",
    r"W $\cdot$ m$^{-2}$ $\cdot$ K",
    r"W $\cdot$ m$^{-2}$ $\cdot$ K",
]
LETTERS = list("abcd")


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


def nice_step(value: float) -> float:
    if not np.isfinite(value) or value <= 0:
        return 1.0
    exponent = np.floor(np.log10(value))
    fraction = value / 10**exponent
    for nice in (1.0, 2.0, 2.5, 5.0, 10.0):
        if fraction <= nice:
            return nice * 10**exponent
    return 10.0 * 10**exponent


def symmetric_levels(field: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    finite = np.abs(field[np.isfinite(field)])
    if finite.size == 0 or np.nanmax(finite) == 0:
        limit = 1.0
    else:
        q98 = float(np.nanpercentile(finite, 98))
        step = nice_step(q98 / 4.0)
        limit = np.ceil(q98 / step) * step
    levels = np.linspace(-limit, limit, 17)
    ticks = np.linspace(-limit, limit, 5)
    return levels, ticks, limit


def format_tick(value: float, _: int) -> str:
    return f"{value:g}"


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


def plot_profile(ax, field_latlon: np.ndarray, lat: np.ndarray, x_limit: float, unit: str):
    lat_mask = (lat >= PROFILE_LAT_LIMITS[0]) & (lat <= PROFILE_LAT_LIMITS[1])
    profile_data = field_latlon[lat_mask, :]
    profile_lat = lat[lat_mask]
    lat_mean = np.full(profile_lat.shape, np.nan, dtype=float)
    lat_std = np.full(profile_lat.shape, np.nan, dtype=float)
    valid_rows = np.any(np.isfinite(profile_data), axis=1)
    lat_mean[valid_rows] = np.nanmean(profile_data[valid_rows, :], axis=1)
    lat_std[valid_rows] = np.nanstd(profile_data[valid_rows, :], axis=1)

    ax.fill_betweenx(
        profile_lat,
        lat_mean - lat_std,
        lat_mean + lat_std,
        color="0.82",
        linewidth=0,
        zorder=1,
    )
    ax.plot(lat_mean, profile_lat, color="black", linewidth=0.55, zorder=2)
    ax.axvline(0, color="0.45", linewidth=0.35, zorder=0)
    ax.set_xlim(-x_limit, x_limit)
    ax.set_ylim(PROFILE_LAT_LIMITS)
    ax.set_xticks(np.linspace(-x_limit, x_limit, 3))
    ax.xaxis.set_major_formatter(FuncFormatter(format_tick))
    ax.set_yticks([-45, -30, 0, 30, 60])
    ax.grid(True, color="0.78", linestyle="--", linewidth=0.3, alpha=0.8)
    ax.tick_params(labelsize=TICK_FONTSIZE, length=1.8, width=LINE_WIDTH, pad=1.2)
    for spine in ax.spines.values():
        spine.set_linewidth(LINE_WIDTH)
    ax.set_xlabel(unit, fontsize=TEXT_FONTSIZE, labelpad=1)


def add_colorbar(fig, mesh, ax_map, ticks: np.ndarray, unit: str):
    pos = ax_map.get_position()
    cax = fig.add_axes([pos.x0 + 0.04 * pos.width, pos.y0 - 0.037, pos.width * 0.88, 0.011])
    cbar = fig.colorbar(mesh, cax=cax, orientation="horizontal", extend="both", ticks=ticks)
    cbar.ax.xaxis.set_major_formatter(FuncFormatter(format_tick))
    cbar.ax.tick_params(labelsize=TICK_FONTSIZE, length=1.8, width=LINE_WIDTH, pad=1.2)
    cbar.outline.set_linewidth(LINE_WIDTH)
    cbar.set_label(unit, fontsize=TEXT_FONTSIZE, labelpad=0.5)


def plot_panel(
    fig,
    gs,
    panel_num: int,
    field_latlon: np.ndarray,
    agreement_latlon: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    cmap,
    levels: np.ndarray,
    ticks: np.ndarray,
    x_limit: float,
):
    row = panel_num // 2
    col = panel_num % 2
    norm = mcolors.BoundaryNorm(levels, cmap.N, clip=False)

    ax_map = fig.add_subplot(gs[row, col * 2], projection=ccrs.Robinson())
    ax_profile = fig.add_subplot(gs[row, col * 2 + 1])

    add_map_base(ax_map)
    field_cyc, lon_cyc = add_cyclic_point(field_latlon, coord=lon, axis=1)
    mesh = ax_map.pcolormesh(
        lon_cyc,
        lat,
        field_cyc,
        cmap=cmap,
        norm=norm,
        shading="auto",
        transform=ccrs.PlateCarree(),
        zorder=2,
    )
    add_equator_shadow(ax_map)
    align_profile_to_map(ax_map, ax_profile)

    valid_dots = agreement_latlon & np.isfinite(field_latlon)
    yy, xx = np.where(valid_dots)
    if yy.size:
        ax_map.scatter(
            lon[xx],
            lat[yy],
            s=1.5,
            marker=".",
            color="black",
            linewidths=0,
            transform=ccrs.PlateCarree(),
            zorder=5,
        )

    ax_map.set_title(TITLES[panel_num], fontsize=TITLE_FONTSIZE, pad=2.0)
    ax_map.text(
        0.02,
        1.075,
        LETTERS[panel_num],
        transform=ax_map.transAxes,
        fontsize=PANEL_FONTSIZE,
        fontweight="bold",
        fontstyle="normal",
        ha="left",
        va="center",
    )
    plot_profile(ax_profile, field_latlon, lat, x_limit, UNITS[panel_num])
    add_colorbar(fig, mesh, ax_map, ticks, UNITS[panel_num])


def align_profile_to_map(ax_map, ax_profile):
    map_pos = ax_map.get_position()
    profile_bottom_frac = projected_lat_fraction(PROFILE_LAT_LIMITS[0])
    profile_top_frac = projected_lat_fraction(PROFILE_LAT_LIMITS[1])
    profile_y = map_pos.y0 + map_pos.height * profile_bottom_frac
    profile_height = map_pos.height * (profile_top_frac - profile_bottom_frac)
    profile_width = profile_height * PROFILE_WIDTH_TO_HEIGHT
    profile_x = map_pos.x1 + PROFILE_GAP
    ax_profile.set_position([profile_x, profile_y, profile_width, profile_height])


def projected_lat_fraction(lat_value: float) -> float:
    lats = np.asarray([LAT_LIMITS[0], lat_value, LAT_LIMITS[1]], dtype=float)
    lons = np.zeros(lats.shape, dtype=float)
    y_values = ccrs.Robinson().transform_points(ccrs.PlateCarree(), lons, lats)[:, 1]
    return float((y_values[1] - y_values[0]) / (y_values[2] - y_values[0]))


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
            # Only Greek Delta uses mathsf; retain the original other math fonts.
            "mathtext.sf": math_font(args.symbol_font),
            "mathtext.cal": "cmsy10",
            "axes.linewidth": LINE_WIDTH,
            "savefig.dpi": OUTPUT_DPI,
            "savefig.facecolor": "white",
        }
    )

    with closing(load_workbook(WORKBOOK, read_only=True, data_only=True)) as book:
        lon_raw, lat, fields, masks = read_panel_maps(book)
        cmap = read_colour_map(book, "Map colours")
        cmap.set_under(cmap.colors[0])
        cmap.set_over(cmap.colors[-1])
    lon, order = to_minus180(lon_raw)
    fig = plt.figure(figsize=FIGSIZE, dpi=OUTPUT_DPI)
    gs = fig.add_gridspec(
        2,
        4,
        width_ratios=[4.95, 1.65, 4.95, 1.65],
        height_ratios=[1.0, 1.0],
        left=0.028,
        right=0.992,
        top=0.955,
        bottom=0.065,
        wspace=0.01,
        hspace=-0.25,
    )

    panel_fields = [field_to_latlon(field, order) for field in fields]
    panel_agreements = [mask_to_latlon(mask, order) for mask in masks]

    rad_panel_indices = [0, 2, 3]
    clt_panel_indices = [1]
    # 辐射分量共用同一色阶。
    rad_limit = 20.0
    rad_levels = np.linspace(-rad_limit, rad_limit, 17)
    rad_ticks = np.linspace(-rad_limit, rad_limit, 5)
    clt_levels, clt_ticks, clt_limit = symmetric_levels(
        np.stack([panel_fields[idx] for idx in clt_panel_indices], axis=0)
    )

    for panel_num in range(4):
        if panel_num in rad_panel_indices:
            levels, ticks, x_limit = rad_levels, rad_ticks, rad_limit
        else:
            levels, ticks, x_limit = clt_levels, clt_ticks, clt_limit
        plot_panel(
            fig,
            gs,
            panel_num,
            panel_fields[panel_num],
            panel_agreements[panel_num],
            lon,
            lat,
            cmap,
            levels,
            ticks,
            x_limit,
        )

    save_figure(fig, args.output_dir, OUTPUT_DPI, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
