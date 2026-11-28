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
from matplotlib.ticker import FuncFormatter
from matplotlib import rcParams
from matplotlib import font_manager
import numpy as np

# 输入设置。读取随包发布的 Source_Data_Fig2.xlsx。
FIGURE = "Fig2"
WORKBOOK = Path(__file__).resolve().parents[1] / "Source data" / f"Source_Data_{FIGURE}.xlsx"


TITLES = [
    r"$\mathsf{\Delta} \mathrm{var}(T^{\mathcal{\prime}})$",
    r"Contribution of $R^{\mathcal{\prime}}{}_{\mathrm{cld}}$ to $\mathsf{\Delta} \mathrm{var}(T^{\mathcal{\prime}})$",
    r"Contribution of THF to $\mathsf{\Delta} \mathrm{var}(T^{\mathcal{\prime}})$",
    r"Contribution of $R^{\mathcal{\prime}}{}_{\mathrm{alb}}$ to $\mathsf{\Delta} \mathrm{var}(T^{\mathcal{\prime}})$",
    r"Contribution of $R^{\mathcal{\prime}}{}_{\mathrm{RH}}$ to $\mathsf{\Delta} \mathrm{var}(T^{\mathcal{\prime}})$",
    r"Contribution of $R^{\mathcal{\prime}}{}_{\mathrm{Ta}}$ to $\mathsf{\Delta} \mathrm{var}(T^{\mathcal{\prime}})$",
]

LETTERS = list("abcdef")
LEVELS = np.arange(-3.8, 3.8001, 0.2)
PROFILE_XLIM = (-3.0, 3.0)
LAT_LIMITS = (-60.0, 60.0)
PROFILE_LAT_MIN = -45.0
PROFILE_LAT_LIMITS = (PROFILE_LAT_MIN, LAT_LIMITS[1])
FIGSIZE = (180.0 / 25.4, 108.0 / 25.4)
OUTPUT_DPI = 450

TITLE_FONTSIZE = 7
TEXT_FONTSIZE = 6
TICK_FONTSIZE = 5
PANEL_FONTSIZE = 8
LINE_WIDTH = 0.45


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


def map_latitude_fraction(ax, latitude: float) -> float:
    y_min = ax.projection.transform_point(0.0, LAT_LIMITS[0], ccrs.PlateCarree())[1]
    y_max = ax.projection.transform_point(0.0, LAT_LIMITS[1], ccrs.PlateCarree())[1]
    y_lat = ax.projection.transform_point(0.0, latitude, ccrs.PlateCarree())[1]
    return np.clip((y_lat - y_min) / (y_max - y_min), 0.0, 1.0)


def align_profile_bottom_to_map_latitude(ax_map, ax_profile, latitude: float):
    ax_map.apply_aspect()
    map_pos = ax_map.get_position()
    profile_pos = ax_profile.get_position()
    bottom = map_pos.y0 + map_pos.height * map_latitude_fraction(ax_map, latitude)
    ax_profile.set_position([profile_pos.x0, bottom, profile_pos.width, map_pos.y1 - bottom])


def plot_profile(ax, field_latlon: np.ndarray, lat: np.ndarray):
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
    ax.set_xlim(PROFILE_XLIM)
    ax.set_ylim(PROFILE_LAT_LIMITS)
    ax.set_xticks(np.arange(-3, 3.1, 1.5))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.set_yticks(np.array([-45, -30, 0, 30, 60]))
    ax.grid(True, color="0.78", linestyle="--", linewidth=0.3, alpha=0.8)
    ax.tick_params(labelsize=TICK_FONTSIZE, length=1.8, width=LINE_WIDTH, pad=1.2)
    for spine in ax.spines.values():
        spine.set_linewidth(LINE_WIDTH)
    ax.set_xlabel(r"K$^2$", fontsize=TEXT_FONTSIZE, labelpad=1)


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
    avg: str,
    rms: str,
):
    row = panel_num // 2
    col = panel_num % 2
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

    if agreement_latlon is not None:
        valid_dots = agreement_latlon & np.isfinite(field_latlon)
        yy, xx = np.where(valid_dots)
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
    ax_map.text(
        0.60,
        0.075,
        f"Mean: {avg}, RMS: {rms}",
        transform=ax_map.transAxes,
        fontsize=TEXT_FONTSIZE,
        ha="center",
        va="center",
        color="black",
        zorder=6,
    )

    plot_profile(ax_profile, field_latlon, lat)
    align_profile_bottom_to_map_latitude(ax_map, ax_profile, PROFILE_LAT_MIN)
    return mesh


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
            # Restore the original dejavusans prime glyph from cmsy10.
            "mathtext.cal": "cmsy10",
            # Only Greek Delta uses the mathsf role, mapped explicitly to Symbol.
            "mathtext.sf": math_font(args.symbol_font),
            "savefig.bbox": None,
            "savefig.dpi": OUTPUT_DPI,
            "savefig.facecolor": "white",
        }
    )
    with closing(load_workbook(WORKBOOK, read_only=True, data_only=True)) as book:
        lon_raw, lat, fields, masks = read_panel_maps(book)
        cmap = read_colour_map(book, "Map colours")
        cmap.set_under(cmap.colors[0])
        cmap.set_over(cmap.colors[-1])
        stats = {row[0]: (str(row[1]), str(row[2])) for row in book["Map statistics"].iter_rows(min_row=2, values_only=True)}
    lon, order = to_minus180(lon_raw)

    norm = mcolors.BoundaryNorm(LEVELS, cmap.N, clip=False, extend="neither")

    fig = plt.figure(figsize=FIGSIZE, dpi=OUTPUT_DPI)
    gs = fig.add_gridspec(
        3,
        4,
        width_ratios=[4.7, 1.16, 4.7, 1.16],
        height_ratios=[1.0, 1.0, 1.0],
        left=0.035,
        right=0.985,
        top=0.965,
        bottom=0.14,
        wspace=0.12,
        hspace=0.30,
    )

    mappable = None
    for panel_num in range(6):
        field = field_to_latlon(fields[panel_num], order)
        agreement = mask_to_latlon(masks[panel_num], order)
        avg, rms = stats[LETTERS[panel_num]]

        mappable = plot_panel(
            fig,
            gs,
            panel_num,
            field,
            agreement,
            lon,
            lat,
            cmap,
            norm,
            avg,
            rms,
        )

    cax = fig.add_axes([0.09, 0.05, 0.82, 0.028])
    cbar = fig.colorbar(
        mappable,
        cax=cax,
        orientation="horizontal",
        extend="both",
        ticks=np.arange(-4, 4.1, 1),
    )
    cbar.ax.tick_params(labelsize=TICK_FONTSIZE, length=2, width=LINE_WIDTH, pad=1.5)
    cbar.outline.set_linewidth(LINE_WIDTH)
    cbar.set_label(r"K$^2$", fontsize=TEXT_FONTSIZE, labelpad=1)

    save_figure(fig, args.output_dir, OUTPUT_DPI)
    plt.close(fig)


if __name__ == "__main__":
    main()
