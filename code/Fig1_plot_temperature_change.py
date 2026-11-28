"""Plot summertime temperature changes and regional distributions."""

from __future__ import annotations

import logging
import argparse
from contextlib import closing
from pathlib import Path

from openpyxl import load_workbook

import matplotlib

matplotlib.use("Agg")

import cartopy.crs as ccrs
from cartopy.util import add_cyclic_point
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib import font_manager, rcParams
from matplotlib.patches import FancyArrowPatch
from matplotlib.ticker import FuncFormatter, MultipleLocator, NullLocator
import numpy as np


# 输入设置。读取随包发布的 Source_Data_Fig1.xlsx。
FIGURE = "Fig1"
WORKBOOK = Path(__file__).resolve().parents[1] / "Source data" / f"Source_Data_{FIGURE}.xlsx"
MAP_WORKSHEETS = ('Mean temperature', 'Temperature variance', 'Hot extremes')
DENSITY_WORKSHEETS = ("d E NAM", "e W EUR", "f E ASI", "g E SAM", "h S AFR", "i E AUS")


FIG_WIDTH_MM = 180
FIG_HEIGHT_MM = 122
FIGSIZE = (FIG_WIDTH_MM / 25.4, FIG_HEIGHT_MM / 25.4)
OUTPUT_DPI = 450

FONT_SIZE = 6.2
TITLE_SIZE = 6.8
PANEL_SIZE = 8
PDF_PANEL_LABEL_X = -0.078
TICK_SIZE = 5.2
LINE_WIDTH = 0.55
PDF_ARROW_COLOR = "red"
PDF_DELTA_LABEL_PAD = 0.012
PDF_DELTA_LABEL_TOP_PAD = 0.025

MAP_TITLES = [
    r"$\mathsf{\Delta} \overline{T}$",
    r"$\mathsf{\Delta} \mathrm{var}(T^{\mathcal{\prime}})$",
    r"$\mathsf{\Delta} \overline{T}_{\mathrm{HE}} - \mathsf{\Delta} \overline{T}$",
]
MAP_UNITS = ["K", r"K$^2$", "K"]
MAP_LEVELS = [
    np.linspace(-5.0, 5.0, 41),
    np.linspace(-4.0, 4.0, 41),
    np.linspace(-2.0, 2.0, 41),
]
CBAR_TICKS = [
    np.round(np.linspace(-5.0, 5.0, 11), 6),
    np.round(np.linspace(-4.0, 4.0, 11), 6),
    np.round(np.linspace(-2.0, 2.0, 11), 6),
]

REGION_BOXES = [
    ((112, 122), (22, 37)),
    ((-96, -81), (30, 40)),
    ((-1, 14), (44, 54)),
    ((144, 154), (-39, -24)),
    ((-55, -40), (-25, -15)),
    ((23, 33), (-30, -15)),
]
MAP_AREA_SET = ["CHNeast", "USeast", "EURwest", "AUS", "SA", "AFsouth"]
AREA_NAMES = {
    "CHNeast": "E. ASI",
    "USeast": "E. NAM",
    "EURwest": "W. EUR",
    "SA": "E. SAM",
    "AUS": "E. AUS",
    "AFsouth": "S. AFR",
}
# Physical layout: density axes width:height = 45:30 mm. Robinson maps
# retain their projection aspect (~1.97:1), centred in 51.5 x 29 mm slots.
# Include colorbar tick labels in each column's occupied width.
COLUMN_CENTERS = [31.25 / FIG_WIDTH_MM, 90.75 / FIG_WIDTH_MM, 150.25 / FIG_WIDTH_MM]
PDF_WIDTH = 45 / FIG_WIDTH_MM
PDF_HEIGHT = 30 / FIG_HEIGHT_MM
PDF_TOP_Y = 85.5 / FIG_HEIGHT_MM
PDF_BOTTOM_Y = 9 / FIG_HEIGHT_MM
MAP_WIDTH = 51.5 / FIG_WIDTH_MM
MAP_HEIGHT = 29 / FIG_HEIGHT_MM
# Centre the map/colorbar row exactly between the two density-row centres.
MAP_Y = (PDF_TOP_Y + PDF_BOTTOM_Y + PDF_HEIGHT - MAP_HEIGHT) / 2
CBAR_WIDTH = 1.5 / FIG_WIDTH_MM
CBAR_PAD = 1.2 / FIG_WIDTH_MM
MAP_GROUP_WIDTH = MAP_WIDTH + CBAR_PAD + CBAR_WIDTH + 5.3 / FIG_WIDTH_MM
PDF_PANELS = [
    ("d", "USeast", "JJA", (COLUMN_CENTERS[0] - PDF_WIDTH / 2, PDF_TOP_Y, PDF_WIDTH, PDF_HEIGHT)),
    ("e", "EURwest", "JJA", (COLUMN_CENTERS[1] - PDF_WIDTH / 2, PDF_TOP_Y, PDF_WIDTH, PDF_HEIGHT)),
    ("f", "CHNeast", "JJA", (COLUMN_CENTERS[2] - PDF_WIDTH / 2, PDF_TOP_Y, PDF_WIDTH, PDF_HEIGHT)),
    ("g", "SA", "DJF", (COLUMN_CENTERS[0] - PDF_WIDTH / 2, PDF_BOTTOM_Y, PDF_WIDTH, PDF_HEIGHT)),
    ("h", "AFsouth", "DJF", (COLUMN_CENTERS[1] - PDF_WIDTH / 2, PDF_BOTTOM_Y, PDF_WIDTH, PDF_HEIGHT)),
    ("i", "AUS", "DJF", (COLUMN_CENTERS[2] - PDF_WIDTH / 2, PDF_BOTTOM_Y, PDF_WIDTH, PDF_HEIGHT)),
]
MAP_PANEL_POSITIONS = [
    (COLUMN_CENTERS[0] - MAP_GROUP_WIDTH / 2, MAP_Y, MAP_WIDTH, MAP_HEIGHT),
    (COLUMN_CENTERS[1] - MAP_GROUP_WIDTH / 2, MAP_Y, MAP_WIDTH, MAP_HEIGHT),
    (COLUMN_CENTERS[2] - MAP_GROUP_WIDTH / 2, MAP_Y, MAP_WIDTH, MAP_HEIGHT),
]

REGION_INDEX = {area: i for i, area in enumerate(("CHNeast", "USeast", "EURwest", "SA", "AUS", "AFsouth"))}
SSN_INDEX = {"JJA": 0, "DJF": 1}
SSN_EXTREME = [
    [MAP_TITLES[2], MAP_TITLES[2], MAP_TITLES[2], "Cold Wave", "Cold Wave", "Cold Wave"],
    ["Cold Wave", "Cold Wave", "Cold Wave", MAP_TITLES[2], MAP_TITLES[2], MAP_TITLES[2]],
]


def format_g(value: float, _) -> str:
    return f"{value:g}"


def read_grid(sheet):
    """Read a latitude-by-longitude table as a longitude-by-latitude array."""
    rows = iter(sheet.values)
    lon = np.asarray(next(rows)[1:], dtype=float)
    data = np.asarray(list(rows), dtype=float)
    return lon, data[:, 0], data[:, 1:].T


def read_colour_map(book, name):
    rgb = [row[1:4] for row in book[name].iter_rows(min_row=2, values_only=True)]
    return mcolors.ListedColormap(rgb)


def load_map_data(book):
    # 网格数值与模式一致性分别列在对应工作表。
    fields, masks = [], []
    for letter, label in zip("abc", MAP_WORKSHEETS):
        lon, lat, field = read_grid(book[f"{letter} {label}"])
        _, _, mask = read_grid(book[f"{letter} Model agreement"])
        fields.append(field)
        masks.append(mask == 1)
    return lon, lat, fields, masks, read_colour_map(book, "Map colours")


def load_pdf_data(book):
    # 各区的密度曲线、直方图和标注均来自工作簿。
    curves = {}
    for letter, name in zip("defghi", DENSITY_WORKSHEETS):
        curves[letter] = np.asarray(list(book[name].iter_rows(min_row=2, values_only=True)), dtype=float).T
    means = {row[0]: row[3:7] for row in book["Regional means"].iter_rows(min_row=2, values_only=True)}
    return curves, means


def to_minus180(lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lon_new = ((lon + 180.0) % 360.0) - 180.0
    order = np.argsort(lon_new)
    return lon_new[order], order


def field_to_latlon(field_lonlat: np.ndarray, order: np.ndarray) -> np.ndarray:
    return np.asarray(field_lonlat, dtype=float).T[:, order]


def mask_to_latlon(mask_lonlat: np.ndarray, order: np.ndarray) -> np.ndarray:
    return np.asarray(mask_lonlat, dtype=bool).T[:, order]


def add_region_boxes(ax: plt.Axes) -> None:
    for lon_range, lat_range in REGION_BOXES:
        lon0, lon1 = lon_range
        lat0, lat1 = lat_range
        ax.plot(
            [lon0, lon0, lon1, lon1, lon0],
            [lat0, lat1, lat1, lat0, lat0],
            color="black",
            linewidth=0.48,
            transform=ccrs.PlateCarree(),
            zorder=6,
        )


def add_equator_shadow(ax: plt.Axes) -> None:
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


def add_panel_letter(ax: plt.Axes, letter: str, x: float = -0.055, y: float = 1.10) -> None:
    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        fontsize=PANEL_SIZE,
        fontweight="bold",
        fontstyle="normal",
        ha="left",
        va="top",
    )


def plot_map_panel(
    fig: plt.Figure,
    ax: plt.Axes,
    cax: plt.Axes,
    panel_num: int,
    field: np.ndarray,
    mask: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    cmap: mcolors.ListedColormap,
) -> None:
    ax.set_global()
    ax.set_facecolor("white")
    ax.coastlines(resolution="110m", linewidth=0.35, color="0.28", zorder=4)
    ax.spines["geo"].set_linewidth(0.6)

    levels = MAP_LEVELS[panel_num]
    color_bins = len(levels) - 1
    panel_cmap = cmap if cmap.N >= color_bins else cmap.resampled(color_bins)
    norm = mcolors.BoundaryNorm(levels, panel_cmap.N, clip=False)
    field_cyc, lon_cyc = add_cyclic_point(field, coord=lon, axis=1)
    mesh = ax.pcolormesh(
        lon_cyc,
        lat,
        field_cyc,
        cmap=panel_cmap,
        norm=norm,
        shading="auto",
        transform=ccrs.PlateCarree(),
        zorder=2,
    )
    add_equator_shadow(ax)
    add_region_boxes(ax)

    yy, xx = np.where(mask & np.isfinite(field))
    ax.scatter(
        lon[xx],
        lat[yy],
        s=0.58,  # Same significance points, sized for the 180 mm canvas.
        marker=".",
        color="black",
        linewidths=0,
        transform=ccrs.PlateCarree(),
        zorder=5,
    )

    ax.set_title(MAP_TITLES[panel_num], fontsize=TITLE_SIZE, pad=2.0)
    # Align map letters with the density letters in the same column.
    panel_x = (MAP_GROUP_WIDTH / 2 + PDF_WIDTH * (PDF_PANEL_LABEL_X - 0.5)) / MAP_WIDTH
    add_panel_letter(ax, "abc"[panel_num], x=panel_x, y=1.08)

    cbar = fig.colorbar(
        mesh,
        cax=cax,
        orientation="vertical",
        extend="both",
        drawedges=False,
        ticks=CBAR_TICKS[panel_num],
    )
    cbar.ax.yaxis.set_major_formatter(FuncFormatter(format_g))
    cbar.ax.yaxis.set_minor_locator(NullLocator())
    cbar.ax.tick_params(
        axis="y",
        which="major",
        labelsize=TICK_SIZE,
        length=2,
        width=LINE_WIDTH,
        pad=1.2,
        left=False,
        right=True,
    )
    cbar.ax.tick_params(axis="y", which="minor", length=0, left=False, right=False)
    if cbar.solids is not None:
        cbar.solids.set_rasterized(False)
        cbar.solids.set_edgecolor("face")
        cbar.solids.set_linewidth(0)
    cbar.outline.set_linewidth(LINE_WIDTH)
    cbar.ax.set_title(MAP_UNITS[panel_num], fontsize=FONT_SIZE, pad=1.5)


def round_to_2(value: float) -> float:
    return float(np.round(value * 100.0) / 100.0)


def diff_text(value: float) -> tuple[str, str]:
    rounded = round_to_2(value)
    if rounded >= 0:
        return "red", f"+ {rounded:g}K"
    return "blue", f"- {abs(rounded):g}K"


def format_signed_k(value: float) -> str:
    rounded = round_to_2(value)
    if rounded >= 0:
        return f"+ {rounded:g} K"
    return f"- {abs(rounded):g} K"


def plot_pdf_panel(
    ax: plt.Axes,
    curves: np.ndarray,
    means: tuple,
    letter: str,
    area: str,
    season: str,
) -> None:
    ssn_num = SSN_INDEX[season]
    area_num = REGION_INDEX[area]
    x_fst, pdf_fst, centers_fst, freq_fst, x_lst, pdf_lst, centers_lst, freq_lst = curves
    x_fst_avg, x_lst_avg, back_fst_avg, back_lst_avg = means
    diff_avg = x_lst_avg - x_fst_avg

    ax.fill_between(centers_fst, 0, freq_fst, color=(170 / 255, 170 / 255, 170 / 255), alpha=0.5, linewidth=0)
    ax.fill_between(centers_lst, 0, freq_lst, color=(250 / 255, 181 / 255, 157 / 255), alpha=0.5, linewidth=0)
    ax.plot(x_fst, pdf_fst, color=(101 / 255, 104 / 255, 104 / 255), linewidth=0.65)
    ax.plot(x_lst, pdf_lst, color=(0.85, 0.325, 0.098), linewidth=0.65)

    fst_idx = int(np.nanargmin(np.abs(x_fst - x_fst_avg)))
    lst_idx = int(np.nanargmin(np.abs(x_lst - x_lst_avg)))
    x_1 = float(x_fst[fst_idx])
    x_2 = float(x_lst[lst_idx])
    pdf_1 = float(pdf_fst[fst_idx])
    pdf_2 = float(pdf_lst[lst_idx])
    ax.plot([x_1, x_1], [0, pdf_1], color="black", linestyle="--", linewidth=0.5, dashes=(3, 2))
    ax.plot([x_2, x_2], [0, pdf_2], color="black", linestyle="--", linewidth=0.5, dashes=(3, 2))
    ax.plot(x_fst + x_2 - x_1, pdf_fst, color="black", linestyle="--", linewidth=0.45, dashes=(2, 2))

    y_arrow = max(pdf_1, pdf_2) + 0.02
    y_delta_label = y_arrow + PDF_DELTA_LABEL_PAD
    ax.annotate(
        "",
        xy=(x_2, y_arrow),
        xytext=(x_1, y_arrow),
        arrowprops={
            "arrowstyle": "-|>",
            "color": PDF_ARROW_COLOR,
            "linewidth": 0.9,
            "shrinkA": 0,
            "shrinkB": 0,
            "mutation_scale": 8,
        },
    )
    ax.text(
        (x_1 + x_2) / 2.0,
        y_delta_label,
        rf"$\mathsf{{\Delta}} \overline{{T}}$: {format_signed_k(diff_avg)}",
        color=PDF_ARROW_COLOR,
        fontsize=FONT_SIZE,
        ha="center",
        va="bottom",
    )

    if max(abs(float(np.nanmin(x_fst))), float(np.nanmax(x_lst))) > 15:
        ax.set_xlim(-20, 20)
        ax.set_xticks(np.arange(-20, 21, 5))
    else:
        ax.set_xlim(-15, 15)
        ax.set_xticks(np.arange(-15, 16, 5))

    pdf_max = float(np.nanmax(np.concatenate([pdf_fst, pdf_lst])))
    if pdf_max > 0.2:
        ylim_top = 0.3
    elif pdf_max > 0.18:
        ylim_top = 0.25
    else:
        ylim_top = 0.2
    ylim_top = max(ylim_top, np.ceil((y_delta_label + PDF_DELTA_LABEL_TOP_PAD) / 0.05) * 0.05)
    ax.set_ylim(0, ylim_top)
    ax.set_yticks(np.arange(0, ylim_top + 0.001, 0.1))

    ax.xaxis.set_minor_locator(MultipleLocator(5))
    ax.yaxis.set_minor_locator(MultipleLocator(0.05))
    ax.tick_params(axis="both", which="major", labelsize=TICK_SIZE, length=2, width=0.45, direction="in", top=True, right=True)
    ax.tick_params(axis="both", which="minor", length=1.5, width=0.35, direction="in", top=True, right=True)
    for spine in ax.spines.values():
        spine.set_linewidth(0.45)
        spine.set_color("0.3")

    diff_avg_back = back_lst_avg - back_fst_avg
    extreme_text = SSN_EXTREME[ssn_num][area_num]
    extreme_color = "red"
    diff_value = diff_avg_back - diff_avg
    diff_color, diff_label = diff_text(diff_value)

    ax.text(0.85, 0.90, extreme_text, color=extreme_color, fontsize=FONT_SIZE, transform=ax.transAxes, ha="center", va="top")
    ax.text(0.85, 0.76, diff_label, color=diff_color, fontsize=FONT_SIZE, transform=ax.transAxes, ha="center", va="top")
    ax.set_title(AREA_NAMES[area], fontsize=TITLE_SIZE, pad=1.2)
    ax.set_xlabel("T anomalies [K]", fontsize=FONT_SIZE, labelpad=1.0)
    ax.set_ylabel(r"Probability density (K$^{-1}$)", fontsize=FONT_SIZE, labelpad=1.0)
    add_panel_letter(ax, letter, x=PDF_PANEL_LABEL_X, y=1.12)


def data_to_figure_xy(fig: plt.Figure, ax: plt.Axes, lon: float, lat: float) -> tuple[float, float]:
    display_xy = ccrs.PlateCarree()._as_mpl_transform(ax).transform((lon, lat))
    figure_xy = fig.transFigure.inverted().transform(display_xy)
    return float(figure_xy[0]), float(figure_xy[1])


def region_centers_in_figure(fig: plt.Figure, ax: plt.Axes) -> dict[str, tuple[float, float]]:
    centers = {}
    for name, (lon_range, lat_range) in zip(MAP_AREA_SET, REGION_BOXES):
        lon = sum(lon_range) / 2.0
        lat = sum(lat_range) / 2.0
        centers[name] = data_to_figure_xy(fig, ax, lon, lat)
    return centers


def add_connection_arrow(fig: plt.Figure, start: tuple[float, float], end: tuple[float, float], rad: float) -> None:
    arrow = FancyArrowPatch(
        start,
        end,
        transform=fig.transFigure,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>",
        mutation_scale=7,
        linewidth=0.85,
        color="#d40000",
        shrinkA=0,
        shrinkB=0,
        zorder=10,
    )
    fig.add_artist(arrow)


def add_arrows(fig: plt.Figure, map_ax: plt.Axes, pdf_axes: dict[str, plt.Axes]) -> None:
    fig.canvas.draw()
    starts = region_centers_in_figure(fig, map_ax)
    positions = {area: ax.get_position() for area, ax in pdf_axes.items()}
    targets = {
        "USeast": (positions["USeast"].x1 + 0.018, positions["USeast"].y0 - 0.028, 0.20),
        "EURwest": (positions["EURwest"].x1 - 0.018 - 2 / FIG_WIDTH_MM, positions["EURwest"].y0 - 0.030, 0.08),
        "CHNeast": (positions["CHNeast"].x0 - 0.018, positions["CHNeast"].y0 - 0.012, -0.18),
        "SA": (positions["SA"].x1 + 0.018, positions["SA"].y1 + 0.030, -0.18),
        "AFsouth": ((positions["AFsouth"].x0 + positions["AFsouth"].x1) / 2.0, positions["AFsouth"].y1 + 0.034, 0.00),
        "AUS": (positions["AUS"].x0 - 0.018, positions["AUS"].y1 + 0.030, 0.18),
    }
    for area, (end_x, end_y, rad) in targets.items():
        add_connection_arrow(fig, starts[area], (end_x, end_y), rad)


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
    logging.getLogger("fontTools").setLevel(logging.ERROR)
    normal_font = font_manager.FontProperties(fname=font_manager.findfont(
        font_manager.FontProperties(family=["Arial", "Helvetica", "DejaVu Sans"])
    )).get_name()
    rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": FONT_SIZE,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "mathtext.fontset": "custom",
            "mathtext.rm": normal_font,
            "mathtext.it": f"{normal_font}:italic",
            "mathtext.bf": f"{normal_font}:bold",
            # Mark Greek letters explicitly with mathsf; only those use Symbol.
            "mathtext.sf": math_font(args.symbol_font),
            "mathtext.cal": "cmsy10",
            "savefig.bbox": None,
            "savefig.dpi": OUTPUT_DPI,
            "savefig.facecolor": "white",
        }
    )

    with closing(load_workbook(WORKBOOK, read_only=True, data_only=True)) as book:
        lon_raw, lat, fields, masks, cmap = load_map_data(book)
        curves, means = load_pdf_data(book)
    lon, order = to_minus180(lon_raw)

    fig = plt.figure(figsize=FIGSIZE, dpi=OUTPUT_DPI)
    fig.patch.set_facecolor("white")

    pdf_axes = {}
    for letter, area, season, position in PDF_PANELS:
        ax = fig.add_axes(position)
        plot_pdf_panel(ax, curves[letter], means[letter], letter, area, season)
        pdf_axes[area] = ax

    map_axes = []
    for panel_num, position in enumerate(MAP_PANEL_POSITIONS):
        ax = fig.add_axes(position, projection=ccrs.Robinson())
        cax = fig.add_axes([position[0] + position[2] + CBAR_PAD, position[1] + 1.8 / FIG_HEIGHT_MM, CBAR_WIDTH, position[3] - 3.6 / FIG_HEIGHT_MM])
        field = field_to_latlon(fields[panel_num], order)
        mask = mask_to_latlon(masks[panel_num], order)
        plot_map_panel(fig, ax, cax, panel_num, field, mask, lon, lat, cmap)
        map_axes.append(ax)

    add_arrows(fig, map_axes[1], pdf_axes)

    save_figure(fig, args.output_dir, OUTPUT_DPI, bbox_inches=None)
    plt.close(fig)


if __name__ == "__main__":
    main()
