import argparse
from contextlib import closing
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import ListedColormap, LogNorm
import numpy as np
from openpyxl import load_workbook


# 输入设置。读取随包发布的 Source_Data_ED_Fig1.xlsx。
FIGURE = "ED_Fig1"
WORKBOOK = Path(__file__).resolve().parents[1] / "Source data" / "Source_Data_ED_Fig1.xlsx"
WIDTH, HEIGHT, DPI = 3853, 4958, 740
LEFT = (0.133, 0.553)
BOTTOM = (0.689, 0.400, 0.110)
PANEL_WIDTH, PANEL_HEIGHT = 0.349, 0.236
EDGES = np.linspace(-150, 150, 601)
TICKS = np.arange(-150, 151, 50)


def draw_density(ax, x, y, counts, cmap, norm):
    # 将已占用的分箱映射到画布像素，同时保留不足一个像素的箱中心。
    left, bottom, right, top = ax.bbox.extents
    px0, py0 = np.floor([left, bottom]).astype(int)
    px1, py1 = np.ceil([right, top]).astype(int)
    dx = (right - left) / 300
    dy = (top - bottom) / 300
    x_centres = (np.arange(px0, px1) + .5 - left) / dx - 150
    y_centres = (np.arange(py0, py1) + .5 - bottom) / dy - 150
    x_bin = np.searchsorted(EDGES, x, side="right")
    y_bin = np.searchsorted(EDGES, y, side="right")
    grid = np.zeros((602, 602), dtype=np.uint32)
    grid[y_bin, x_bin] = counts
    peak = grid[np.ix_(np.searchsorted(EDGES, y_centres, side="right"),
                       np.searchsorted(EDGES, x_centres, side="right"))]
    ix = np.floor(left + (x + 150) * dx).astype(int) - px0
    iy = np.floor(bottom + (y + 150) * dy).astype(int) - py0
    np.maximum.at(peak, (iy, ix), counts)
    rgba = cmap(norm(peak), bytes=True)
    rgba[peak == 0, 3] = 0
    ax.imshow(rgba, extent=((px0-left)/dx-150, (px1-left)/dx-150,
                            (py0-bottom)/dy-150, (py1-bottom)/dy-150),
              interpolation="none", origin="lower", aspect="auto")


def draw_panel(fig, index, panel, xy_count, cmap, norm):
    letter, _, component, _period, r, r_squared, *_metrics = panel
    row, col = divmod(index, 2)
    left, bottom = LEFT[col], BOTTOM[row]
    ax = fig.add_axes([left, bottom, PANEL_WIDTH, PANEL_HEIGHT])
    x, y, count = xy_count
    draw_density(ax, x, y, count.astype(np.uint32), cmap, norm)
    ax.plot([-150, 150], [-150, 150], color="black", linewidth=0.65, zorder=3)
    ax.set(xlim=(-150, 150), ylim=(-150, 150), xticks=TICKS, yticks=TICKS)
    ax.tick_params(direction="in", top=True, right=True, labelsize=6,
                   length=2.4, width=0.8, pad=0.8)
    ax.tick_params(axis="y", pad=4)
    fig.text(left + PANEL_WIDTH/2, bottom - .027, f"({letter})",
             ha="center", va="center", fontsize=7, fontweight="bold")
    ax.text(.71, .18, f"R²= {r_squared:.2f}\nr = {r:.2f}", transform=ax.transAxes,
            fontsize=7, ha="left", va="center", linespacing=1.2)
    if col == 0:
        fig.text(.069, bottom + PANEL_HEIGHT/2 + .017, component, rotation=90,
                 ha="center", va="center", fontsize=7.5, fontweight="bold")
    if row == 0:
        ax.set_title(("First 15 years", "Last 15 years")[col],
                     fontsize=7.5, fontweight="bold", pad=1.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path.cwd(),
                        help="Figure output directory (default: current directory).")
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "axes.linewidth": 0.9, "pdf.fonttype": 42, "svg.fonttype": "none"})

    # 分箱计数、相关统计量和色表全部来自工作簿。
    with closing(load_workbook(WORKBOOK, read_only=True, data_only=True)) as book:
        panels = list(book["Panels"].iter_rows(min_row=2, values_only=True))
        coordinates = [np.asarray(list(book[panel[1]].iter_rows(min_row=2, values_only=True)), dtype=float).T
                       for panel in panels]
        rgb = [row[1:] for row in book["Density colours"].iter_rows(min_row=2, values_only=True)]

    cmap = ListedColormap(rgb)
    norm = LogNorm(1, 1000, clip=True)
    fig = plt.figure(figsize=(WIDTH/DPI, HEIGHT/DPI), dpi=DPI, facecolor="white")
    for i, (panel, points) in enumerate(zip(panels, coordinates)):
        draw_panel(fig, i, panel, points, cmap, norm)
    fig.text(.517, .963, "Land 60S-60N Multi-Model JJA daily output",
             ha="center", va="center", fontsize=9.9)
    fig.text(.516, .045, r"$\Delta$RHS (W m$^{-2}$)", ha="center", va="center", fontsize=10)
    fig.text(.041, .517, r"Kernel-derived $\Delta$RHS (W m$^{-2}$)", rotation=90,
             ha="center", va="center", fontsize=10)
    cax = fig.add_axes([.930, .110, .020, .815])
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, ticks=[1, 10, 100, 1000])
    cb.ax.set_yticklabels(["1", "10", "10²", "10³"])
    cb.ax.tick_params(labelsize=6, length=2, width=.6, pad=1.4, direction="in")
    cb.outline.set_linewidth(.5)
    cb.minorticks_off()

    # 以论文图号命名，输出三种格式。
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf", "svg"):
        target = args.output_dir / f"{FIGURE}.{suffix}"
        fig.savefig(target, dpi=DPI, facecolor="white")
        print(target)
    plt.close(fig)


if __name__ == "__main__":
    main()

