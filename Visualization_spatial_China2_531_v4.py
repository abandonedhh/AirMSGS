
# -*- coding: utf-8 -*-
"""
第三个数据集（China2：全国城市）空间可视化最终统一版
改进：
1. DEM 只保留中国边界内，边界外全部显示为灰色
2. PM2.5 / Residual 色条范围按当前样本自动计算（与北京图一致）
3. 采用按 Beijing35 最终图反推的固定画布与固定轴域布局
4. 同时统一每个子图宽度、子图高度、子图到 colorbar 的留白和 colorbar 宽度
5. 横坐标固定显示 4 个内部刻度，避免第一个/最后一个刻度顶到坐标轴边界
6. 当前绘图对象为“城市”，不是“站点”
"""

from __future__ import annotations
import os
import math
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator, FixedLocator
from mpl_toolkits.axes_grid1 import make_axes_locatable
import geopandas as gpd
import rasterio
from rasterio.windows import from_bounds
from rasterio.enums import Resampling
from rasterio.features import geometry_mask


# =========================================================
# 1. 路径与参数（方式2：直接改这里）
# =========================================================
DEM_PATH = r"D:\Project\AQIbeijng\visualization_outputs_spatial\China1\全国DEM数据.tif"
BOUNDARY_PATH = r"D:\Project\AQIbeijng\visualization_outputs_spatial\China1\中国_省.geojson"
CSV_PATH = r"D:\Project\AQIbeijng\visualization_outputs_spatial\China2\china2_spatial_data_day1_mean_sample0_all_cities_matched.csv"
SAVE_DIR = r"D:\Project\AQIbeijng\visualization_outputs_spatial\China2"
os.makedirs(SAVE_DIR, exist_ok=True)
OUTPUT_NAME = "china2_day1_spatial_visualization_cities_531_v4.png"

POLLUTANT_NAME = "PM2.5"
TIME_TAG = "Day 1"

TARGET_CITY = None

FIGSIZE = (18, 5.426)  # 与 Beijing35 最终导出图的显示比例对齐
SCATTER_SIZE = 9
DPI = 600

# =========================================================
# 与 Beijing35 图严格统一的版式参数
# =========================================================
# 说明：
# 原 China2 代码使用 plt.subplots + tight_layout + make_axes_locatable，
# 由于全国地图的经纬度范围与北京图不同，Matplotlib/GeoPandas 会自动调整地图轴比例，
# 导致“子图右侧 — colorbar”以及整体画布留白看起来与 Beijing35 不一致。
#
# 这里改为固定画布 + 固定轴域位置：
# 1) DPI 保持 Beijing35 一致；
# 2) FIGSIZE 的显示比例按 Beijing35 最终导出图设置；
# 3) 三个地图主轴的位置、宽度和高度固定；
# 4) 每个 colorbar 与对应主图之间的水平距离固定；
# 5) 保存时不使用 bbox_inches="tight"，避免不同标题/刻度文字导致输出图片像素尺寸被自动裁剪。
USE_BEIJING35_FIXED_LAYOUT = True
SAVE_WITH_EXACT_CANVAS = True

# 以下轴域参数按 Beijing35 当前版式设定（figure fraction）。
# 如果后续 Beijing35 代码也改了 FIGSIZE、DPI 或 tight_layout 版式，再同步微调这里即可。
# 这些参数按你提供的 Beijing35 最终图反推得到：
# 主图宽度约 499 px，主图高度约 359 px；
# 主图右侧到色条的间距约 9 px；色条宽度约 22–23 px。
# 因此这里不再使用上一版偏窄的 0.22771 主图宽度，
# 而是使用 0.24377，使 China2 每个子图宽度与 Beijing35 / China1 对齐。
MAP_AXES_POSITIONS = [
    [0.04397, 0.09562, 0.24377, 0.58185],
    [0.37714, 0.09562, 0.24377, 0.58185],
    [0.71031, 0.09562, 0.24377, 0.58185],
]
CBAR_WIDTH_RATIO = 0.045
CBAR_PAD_INCH = 0.08
CBAR_PAD_FIG = CBAR_PAD_INCH / FIGSIZE[0]
CBAR_POSITIONS = [
    [x + w + CBAR_PAD_FIG, y, w * CBAR_WIDTH_RATIO, h]
    for x, y, w, h in MAP_AXES_POSITIONS
]

BOUNDARY_COLOR = "#6e6e6e"
BOUNDARY_LINEWIDTH = 0.85

SCALEBAR_LENGTH_KM = 500

DEM_ALPHA = 0.14
DEM_MAX_SIZE = 1500

# 边界外背景色：与北京图风格接近的灰色
OUTSIDE_BG_COLOR = "#d3d3d3"  #"#c6c6c6"

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["axes.unicode_minus"] = False


# =========================================================
# 2. 工具函数
# =========================================================
def lon_formatter(x, pos):
    return f"{x:.1f}°E"


def lat_formatter(y, pos):
    return f"{y:.1f}°N"


def get_inside_ticks(vmin, vmax, num_ticks=4):
    """
    生成不贴边的内部刻度。

    说明：
    LinearLocator(numticks=4) 会把第一个和最后一个刻度直接放在 xlim 两端，
    视觉上会出现“80 和 130 顶到坐标轴边界”的问题。
    这里改为在坐标范围内部均匀取 4 个位置，效果更接近 Beijing35 图中
    横坐标刻度位于主图内部的版式。
    """
    vmin = float(vmin)
    vmax = float(vmax)
    if not np.isfinite(vmin) or not np.isfinite(vmax) or abs(vmax - vmin) < 1e-12:
        return np.array([vmin], dtype=float)

    # 取 6 等分中的内部 4 个点：20%、40%、60%、80%。
    # 这样既保证正好 4 个数字，又保证第一个/最后一个不会贴到坐标轴边界。
    return np.linspace(vmin, vmax, num_ticks + 2)[1:-1]


def load_plot_data(csv_path, target_city=None):
    df = pd.read_csv(csv_path, encoding="utf-8-sig")

    required_cols = ["lon", "lat", "true_value", "pred_value", "residual"]
    for c in required_cols:
        if c not in df.columns:
            raise ValueError(f"输入文件缺少必要列: {c}")

    if target_city is not None:
        if "city" not in df.columns:
            raise ValueError("当前 csv 中没有 city 列，无法按城市筛选。")
        df = df[df["city"].astype(str).str.strip() == str(target_city).strip()].copy()

    for c in ["lon", "lat", "true_value", "pred_value", "residual"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=["lon", "lat", "true_value", "pred_value", "residual"]).reset_index(drop=True)

    if len(df) == 0:
        raise ValueError("筛选后数据为空，无法作图。")

    return df


def load_boundary(boundary_path):
    gdf = gpd.read_file(boundary_path)

    geom_types = gdf.geometry.geom_type.astype(str)
    gdf = gdf[geom_types.isin(["Polygon", "MultiPolygon"])].copy()

    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4490")
    else:
        gdf = gdf.to_crs("EPSG:4490")

    gdf = gdf.reset_index(drop=True)
    return gdf


def compute_map_extent(lon, lat, pad_ratio=0.08):
    xmin, xmax = np.min(lon), np.max(lon)
    ymin, ymax = np.min(lat), np.max(lat)

    xpad = (xmax - xmin) * pad_ratio
    ypad = (ymax - ymin) * pad_ratio

    return xmin - xpad, xmax + xpad, ymin - ypad, ymax + ypad


def hillshade(array, azimuth=315, angle_altitude=45):
    x, y = np.gradient(array)
    slope = np.pi / 2.0 - np.arctan(np.sqrt(x * x + y * y))
    aspect = np.arctan2(-x, y)
    azimuthrad = np.deg2rad(azimuth)
    altituderad = np.deg2rad(angle_altitude)
    shaded = (
        np.sin(altituderad) * np.sin(slope)
        + np.cos(altituderad) * np.cos(slope) * np.cos(azimuthrad - aspect)
    )
    shaded = (shaded + 1) / 2
    return shaded


def draw_dem_background(ax, dem_path, extent, boundary_gdf, max_size=1500):
    """
    只保留中国边界内的 DEM 阴影。
    边界外不显示 DEM，由 ax 的灰色背景承担。
    """
    xmin, xmax, ymin, ymax = extent

    with rasterio.open(dem_path) as src:
        # 边界转到 DEM CRS
        boundary_proj = boundary_gdf.to_crs(src.crs)

        win = from_bounds(xmin, ymin, xmax, ymax, src.transform)
        win = win.round_offsets().round_lengths()

        h = max(int(win.height), 1)
        w = max(int(win.width), 1)

        scale = max(h / max_size, w / max_size, 1.0)
        out_h = max(1, int(h / scale))
        out_w = max(1, int(w / scale))

        dem = src.read(
            1,
            window=win,
            out_shape=(out_h, out_w),
            resampling=Resampling.bilinear,
            boundless=True,
            fill_value=np.nan
        )

        window_transform = src.window_transform(win)

        # 把窗口 transform 同步缩放到 out_shape
        scale_x = win.width / out_w
        scale_y = win.height / out_h
        scaled_transform = window_transform * rasterio.Affine.scale(scale_x, scale_y)

        # 中国边界 mask：True 表示边界内
        inside_mask = geometry_mask(
            [geom for geom in boundary_proj.geometry if geom is not None],
            transform=scaled_transform,
            invert=True,
            out_shape=(out_h, out_w),
            all_touched=False
        )

        left = scaled_transform.c
        top = scaled_transform.f
        xres = scaled_transform.a
        yres = scaled_transform.e
        right = left + out_w * xres
        bottom = top + out_h * yres

    if np.isnan(dem).all():
        return

    dem = dem.astype(np.float32)

    valid_mask = np.isfinite(dem) & inside_mask
    if not valid_mask.any():
        return

    fill_val = np.nanmedian(dem[valid_mask])
    dem[~np.isfinite(dem)] = fill_val

    shade = hillshade(dem)

    # 边界外全部透明，不显示 DEM
    shade_rgba = plt.cm.Greys(shade)
    shade_rgba[..., 3] = inside_mask.astype(np.float32) * DEM_ALPHA

    ax.imshow(
        shade_rgba,
        extent=[left, right, bottom, top],
        origin="upper",
        zorder=0
    )


def draw_boundary(ax, boundary_gdf):
    if boundary_gdf is None or len(boundary_gdf) == 0:
        return
    boundary_gdf.boundary.plot(
        ax=ax,
        color=BOUNDARY_COLOR,
        linewidth=BOUNDARY_LINEWIDTH,
        zorder=2
    )


def style_map_axis(ax, extent):
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])

    ax.set_xlabel("Longitude", fontsize=11)
    ax.set_ylabel("Latitude", fontsize=11)

    # 横坐标固定显示 4 个“内部刻度”：
    # 不再使用 LinearLocator(numticks=4)，因为它会把第一个和最后一个刻度放在坐标轴两端，
    # 导致横坐标数字顶到图边；这里采用 20%、40%、60%、80% 位置，版式更接近 Beijing35。
    ax.xaxis.set_major_locator(FixedLocator(get_inside_ticks(extent[0], extent[1], num_ticks=4)))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))

    ax.xaxis.set_major_formatter(FuncFormatter(lon_formatter))
    ax.yaxis.set_major_formatter(FuncFormatter(lat_formatter))

    ax.tick_params(labelsize=10, width=0.8)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)

    ax.grid(False)
    ax.set_facecolor(OUTSIDE_BG_COLOR)

    # 强制填满固定轴域，避免 GeoPandas 根据全国地图经纬比自动压缩子图高度。
    # 这是保证 China2 图与 Beijing35 / China1 图在版式和留白上完全一致的关键。
    ax.set_aspect("auto", adjustable="box")


def add_north_arrow(ax, x=0.025, y=0.92, arrow_len=0.085):
    ax.annotate(
        "",
        xy=(x, y),
        xytext=(x, y - arrow_len),
        xycoords=ax.transAxes,
        textcoords=ax.transAxes,
        arrowprops=dict(
            facecolor="black",
            edgecolor="black",
            width=1.0,
            headwidth=7,
            headlength=8
        ),
        zorder=20
    )
    ax.text(
        x,
        y + 0.012,
        "N",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=11,
        fontweight="bold",
        color="black",
        zorder=21
    )


def add_scalebar(ax, length_km=500, x_frac=0.765, y_frac=0.06, linewidth=1.1):
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()

    lon_start = x0 + (x1 - x0) * x_frac
    lat_start = y0 + (y1 - y0) * y_frac

    mean_lat = (y0 + y1) / 2.0
    km_per_deg_lon = 111.32 * math.cos(math.radians(mean_lat))
    km_per_deg_lon = max(km_per_deg_lon, 1e-6)
    dlon = length_km / km_per_deg_lon

    lon_end = lon_start + dlon
    tick_h = (y1 - y0) * 0.008

    ax.plot([lon_start, lon_end], [lat_start, lat_start],
            color="black", lw=linewidth, zorder=20)
    ax.plot([lon_start, lon_start], [lat_start - tick_h, lat_start + tick_h],
            color="black", lw=linewidth, zorder=20)
    ax.plot([lon_end, lon_end], [lat_start - tick_h, lat_start + tick_h],
            color="black", lw=linewidth, zorder=20)

    ax.text(lon_start, lat_start - tick_h * 1.8, "0",
            ha="center", va="top", fontsize=8.5, color="black", zorder=21)
    ax.text(lon_end, lat_start - tick_h * 1.8, f"{length_km} km",
            ha="center", va="top", fontsize=8.5, color="black", zorder=21)


def create_beijing35_aligned_axes(fig):
    """
    创建与 Beijing35 图一致的三组主图轴和 colorbar 轴。
    返回：
        axes:  三个地图主轴
        caxes: 三个 colorbar 轴
    """
    axes = [fig.add_axes(pos) for pos in MAP_AXES_POSITIONS]
    caxes = [fig.add_axes(pos) for pos in CBAR_POSITIONS]
    return axes, caxes


def add_aligned_colorbar(fig, ax, mappable, label, cax=None):
    """
    添加与主图高度一致的 colorbar。
    固定布局模式下直接使用预先创建的 cax，确保每个子图右侧到 colorbar 的留白完全一致。
    非固定布局模式下保留原 make_axes_locatable 写法。
    """
    if cax is None:
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="4.5%", pad=0.08)

    cbar = fig.colorbar(mappable, cax=cax)
    cbar.set_label(label, fontsize=10)
    cbar.ax.tick_params(labelsize=9)
    return cbar


def plot_triplet(df, boundary_gdf, save_path):
    true_vals = df["true_value"].to_numpy()
    pred_vals = df["pred_value"].to_numpy()
    residual = df["residual"].to_numpy()
    lon = df["lon"].to_numpy()
    lat = df["lat"].to_numpy()

    print("\n[INFO] Residual statistics:")
    print(f"  min residual = {residual.min():.4f}")
    print(f"  max residual = {residual.max():.4f}")
    print(f"  num positive = {np.sum(residual > 0)}")
    print(f"  num negative = {np.sum(residual < 0)}")
    print(f"  num zero     = {np.sum(residual == 0)}")

    # 按样本自动算色条范围：与北京图一致
    combined = np.concatenate([true_vals, pred_vals], axis=0)
    vmin = np.percentile(combined, 5)
    vmax = np.percentile(combined, 95)
    if abs(vmax - vmin) < 1e-8:
        vmin = float(combined.min())
        vmax = float(combined.max()) + 1e-6

    emax = max(float(np.percentile(np.abs(residual), 95)), 1e-6)

    extent = compute_map_extent(lon, lat, pad_ratio=0.08)

    if USE_BEIJING35_FIXED_LAYOUT:
        fig = plt.figure(figsize=FIGSIZE, facecolor="white")
        axes, caxes = create_beijing35_aligned_axes(fig)
    else:
        fig, axes = plt.subplots(1, 3, figsize=FIGSIZE, facecolor="white")
        caxes = [None, None, None]

    configs = [
        (axes[0], caxes[0], true_vals, "(a) Ground Truth", "YlOrRd", vmin, vmax, "PM2.5"),
        (axes[1], caxes[1], pred_vals, "(b) Prediction", "YlOrRd", vmin, vmax, "PM2.5"),
        (axes[2], caxes[2], residual, "(c) Residual (Pred - True)", "RdBu_r", -emax, emax, "Residual"),
    ]

    for ax, cax, vals, title, cmap, vvmin, vvmax, cbar_label in configs:
        draw_dem_background(ax, DEM_PATH, extent, boundary_gdf, max_size=DEM_MAX_SIZE)
        draw_boundary(ax, boundary_gdf)

        sc = ax.scatter(
            lon, lat,
            c=vals,
            s=SCATTER_SIZE,
            cmap=cmap,
            vmin=vvmin,
            vmax=vvmax,
            edgecolors="#222222",
            linewidths=0.22,
            zorder=5
        )

        style_map_axis(ax, extent)
        add_north_arrow(ax, x=0.025, y=0.92, arrow_len=0.085)
        add_scalebar(ax, length_km=SCALEBAR_LENGTH_KM, x_frac=0.765, y_frac=0.06)
        ax.set_title(title, fontsize=14, fontweight="normal")
        add_aligned_colorbar(fig, ax, sc, cbar_label, cax=cax)

    fig.suptitle(
        f"Spatial Visualization of {TIME_TAG} {POLLUTANT_NAME} Prediction on China2 Cities",
        fontsize=16,
        fontweight="normal",
        y=0.98
    )

    if USE_BEIJING35_FIXED_LAYOUT:
        # 固定布局下不能再调用 tight_layout，否则 Matplotlib 会重新挤压轴域。
        if SAVE_WITH_EXACT_CANVAS:
            # 输出像素尺寸固定为 FIGSIZE * DPI；当前比例与 Beijing35 最终图一致。
            fig.savefig(save_path, dpi=DPI, facecolor="white")
        else:
            fig.savefig(save_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    else:
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(save_path, dpi=DPI, bbox_inches="tight", facecolor="white")

    plt.show()
    print(f"[INFO] Figure saved to: {save_path}")


# =========================================================
# 3. 主程序
# =========================================================
if __name__ == "__main__":
    df = load_plot_data(CSV_PATH, target_city=TARGET_CITY)
    boundary_gdf = load_boundary(BOUNDARY_PATH)

    print(f"[INFO] 绘图城市数: {len(df)}")
    if TARGET_CITY is None:
        print("[INFO] 当前绘图范围: 全国城市")
    else:
        print(f"[INFO] 当前绘图范围: {TARGET_CITY}")

    save_path = os.path.join(SAVE_DIR, OUTPUT_NAME)
    plot_triplet(df, boundary_gdf, save_path)