
# -*- coding: utf-8 -*-
"""
方案 B（精细化改进版）：
北京市边界 + DEM地貌阴影 + 指北箭头 + 比例尺 + 北京各区县名称 + 学术风格三联图

改进点：
1. 横纵坐标显示经纬度单位，如 116°E、40°N
2. colorbar 高度与主图一致
3. 小黑点改为北京市各区县名称
4. 区县名称固定显示，并尽量避让指北箭头和比例尺
"""

from __future__ import annotations
import os
import json
import math
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm
import rasterio
from rasterio.windows import from_bounds
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.ticker import FuncFormatter, MaxNLocator

from data_loader import build_dataloaders
from model import MultiScaleGSTN

from cmcrameri import cm


# =========================================================
# 1. 路径与参数
# =========================================================
DATA_PATH = r"D:\Project\AQIbeijng\data_beijing35"
CKPT_PATH = r"D:\Project\AQIbeijng\best_multiscale_gstn.pt"
STATION_XLSX_PATH = r"D:\Project\AQIbeijng\data_beijing35\北京市站点列表-2021.01.23起.xlsx"
BEIJING_GEOJSON_PATH = r"D:\Project\AQIbeijng\visualization_outputs_spatial\北京市_县.geojson"
DEM_PATH = r"D:\Project\AQIbeijng\visualization_outputs_spatial\北京市_DEM_30m分辨率_ASTER数据.tif"
SAVE_DIR = r"D:\Project\AQIbeijng\visualization_outputs_spatial"
os.makedirs(SAVE_DIR, exist_ok=True)

BATCH_SIZE = 16
INPUT_LEN = 72
PRED_LEN = 168

SPLIT_MODE = "year"
TRAIN_YEARS = (2022, 2023)
VAL_YEARS = (2024,)
TEST_YEARS = (2025,)

D_MODEL = 16
NUM_HEADS = 1
D_FF = 64
DROPOUT = 0.3
SCALES = (1, 3, 6, 12, 24)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DAY_START = 0
DAY_END = 24

FIGSIZE = (18, 6)
SCATTER_SIZE = 52
DPI = 600

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["axes.unicode_minus"] = False


# =========================================================
# 2. 北京各区县名称与近似位置（可继续微调）
#    这些是用于标注的近似经纬度，不是区边界
# =========================================================
BEIJING_DISTRICT_LABELS = [
    {"name": "Yanqing",     "lon": 116.10, "lat": 40.45, "dx":  0.020, "dy":  0.010},
    {"name": "Huairou",     "lon": 116.47, "lat": 40.39, "dx":  0.018, "dy":  0.012},
    {"name": "Miyun",       "lon": 116.99, "lat": 40.44, "dx":  0.018, "dy":  0.010},
    {"name": "Pinggu",      "lon": 117.05, "lat": 40.22, "dx":  0.018, "dy":  0.012},
    {"name": "Changping",   "lon": 116.15, "lat": 40.22, "dx": -0.170, "dy":  0.010},
    {"name": "Shunyi",      "lon": 116.78, "lat": 40.13, "dx":  0.018, "dy":  0.012},
    {"name": "Mentougou",   "lon": 116.07, "lat": 39.94, "dx": -0.170, "dy":  0.010},
    {"name": "Haidian",     "lon": 116.12, "lat": 40.07, "dx":  0.018, "dy":  0.010},
    {"name": "Chaoyang",    "lon": 116.47, "lat": 39.99, "dx":  0.018, "dy":  0.010},
    {"name": "Tongzhou",    "lon": 116.66, "lat": 39.85, "dx":  0.018, "dy": -0.012},
    {"name": "Xicheng",     "lon": 116.37, "lat": 39.92, "dx": -0.100, "dy":  0.030},
    {"name": "Dongcheng",   "lon": 116.42, "lat": 39.915, "dx":  0.018, "dy":  0.012},
    {"name": "Shijingshan", "lon": 116.14, "lat": 39.97, "dx": -0.100, "dy": 0.030},
    {"name": "Fengtai",     "lon": 116.28, "lat": 39.85, "dx":  0.018, "dy": -0.012},
    {"name": "Daxing",      "lon": 116.34, "lat": 39.66, "dx":  0.018, "dy": -0.012},
    {"name": "Fangshan",    "lon": 116.06, "lat": 39.70, "dx": -0.150, "dy": -0.012},
]

# 如果你想改成中文，把上面 name 换成中文即可：
# "延庆区", "怀柔区", "密云区", "平谷区", "昌平区", "顺义区", ...
# 但 Times New Roman 不支持中文时，可能会字体回退。
# 如果你想统一中文字体，我可以再给你中文字体版。


# =========================================================
# 3. 工具函数
# =========================================================
def inverse_transform_tensor(x: torch.Tensor, mean: np.ndarray, std: np.ndarray):
    x_np = x.detach().cpu().numpy()
    return x_np * std[None, None, :, :] + mean[None, None, :, :]


def load_station_info(xlsx_path: str):
    df = pd.read_excel(xlsx_path)
    required_cols = ["监测点", "经度", "纬度"]
    for c in required_cols:
        if c not in df.columns:
            raise ValueError(f"站点表缺少列: {c}")
    return df


def select_best_sample_balanced(true_day1_SN: np.ndarray, pred_day1_SN: np.ndarray):
    mean_vals = true_day1_SN.mean(axis=1)
    std_vals = true_day1_SN.std(axis=1)

    residual = pred_day1_SN - true_day1_SN
    mean_abs_res = np.mean(np.abs(residual), axis=1)
    pos_count = np.sum(residual > 0, axis=1)
    neg_count = np.sum(residual < 0, axis=1)

    mean_norm = (mean_vals - mean_vals.min()) / (mean_vals.max() - mean_vals.min() + 1e-8)
    std_norm = (std_vals - std_vals.min()) / (std_vals.max() - std_vals.min() + 1e-8)
    err_norm = (mean_abs_res - mean_abs_res.min()) / (mean_abs_res.max() - mean_abs_res.min() + 1e-8)
    sign_penalty = ((pos_count == 0) | (neg_count == 0)).astype(np.float32)
    balance_score = 1.0 - np.abs(pos_count - neg_count) / (pos_count + neg_count + 1e-8)

    score = (
        0.40 * mean_norm +
        0.40 * std_norm +
        0.20 * balance_score -
        0.20 * err_norm -
        0.35 * sign_penalty
    )

    best_idx = int(np.argmax(score))
    return best_idx, mean_vals, std_vals, mean_abs_res, pos_count, neg_count, score


def load_geojson_boundaries(geojson_path: str):
    with open(geojson_path, "r", encoding="utf-8") as f:
        gj = json.load(f)

    boundaries = []

    for feat in gj["features"]:
        geom = feat["geometry"]
        gtype = geom["type"]
        coords = geom["coordinates"]

        if gtype == "Polygon":
            for ring in coords:
                xs = [p[0] for p in ring]
                ys = [p[1] for p in ring]
                boundaries.append((xs, ys))
        elif gtype == "MultiPolygon":
            for polygon in coords:
                for ring in polygon:
                    xs = [p[0] for p in ring]
                    ys = [p[1] for p in ring]
                    boundaries.append((xs, ys))
        else:
            raise ValueError(f"暂不支持的几何类型: {gtype}")

    return boundaries


def compute_map_extent(lon, lat, pad_ratio=0.08):
    xmin, xmax = np.min(lon), np.max(lon)
    ymin, ymax = np.min(lat), np.max(lat)
    xpad = (xmax - xmin) * pad_ratio
    ypad = (ymax - ymin) * pad_ratio
    return xmin - xpad, xmax + xpad, ymin - ypad, ymax + ypad


def hillshade(array, azimuth=315, angle_altitude=45):
    x, y = np.gradient(array)
    slope = np.pi / 2.0 - np.arctan(np.sqrt(x*x + y*y))
    aspect = np.arctan2(-x, y)
    azimuthrad = np.deg2rad(azimuth)
    altituderad = np.deg2rad(angle_altitude)
    shaded = np.sin(altituderad) * np.sin(slope) + \
             np.cos(altituderad) * np.cos(slope) * np.cos(azimuthrad - aspect)
    shaded = (shaded + 1) / 2
    return shaded


def draw_dem_background(ax, dem_path, extent):
    xmin, xmax, ymin, ymax = extent
    with rasterio.open(dem_path) as src:
        win = from_bounds(xmin, ymin, xmax, ymax, src.transform)
        dem = src.read(1, window=win, boundless=True, fill_value=np.nan)
        transform = src.window_transform(win)

        left = transform.c
        top = transform.f
        xres = transform.a
        yres = transform.e
        right = left + dem.shape[1] * xres
        bottom = top + dem.shape[0] * yres

    dem = np.where(np.isnan(dem), np.nanmedian(dem), dem)
    shade = hillshade(dem)

    ax.imshow(
        shade,
        cmap="Greys",
        extent=[left, right, bottom, top],
        origin="upper",
        alpha=0.28,
        zorder=0
    )


def draw_boundary(ax, boundaries):
    for xs, ys in boundaries:
        ax.plot(xs, ys, color="#6e6e6e", linewidth=0.85, zorder=2)


def lon_formatter(x, pos):
    return f"{x:.1f}°E"


def lat_formatter(y, pos):
    return f"{y:.1f}°N"


def style_map_axis(ax, extent):
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])

    ax.set_xlabel("Longitude", fontsize=11)
    ax.set_ylabel("Latitude", fontsize=11)

    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.xaxis.set_major_formatter(FuncFormatter(lon_formatter))
    ax.yaxis.set_major_formatter(FuncFormatter(lat_formatter))

    ax.tick_params(labelsize=10, width=0.8)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)

    ax.grid(False)
    ax.set_facecolor("white")


def add_north_arrow(ax, x=0.025, y=0.92, arrow_len=0.085):
    """
    x, y: 箭头顶点在 axes fraction 中的位置
    arrow_len: 箭头长度（axes fraction）
    """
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


def add_scalebar(ax, length_km=20, x_frac=0.765, y_frac=0.06, linewidth=1.1):
    """
    x_frac, y_frac: 比例尺起点在当前坐标范围中的相对位置
    """
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()

    lon_start = x0 + (x1 - x0) * x_frac
    lat_start = y0 + (y1 - y0) * y_frac

    mean_lat = (y0 + y1) / 2.0
    km_per_deg_lon = 111.32 * math.cos(math.radians(mean_lat))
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


def add_district_labels(ax):
    """
    画北京各区县小黑点 + 名称
    """
    for item in BEIJING_DISTRICT_LABELS:
        x = item["lon"]
        y = item["lat"]
        dx = item["dx"]
        dy = item["dy"]
        name = item["name"]

        ax.scatter(x, y, s=10, c="black", zorder=8)
        ax.text(
            x + dx,
            y + dy,
            name,
            fontsize=8,
            color="black",
            ha="left",
            va="center",
            zorder=8,
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.78)
        )


def add_full_station_names(ax, station_names, lon, lat):
    for i, name in enumerate(station_names):
        ax.text(
            lon[i] + 0.01,
            lat[i] + 0.005,
            name,
            fontsize=6.5,
            color="black",
            zorder=8
        )


def add_aligned_colorbar(ax, mappable, label):
    """
    让 colorbar 高度和主图一致
    """
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="4.5%", pad=0.08)
    cbar = plt.colorbar(mappable, cax=cax)
    cbar.set_label(label, fontsize=10)
    cbar.ax.tick_params(labelsize=9)
    return cbar


def plot_triplet(
    station_names, lon, lat, true_vals, pred_vals, boundaries, dem_path, save_path,
    show_all_station_names=False
):
    residual = pred_vals - true_vals

    print("\n[INFO] Residual statistics:")
    print(f"  min residual = {residual.min():.4f}")
    print(f"  max residual = {residual.max():.4f}")
    print(f"  num positive = {np.sum(residual > 0)}")
    print(f"  num negative = {np.sum(residual < 0)}")
    print(f"  num zero     = {np.sum(residual == 0)}")

    combined = np.concatenate([true_vals, pred_vals], axis=0)
    vmin = np.percentile(combined, 5)
    vmax = np.percentile(combined, 95)
    if abs(vmax - vmin) < 1e-8:
        vmin = float(combined.min())
        vmax = float(combined.max()) + 1e-6

    emax = max(float(np.percentile(np.abs(residual), 95)), 1e-6)
    extent = compute_map_extent(lon, lat, pad_ratio=0.08)

    fig, axes = plt.subplots(1, 3, figsize=FIGSIZE)

    configs = [
        (axes[0], true_vals, "(a) Ground Truth", "YlOrRd", vmin, vmax, "PM2.5"),
        (axes[1], pred_vals, "(b) Prediction", "YlOrRd", vmin, vmax, "PM2.5"),
        (axes[2], residual, "(c) Residual (Pred - True)", "RdBu_r", -emax, emax, "Residual"),
    ]

    for ax, vals, title, cmap, vvmin, vvmax, cbar_label in configs:
        draw_dem_background(ax, dem_path, extent)
        draw_boundary(ax, boundaries)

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
        add_scalebar(ax, length_km=20, x_frac=0.765, y_frac=0.06)
        add_district_labels(ax)

        if show_all_station_names:
            add_full_station_names(ax, station_names, lon, lat)

        ax.set_title(title, fontsize=14, fontweight="normal")
        add_aligned_colorbar(ax, sc, cbar_label)

    plt.suptitle(
        "Spatial Visualization of Day 1 PM2.5 Prediction on Beijing Sites",
        fontsize=16,
        fontweight="normal",
        y=0.98
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(save_path, dpi=DPI, bbox_inches="tight")
    plt.show()
    print(f"[INFO] Figure saved to: {save_path}")


# =========================================================
# 4. 主程序
# =========================================================
def main():
    train_loader, val_loader, test_loader, scaler, meta = build_dataloaders(
        data_path=DATA_PATH,
        input_len=INPUT_LEN,
        pred_len=PRED_LEN,
        batch_size=BATCH_SIZE,
        num_workers=0,
        split_mode=SPLIT_MODE,
        train_years=TRAIN_YEARS,
        val_years=VAL_YEARS,
        test_years=TEST_YEARS,
    )

    device = torch.device(DEVICE)

    model = MultiScaleGSTN(
        c_in=meta["num_variables"],
        c_out=meta["num_variables"],
        input_len=INPUT_LEN,
        pred_len=PRED_LEN,
        d_model=D_MODEL,
        num_heads=NUM_HEADS,
        d_ff=D_FF,
        dropout=DROPOUT,
        scales=SCALES,
    ).to(device)

    state = torch.load(CKPT_PATH, map_location=device)
    model.load_state_dict(state)
    model.eval()

    scaler_mean = scaler.mean[0]
    scaler_std = scaler.std[0]

    station_df = load_station_info(STATION_XLSX_PATH)
    model_station_names = meta["stations"]
    station_df = station_df.set_index("监测点").loc[model_station_names].reset_index()

    station_names = station_df["监测点"].astype(str).tolist()
    lon = station_df["经度"].astype(float).to_numpy()
    lat = station_df["纬度"].astype(float).to_numpy()

    boundaries = load_geojson_boundaries(BEIJING_GEOJSON_PATH)

    all_pred, all_true, all_weights = [], [], []
    with torch.no_grad():
        for batch_x, batch_y in tqdm(test_loader, desc="Test Inference"):
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            pred, weights = model(batch_x)

            pred_inv = inverse_transform_tensor(pred, scaler_mean, scaler_std)
            true_inv = inverse_transform_tensor(batch_y, scaler_mean, scaler_std)

            all_pred.append(pred_inv)
            all_true.append(true_inv)
            all_weights.append(weights.detach().cpu().numpy())

    pred_full = np.concatenate(all_pred, axis=0)[..., 0]
    true_full = np.concatenate(all_true, axis=0)[..., 0]
    weight_full = np.concatenate(all_weights, axis=0)

    pred_day1 = pred_full[:, DAY_START:DAY_END, :].mean(axis=1)
    true_day1 = true_full[:, DAY_START:DAY_END, :].mean(axis=1)
    residual_day1 = pred_day1 - true_day1

    best_idx, mean_vals, std_vals, mean_abs_res, pos_count, neg_count, score = \
        select_best_sample_balanced(true_day1, pred_day1)

    print("=" * 80)
    print("[INFO] Selected sample for spatial visualization")
    print(f"best_idx          = {best_idx}")
    print(f"true_day1_mean    = {mean_vals[best_idx]:.4f}")
    print(f"true_day1_std     = {std_vals[best_idx]:.4f}")
    print(f"mean_abs_res      = {mean_abs_res[best_idx]:.4f}")
    print(f"pos_count         = {pos_count[best_idx]}")
    print(f"neg_count         = {neg_count[best_idx]}")
    print(f"selection_score   = {score[best_idx]:.4f}")
    print("=" * 80)

    selected_true = true_day1[best_idx]
    selected_pred = pred_day1[best_idx]
    selected_res = residual_day1[best_idx]
    selected_weights = weight_full[best_idx]

    test_indices = test_loader.dataset.indices
    selected_start = int(test_indices[best_idx])
    pred_start_timestamp = meta["timestamps"][selected_start + INPUT_LEN]
    print(f"[INFO] Selected prediction start timestamp = {pred_start_timestamp}")

    export_df = pd.DataFrame({
        "station": station_names,
        "longitude": lon,
        "latitude": lat,
        "true_day1_pm25": selected_true,
        "pred_day1_pm25": selected_pred,
        "residual_pred_minus_true": selected_res,
    })
    export_df.to_csv(
        os.path.join(SAVE_DIR, "beijing_day1_selected_sample_spatial_data_schemeB_refined.csv"),
        index=False, encoding="utf-8-sig"
    )

    scale_weight_df = pd.DataFrame({
        "scale": list(SCALES),
        "weight": selected_weights
    })
    scale_weight_df.to_csv(
        os.path.join(SAVE_DIR, "beijing_day1_selected_sample_scale_weights_schemeB_refined.csv"),
        index=False, encoding="utf-8-sig"
    )

    fig_path = os.path.join(SAVE_DIR, "beijing_day1_spatial_visualization_schemeB_refined_v3.png")
    plot_triplet(
        station_names=station_names,
        lon=lon,
        lat=lat,
        true_vals=selected_true,
        pred_vals=selected_pred,
        boundaries=boundaries,
        dem_path=DEM_PATH,
        save_path=fig_path,
        show_all_station_names=False
    )


if __name__ == "__main__":
    main()