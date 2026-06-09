# -*- coding: utf-8 -*-
"""
Figure 1: Different temporal patterns of PM2.5 under multiple time scales

Refined version for SCI paper figures:
1. Save true vector graphics: SVG / PDF / EPS.
2. Save high-resolution raster preview: PNG, 1200 dpi.
3. Keep fonts editable in SVG/PDF as much as possible.
4. Use consistent subplot spacing, line width, spine width, ticks, and grids.

Time range:
2025-03-01 00:00:00 ~ 2025-03-30 23:00:00, 720 hours.
"""

import os
import io
import zipfile
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


# =========================================================
# 参数区（按你的实际情况修改）
# =========================================================
SAVE_FIG = True

DATA_DIR = r"D:\Project\AQIbeijng\data_beijing35"
STATION_NAME = "朝阳奥体中心"
POLLUTANT_TYPE = "PM2.5"
START_DATE = "2025-03-01"
NUM_DAYS = 30

OUTPUT_DIR = r"D:\Project\AQIbeijng\Fig.1"
OUTPUT_BASENAME = "fig1_multiscale_time_patterns_pm25_refined_vector"
OUTPUT_FORMATS = ["svg", "pdf", "eps", "png"]

# =========================================================
# 全局绘图风格：适合论文排版与矢量输出
# =========================================================
plt.rcParams.update({
    "font.family": "Times New Roman",
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,

    # 关键：让 PDF/EPS 中字体尽量保持为可编辑 TrueType，而不是 Type 3
    "pdf.fonttype": 42,
    "ps.fonttype": 42,

    # 关键：SVG中文字尽量保持为文本对象，便于 AI/Inkscape/Visio 后期编辑
    # 若投稿系统要求字体完全固化，可改为 "path"。
    "svg.fonttype": "none",

    "figure.dpi": 300,
    "savefig.dpi": 1200,
})

LINE_COLOR = "#1f77b4"
GRID_COLOR = "#d9d9d9"
SPINE_COLOR = "#222222"


# =========================================================
# 工具函数
# =========================================================
def find_zip_files(data_dir):
    zip_files = []
    for fname in os.listdir(data_dir):
        if fname.lower().endswith(".zip"):
            zip_files.append(os.path.join(data_dir, fname))
    zip_files.sort()
    return zip_files


def read_csv_bytes_robust(raw_bytes):
    encodings = ["utf-8-sig", "utf-8", "gbk", "gb2312", "latin1"]
    last_err = None
    for enc in encodings:
        try:
            return pd.read_csv(io.BytesIO(raw_bytes), encoding=enc)
        except Exception as e:
            last_err = e
    raise last_err


def normalize_colname(col):
    return str(col).strip()


def normalize_type_value(x):
    return str(x).strip().upper()


def get_daily_csv_name(date_obj):
    return f"beijing_all_{date_obj.strftime('%Y%m%d')}.csv"


# =========================================================
# 读取小时数据
# =========================================================
def load_station_hourly_from_beijing_zips(data_dir, station_name, pollutant_type, start_date, num_days):
    zip_files = find_zip_files(data_dir)
    if len(zip_files) == 0:
        raise FileNotFoundError(f"在目录 {data_dir} 下未找到 zip 文件。")

    station_name = station_name.strip()
    pollutant_type = normalize_type_value(pollutant_type)

    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    date_list = [start_dt + timedelta(days=i) for i in range(num_days)]

    records = []

    for current_date in date_list:
        target_csv = get_daily_csv_name(current_date)
        found = False

        for zip_path in zip_files:
            with zipfile.ZipFile(zip_path, "r") as zf:
                matched_name = None
                for n in zf.namelist():
                    if os.path.basename(n) == target_csv:
                        matched_name = n
                        break

                if matched_name is None:
                    continue

                found = True
                raw = zf.read(matched_name)
                df = read_csv_bytes_robust(raw)
                df.columns = [normalize_colname(c) for c in df.columns]

                required_cols = ["date", "hour", "type"]
                for c in required_cols:
                    if c not in df.columns:
                        raise ValueError(f"{target_csv} 缺少必要列: {c}")

                if station_name not in df.columns:
                    raise ValueError(
                        f"{target_csv} 中未找到站点列 '{station_name}'。\n"
                        f"现有列示例：{df.columns[:20].tolist()} ..."
                    )

                df["type_norm"] = df["type"].apply(normalize_type_value)
                sub = df[df["type_norm"] == pollutant_type].copy()

                if sub.empty:
                    raise ValueError(f"{target_csv} 中未找到 type={pollutant_type} 的数据。")

                sub = sub[["date", "hour", station_name]].copy()
                sub.rename(columns={station_name: "value"}, inplace=True)

                sub["date"] = sub["date"].astype(str).str.strip()
                sub["hour"] = pd.to_numeric(sub["hour"], errors="coerce")
                sub["value"] = pd.to_numeric(sub["value"], errors="coerce")

                sub["datetime"] = pd.to_datetime(
                    sub["date"] + " " + sub["hour"].fillna(0).astype(int).astype(str) + ":00:00",
                    format="%Y%m%d %H:%M:%S",
                    errors="coerce"
                )

                sub = sub[["datetime", "value"]].dropna(subset=["datetime"])
                records.append(sub)
                break

        if not found:
            raise FileNotFoundError(f"未在任何 zip 中找到文件：{target_csv}")

    if len(records) == 0:
        raise ValueError("未读取到任何数据。")

    all_df = pd.concat(records, axis=0, ignore_index=True)
    all_df = all_df.sort_values("datetime").reset_index(drop=True)
    all_df = all_df.drop_duplicates(subset=["datetime"], keep="first").reset_index(drop=True)
    return all_df


# =========================================================
# 严格对齐到固定30天：1号00:00 ~ 30号23:00
# =========================================================
def align_hourly_to_fixed_30days(hourly_df, start_date, num_days=30):
    df = hourly_df.copy()
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values("datetime").drop_duplicates(subset=["datetime"]).reset_index(drop=True)

    start_dt = pd.to_datetime(start_date + " 00:00:00")
    end_dt = start_dt + pd.Timedelta(days=num_days) - pd.Timedelta(hours=1)
    full_index = pd.date_range(start=start_dt, end=end_dt, freq="h")

    df = df.set_index("datetime")
    df = df.reindex(full_index)

    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["value"] = df["value"].interpolate(method="time").ffill().bfill()

    df = df.reset_index().rename(columns={"index": "datetime"})
    return df


# =========================================================
# 构造多尺度序列
# =========================================================
def build_multiscale_series(hourly_df, scale_hours):
    df = hourly_df.copy()
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.set_index("datetime").sort_index()

    if scale_hours == 1:
        return df.index.to_pydatetime(), df["value"].values

    rule = f"{scale_hours}h"
    pooled = df["value"].resample(rule, label="left", closed="left").mean()
    return pooled.index.to_pydatetime(), pooled.values


def save_figure_multi_formats(fig, output_dir, basename, formats):
    os.makedirs(output_dir, exist_ok=True)
    saved_paths = []
    for fmt in formats:
        out_path = os.path.join(output_dir, f"{basename}.{fmt}")
        if fmt.lower() == "png":
            fig.savefig(out_path, dpi=1200, bbox_inches="tight", pad_inches=0.02)
        else:
            # SVG/PDF/EPS 均为矢量格式；不指定 dpi，避免不必要的栅格化
            fig.savefig(out_path, bbox_inches="tight", pad_inches=0.02)
        saved_paths.append(out_path)
    return saved_paths


# =========================================================
# 绘图
# =========================================================
def plot_multiscale_figure(hourly_df, output_dir=None, basename=None):
    """
    绘制图1：(a) 1h (b) 6h (c) 24h。
    三张图统一使用小时作为横坐标，范围固定为 1~720 h。
    """
    _, y1 = build_multiscale_series(hourly_df, 1)
    _, y6 = build_multiscale_series(hourly_df, 6)
    _, y24 = build_multiscale_series(hourly_df, 24)

    print(f"1h 点数: {len(y1)} (应为 720)")
    print(f"6h 点数: {len(y6)} (应为 120)")
    print(f"24h 点数: {len(y24)} (应为 30)")

    x1 = np.arange(1, len(y1) + 1)
    x6 = np.arange(1, 1 + 6 * len(y6), 6)
    x24 = np.arange(1, 1 + 24 * len(y24), 24)

    hour_ticks = [1, 120, 240, 360, 480, 600, 720]

    y_max = max(np.nanmax(y1), np.nanmax(y6), np.nanmax(y24))
    y_upper = int(np.ceil((y_max * 1.08) / 50.0) * 50)
    y_ticks = np.arange(0, y_upper + 1, 50)

    fig, axes = plt.subplots(3, 1, figsize=(12.2, 7.8), sharex=True)
    fig.subplots_adjust(
        left=0.075,
        right=0.985,
        bottom=0.075,
        top=0.865,
        hspace=0.58
    )

    panels = [
        (axes[0], x1, y1, "(a) Fine-scale sequence (1h)", 1.00),
        (axes[1], x6, y6, "(b) Medium-scale sequence (6h)", 1.25),
        (axes[2], x24, y24, "(c) Coarse-scale sequence (24h)", 1.50),
    ]

    for ax, x, y, title, lw in panels:
        ax.plot(x, y, color=LINE_COLOR, linewidth=lw, solid_capstyle="round", zorder=3)
        ax.set_title(title, fontsize=13, pad=8, fontweight="normal")
        ax.set_ylabel(r"PM$_{2.5}$", fontsize=11)
        ax.set_xlabel("Time (1 hour)", fontsize=11, labelpad=4)
        ax.set_xlim(1, 720)
        ax.set_ylim(0, y_upper)
        ax.set_xticks(hour_ticks)
        ax.set_yticks(y_ticks)
        ax.margins(x=0)
        ax.set_axisbelow(True)
        ax.grid(True, which="major", linestyle="--", linewidth=0.65, color=GRID_COLOR)
        ax.tick_params(axis="x", which="major", labelsize=9.5, labelbottom=True, width=0.8, length=3.5)
        ax.tick_params(axis="y", which="major", labelsize=9.5, width=0.8, length=3.5)

        for spine in ax.spines.values():
            spine.set_linewidth(0.9)
            spine.set_color(SPINE_COLOR)

    fig.suptitle(
        "Different temporal patterns of PM$_{2.5}$ under multiple time scales\n"
        "30 consecutive days | Period: 2025-03-01 to 2025-03-30",
        fontsize=15,
        y=0.985,
        fontweight="normal"
    )

    if output_dir is not None and basename is not None:
        saved_paths = save_figure_multi_formats(fig, output_dir, basename, OUTPUT_FORMATS)
        print("\n已保存以下文件：")
        for p in saved_paths:
            print(p)

    plt.show()


# =========================================================
# 主程序
# =========================================================
if __name__ == "__main__":
    hourly_df = load_station_hourly_from_beijing_zips(
        data_dir=DATA_DIR,
        station_name=STATION_NAME,
        pollutant_type=POLLUTANT_TYPE,
        start_date=START_DATE,
        num_days=NUM_DAYS
    )

    hourly_df = align_hourly_to_fixed_30days(
        hourly_df=hourly_df,
        start_date=START_DATE,
        num_days=NUM_DAYS
    )

    print("前5行数据：")
    print(hourly_df.head())
    print("\n后5行数据：")
    print(hourly_df.tail())
    print(f"\n总点数：{len(hourly_df)} (应为 720)")

    if SAVE_FIG:
        plot_multiscale_figure(
            hourly_df,
            output_dir=OUTPUT_DIR,
            basename=OUTPUT_BASENAME
        )
    else:
        plot_multiscale_figure(hourly_df)
