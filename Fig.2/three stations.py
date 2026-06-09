# -*- coding: utf-8 -*-
"""
Three different stations, each with a 1h fine-scale PM2.5 sequence.
The three stations can use different 30-day periods.
Finally, the three results are plotted in ONE figure.

要求：
1. 三个不同站点
2. 可以使用不同日期
3. 放到一张图中
4. 不要标题和说明，只保留横纵坐标轴上的数字
5. 线的颜色改为红色
"""

import os
import io
import re
import zipfile
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================================================
# 参数区
# =========================================================
SAVE_FIG = True

DATA_DIR = r"D:\Project\AQIbeijng\data_beijing35"
POLLUTANT_TYPE = "PM2.5"
NUM_DAYS = 30
OUTPUT_DIR = r"D:\Project\AQIbeijng\Fig.2"
OUTPUT_NAME = "fig2_three_stations_1h_in_one_figure_clean_red.png"

EXCLUDE_STATIONS = ["朝阳奥体中心", "奥体中心"]

# 手动指定三个站点和日期（推荐）
MANUAL_STATION_DATE_CONFIG = [
    {"station": "东城东四", "start_date": "2025-03-01"},
    {"station": "西城万寿西宫", "start_date": "2025-08-01"},
    {"station": "顺义新城", "start_date": "2025-05-01"},
]

# 如果上面留空[]，则自动选三个站点并分配不同日期
AUTO_START_DATES = ["2025-03-01", "2025-05-01", "2025-08-01"]

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["axes.unicode_minus"] = False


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


def safe_filename(name):
    name = str(name).strip()
    name = re.sub(r'[\\/:*?"<>|]', "_", name)
    return name


# =========================================================
# 获取可用站点
# =========================================================
def get_available_station_columns(data_dir, any_date="2025-03-01"):
    zip_files = find_zip_files(data_dir)
    if len(zip_files) == 0:
        raise FileNotFoundError(f"在目录 {data_dir} 下未找到 zip 文件。")

    dt = datetime.strptime(any_date, "%Y-%m-%d")
    target_csv = get_daily_csv_name(dt)

    for zip_path in zip_files:
        with zipfile.ZipFile(zip_path, "r") as zf:
            for n in zf.namelist():
                if os.path.basename(n) == target_csv:
                    raw = zf.read(n)
                    df = read_csv_bytes_robust(raw)
                    df.columns = [normalize_colname(c) for c in df.columns]

                    base_cols = {"date", "hour", "type"}
                    station_cols = [c for c in df.columns if c not in base_cols]
                    return station_cols

    raise FileNotFoundError(f"未在任何 zip 中找到文件：{target_csv}")


def build_station_date_config(data_dir, manual_config, exclude_stations, auto_start_dates):
    available_stations = get_available_station_columns(data_dir, any_date=auto_start_dates[0])

    print("当前文件中的可用站点如下：")
    print(available_stations)

    exclude_set = set([s.strip() for s in exclude_stations])

    if manual_config is not None and len(manual_config) > 0:
        if len(manual_config) != 3:
            raise ValueError("MANUAL_STATION_DATE_CONFIG 必须正好包含三个站点配置。")

        for item in manual_config:
            if "station" not in item or "start_date" not in item:
                raise ValueError("MANUAL_STATION_DATE_CONFIG 中每个元素都必须包含 station 和 start_date。")

            station = item["station"].strip()
            if station not in available_stations:
                raise ValueError(f"手动指定站点 '{station}' 不在数据列中。")

            if station in exclude_set:
                raise ValueError(f"手动指定站点 '{station}' 属于排除站点，请换一个。")

        return manual_config

    candidates = [s for s in available_stations if s.strip() not in exclude_set]

    if len(candidates) < 3:
        raise ValueError("除去原图站点后，不足三个可用站点。")

    if len(auto_start_dates) < 3:
        raise ValueError("AUTO_START_DATES 至少要提供三个不同日期。")

    auto_config = [
        {"station": candidates[0], "start_date": auto_start_dates[0]},
        {"station": candidates[1], "start_date": auto_start_dates[1]},
        {"station": candidates[2], "start_date": auto_start_dates[2]},
    ]

    print("\n自动选择的三个站点与日期：")
    print(auto_config)

    return auto_config


# =========================================================
# 读取指定站点的小时数据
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
# 严格对齐到固定30天
# =========================================================
def align_hourly_to_fixed_30days(hourly_df, start_date, num_days=30):
    df = hourly_df.copy()
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values("datetime").drop_duplicates(subset=["datetime"]).reset_index(drop=True)

    start_dt = pd.to_datetime(start_date + " 00:00:00")
    end_dt = start_dt + pd.Timedelta(days=num_days) - pd.Timedelta(hours=1)

    full_index = pd.date_range(start=start_dt, end=end_dt, freq="H")

    df = df.set_index("datetime")
    df = df.reindex(full_index)

    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["value"] = df["value"].interpolate(method="time").ffill().bfill()

    df = df.reset_index().rename(columns={"index": "datetime"})
    return df


# =========================================================
# 构造 1h 序列
# =========================================================
def build_1h_series(hourly_df):
    df = hourly_df.copy()
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.set_index("datetime").sort_index()
    return df.index.to_pydatetime(), df["value"].values


# =========================================================
# 三个站点画在一张图中（只保留坐标轴数字）
# =========================================================
def plot_three_station_1h_in_one_figure(result_list, output_path=None):
    if len(result_list) != 3:
        raise ValueError("result_list 必须正好包含三个结果。")

    fig, axes = plt.subplots(3, 1, figsize=(12, 7.2), sharex=True)
    fig.subplots_adjust(hspace=0.4)

    hour_ticks = [1, 120, 240, 360, 480, 600, 720]
    x = np.arange(1, 721)

    global_ymax = max([np.nanmax(item["y"]) for item in result_list])
    y_upper = global_ymax * 1.05

    for i, ax in enumerate(axes):
        item = result_list[i]

        # 改成红色
        ax.plot(x, item["y"], color="red", linewidth=1.0)

        ax.set_xlim(1, 720)
        ax.set_ylim(0, y_upper)
        ax.margins(x=0)
        ax.set_xticks(hour_ticks)

        # 不要标题和说明
        ax.set_title("")
        ax.set_xlabel("")
        ax.set_ylabel("")

        # 不要网格
        ax.grid(False)

        # 只保留坐标轴数字
        ax.tick_params(axis="x", labelsize=9, labelbottom=True)
        ax.tick_params(axis="y", labelsize=10)

    if output_path is not None:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=600, bbox_inches="tight")
        print(f"图片已保存到：{output_path}")

    plt.show()


# =========================================================
# 主程序
# =========================================================
if __name__ == "__main__":
    station_date_config = build_station_date_config(
        data_dir=DATA_DIR,
        manual_config=MANUAL_STATION_DATE_CONFIG,
        exclude_stations=EXCLUDE_STATIONS,
        auto_start_dates=AUTO_START_DATES
    )

    result_list = []

    for item in station_date_config:
        station_name = item["station"]
        start_date = item["start_date"]

        hourly_df = load_station_hourly_from_beijing_zips(
            data_dir=DATA_DIR,
            station_name=station_name,
            pollutant_type=POLLUTANT_TYPE,
            start_date=start_date,
            num_days=NUM_DAYS
        )

        hourly_df = align_hourly_to_fixed_30days(
            hourly_df=hourly_df,
            start_date=start_date,
            num_days=NUM_DAYS
        )

        _, y = build_1h_series(hourly_df)

        end_date = (
            pd.to_datetime(start_date) + pd.Timedelta(days=NUM_DAYS - 1)
        ).strftime("%Y-%m-%d")

        print(f"\n站点：{station_name}")
        print(f"时间段：{start_date} ~ {end_date}")
        print(f"总点数：{len(y)} (应为 720)")

        result_list.append({
            "station": station_name,
            "start_date": start_date,
            "end_date": end_date,
            "y": y
        })

    output_path = None
    if SAVE_FIG:
        output_path = os.path.join(OUTPUT_DIR, OUTPUT_NAME)

    plot_three_station_1h_in_one_figure(
        result_list=result_list,
        output_path=output_path
    )