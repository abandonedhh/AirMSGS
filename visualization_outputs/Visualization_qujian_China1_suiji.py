import os
import io
import zipfile
import random
import pandas as pd


# =========================================================
# 参数
# =========================================================
zip_path = r"D:\Project\AQIbeijng\data_quanguo\站点_20250101-20251231.zip"
station_list_path = r"D:\Project\AQIbeijng\data_quanguo\站点列表-2022.02.13起.xlsx"

save_dir = r"D:\Project\AQIbeijng\visualization_outputs"
save_csv_name = "aotizhongxin_pm25_true_daily_100_China1_suiji.csv"

target_city = "北京"
target_station_name = "奥体中心"
target_type = "PM2.5"

window_days = 100
input_len = 72   # 小时
history_days = input_len // 24   # 72小时 = 3天


def get_station_code(xlsx_path, city, station_name):
    df = pd.read_excel(xlsx_path)
    sub = df[
        (df["城市"].astype(str) == str(city)) &
        (df["监测点名称"].astype(str) == str(station_name))
    ].copy()

    if len(sub) == 0:
        raise ValueError(f"站点列表中找不到站点：城市={city}, 名称={station_name}")

    return str(sub.iloc[0]["监测点编码"]).strip()


def load_station_hourly_from_zip(zip_file, station_code, station_name, pollutant_type):
    all_parts = []

    with zipfile.ZipFile(zip_file, "r") as z:
        csv_files = sorted([n for n in z.namelist() if n.lower().endswith(".csv")])

        for csv_name in csv_files:
            with z.open(csv_name) as f:
                df = pd.read_csv(io.BytesIO(f.read()))

            df.columns = [str(c).strip() for c in df.columns]

            value_col = None
            if station_code in df.columns:
                value_col = station_code
            elif station_name in df.columns:
                value_col = station_name
            else:
                continue

            sub_df = df[df["type"].astype(str) == pollutant_type][["date", "hour", value_col]].copy()
            sub_df = sub_df.rename(columns={value_col: "value"})
            all_parts.append(sub_df)

    if len(all_parts) == 0:
        raise ValueError("压缩包中没有找到目标站点数据")

    full_df = pd.concat(all_parts, ignore_index=True)
    full_df["date"] = full_df["date"].astype(str)
    full_df["hour"] = pd.to_numeric(full_df["hour"], errors="coerce")
    full_df = full_df.dropna(subset=["hour"])
    full_df["hour"] = full_df["hour"].astype(int)

    date_parsed = pd.to_datetime(full_df["date"], errors="coerce", format="%Y%m%d")
    bad = date_parsed.isna()
    if bad.any():
        date_parsed.loc[bad] = pd.to_datetime(full_df.loc[bad, "date"], errors="coerce")

    full_df["time"] = date_parsed + pd.to_timedelta(full_df["hour"], unit="h")
    full_df["value"] = pd.to_numeric(full_df["value"], errors="coerce")
    full_df = full_df.dropna(subset=["time", "value"]).copy()
    full_df = full_df.sort_values("time").reset_index(drop=True)

    return full_df[["time", "value"]]


def hourly_to_daily(df_hourly):
    df = df_hourly.copy()
    df["date"] = df["time"].dt.floor("D")
    daily_df = df.groupby("date", as_index=False)["value"].mean()
    daily_df = daily_df.rename(columns={"value": "true"})
    return daily_df


if __name__ == "__main__":
    os.makedirs(save_dir, exist_ok=True)

    station_code = get_station_code(
        station_list_path, target_city, target_station_name
    )

    hourly_df = load_station_hourly_from_zip(
        zip_path, station_code, target_station_name, target_type
    )

    daily_df = hourly_to_daily(hourly_df)

    # -----------------------------------------------------
    # 关键修复：
    # 起点必须从 history_days 之后开始选
    # -----------------------------------------------------
    min_start_idx = history_days
    max_start_idx = len(daily_df) - window_days

    if max_start_idx < min_start_idx:
        raise ValueError("可选区间不足，无法随机抽取满足条件的100天")

    start_idx = random.randint(min_start_idx, max_start_idx)
    end_idx = start_idx + window_days

    seg_df = daily_df.iloc[start_idx:end_idx].copy().reset_index(drop=True)

    print(f"随机选中的区间: {seg_df['date'].iloc[0].date()} -> {seg_df['date'].iloc[-1].date()}")
    print(f"长度: {len(seg_df)} 天")

    save_path = os.path.join(save_dir, save_csv_name)
    seg_df.to_csv(save_path, index=False, encoding="utf-8-sig")
    print(f"已保存到: {save_path}")