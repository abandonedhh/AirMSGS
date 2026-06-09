import os
import zipfile
import pandas as pd


# =========================================================
# 方式2：直接在代码里改参数
# =========================================================
zip_path = r"D:\Project\AQIbeijng\data_beijing35\beijing_20250101-20251231.zip"   # 改成你的实际路径
save_dir = r"./visualization_outputs"
save_csv_name = "aotizhongxin_pm25_true_daily_100.csv"

station_col = "朝阳奥体中心"
target_type = "PM2.5"

# 我替你选好的100日区间
start_date = "2025-01-18"
end_date   = "2025-04-27"


def load_station_hourly_from_zip(zip_file, station_name, pollutant_type):
    if not os.path.exists(zip_file):
        raise FileNotFoundError(f"压缩文件不存在: {zip_file}")

    all_parts = []

    with zipfile.ZipFile(zip_file, "r") as z:
        csv_files = sorted(
            [n for n in z.namelist() if n.endswith(".csv") and "beijing_all_" in n]
        )

        if len(csv_files) == 0:
            raise ValueError("压缩包中没有找到 beijing_all_*.csv 文件")

        for csv_name in csv_files:
            with z.open(csv_name) as f:
                df = pd.read_csv(f)

            if station_name not in df.columns:
                raise ValueError(f"文件中找不到站点列: {station_name}")

            sub_df = df[df["type"] == pollutant_type][["date", "hour", station_name]].copy()
            all_parts.append(sub_df)

    full_df = pd.concat(all_parts, ignore_index=True)
    full_df["time"] = pd.to_datetime(
        full_df["date"].astype(str) + full_df["hour"].astype(str).str.zfill(2),
        format="%Y%m%d%H"
    )
    full_df = full_df.sort_values("time").reset_index(drop=True)
    full_df = full_df.rename(columns={station_name: "value"})

    return full_df[["time", "value"]]


if __name__ == "__main__":
    os.makedirs(save_dir, exist_ok=True)

    df = load_station_hourly_from_zip(
        zip_file=zip_path,
        station_name=station_col,
        pollutant_type=target_type
    )

    df["date"] = df["time"].dt.floor("D")
    daily_df = df.groupby("date", as_index=False)["value"].mean()
    daily_df = daily_df.rename(columns={"value": "true"})

    start_dt = pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date)

    seg_df = daily_df[(daily_df["date"] >= start_dt) & (daily_df["date"] <= end_dt)].copy()
    seg_df = seg_df.reset_index(drop=True)

    print(f"截取到的天数: {len(seg_df)}")
    print(seg_df.head())
    print(seg_df.tail())

    if len(seg_df) != 100:
        print("警告：当前截取天数不是100，请检查日期范围或数据缺失情况。")

    save_path = os.path.join(save_dir, save_csv_name)
    seg_df.to_csv(save_path, index=False, encoding="utf-8-sig")
    print(f"每日真实值已保存到: {save_path}")