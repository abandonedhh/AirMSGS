from __future__ import annotations
import os
import io
import zipfile
import numpy as np
import pandas as pd
import torch

from model import MultiScaleGSTN


# =========================================================
# 方式2：直接在代码里改参数
# =========================================================

# ---------- 第二个数据集：完整2025压缩包 ----------
zip_path = r"D:\Project\AQIbeijng\data_quanguo\站点_20250101-20251231.zip"

# ---------- 第二个数据集：站点列表 ----------
station_list_path = r"D:\Project\AQIbeijng\data_quanguo\站点列表-2022.02.13起.xlsx"

# ---------- 你刚生成的100日真实值csv ----------
target_csv = r"D:\Project\AQIbeijng\visualization_outputs\aotizhongxin_pm25_true_daily_100_China1_suiji.csv"

# ---------- 模型权重 ----------
ckpt_path = r"D:\Project\AQIbeijng\best_multiscale_gstn.pt"

# ---------- 输出目录 ----------
save_dir = r"D:\Project\AQIbeijng\visualization_outputs"
save_csv_name = "aotizhongxin_pm25_true_pred_daily_100_China1_suiji.csv"

# ---------- 目标站点 ----------
target_city = "北京"
target_station_name = "奥体中心"
target_type = "PM2.5"

# =========================================================
# 下面这些参数必须与你训练该权重时保持一致
# =========================================================
input_len = 72
pred_len = 168
d_model = 16
num_heads = 1
d_ff = 64
dropout = 0.3
scales = [1, 3, 6, 12, 24]

device = "cuda" if torch.cuda.is_available() else "cpu"


# =========================================================
# 1. 从站点列表里找到监测点编码
# =========================================================
def get_station_code(xlsx_path, city, station_name):
    if not os.path.exists(xlsx_path):
        raise FileNotFoundError(f"找不到站点列表文件: {xlsx_path}")

    df = pd.read_excel(xlsx_path)

    required_cols = ["监测点编码", "监测点名称", "城市"]
    for c in required_cols:
        if c not in df.columns:
            raise ValueError(f"站点列表中缺少列: {c}")

    sub = df[
        (df["城市"].astype(str) == str(city)) &
        (df["监测点名称"].astype(str) == str(station_name))
    ].copy()

    if len(sub) == 0:
        raise ValueError(f"站点列表中找不到站点：城市={city}, 名称={station_name}")

    row = sub.iloc[0]
    station_code = str(row["监测点编码"]).strip()
    print(f"匹配到站点编码: {station_code} | {city}-{station_name}")
    return station_code


# =========================================================
# 2. 读取zip中的所有小时级序列
#    返回:
#      data_hourly: (T, 1, 1)
#      timestamps : 长度T的DatetimeIndex
# =========================================================
def load_station_hourly_series(zip_file, station_code, station_name, pollutant_type):
    if not os.path.exists(zip_file):
        raise FileNotFoundError(f"找不到压缩文件: {zip_file}")

    all_parts = []

    with zipfile.ZipFile(zip_file, "r") as z:
        csv_files = sorted([n for n in z.namelist() if n.lower().endswith(".csv")])

        if len(csv_files) == 0:
            raise ValueError("压缩包中没有找到 CSV 文件")

        for csv_name in csv_files:
            with z.open(csv_name) as f:
                df = pd.read_csv(io.BytesIO(f.read()))

            df.columns = [str(c).strip() for c in df.columns]

            if "date" not in df.columns or "hour" not in df.columns or "type" not in df.columns:
                raise ValueError(f"{csv_name} 缺少必要列（date/hour/type）")

            value_col = None
            if station_code in df.columns:
                value_col = station_code
            elif station_name in df.columns:
                value_col = station_name
            else:
                continue

            sub = df[df["type"].astype(str) == pollutant_type][["date", "hour", value_col]].copy()
            sub = sub.rename(columns={value_col: "value"})
            all_parts.append(sub)

    if len(all_parts) == 0:
        raise ValueError(
            f"在压缩包中没有找到站点列。尝试过：站点编码={station_code}, 站点名称={station_name}"
        )

    full_df = pd.concat(all_parts, ignore_index=True)

    full_df["date"] = full_df["date"].astype(str)
    full_df["hour"] = pd.to_numeric(full_df["hour"], errors="coerce")
    full_df = full_df.dropna(subset=["hour"])
    full_df["hour"] = full_df["hour"].astype(int)

    # 优先按 YYYYMMDD 解析
    date_parsed = pd.to_datetime(full_df["date"], errors="coerce", format="%Y%m%d")
    bad = date_parsed.isna()
    if bad.any():
        date_parsed.loc[bad] = pd.to_datetime(full_df.loc[bad, "date"], errors="coerce")

    full_df["time"] = date_parsed + pd.to_timedelta(full_df["hour"], unit="h")
    full_df["value"] = pd.to_numeric(full_df["value"], errors="coerce")

    full_df = full_df.dropna(subset=["time", "value"]).copy()
    full_df = full_df.sort_values("time").reset_index(drop=True)

    # 构造成连续小时索引，并插值补齐
    ts = full_df.set_index("time")["value"].sort_index()
    full_index = pd.date_range(ts.index.min(), ts.index.max(), freq="H")
    ts = ts.reindex(full_index)
    ts = ts.interpolate(method="linear", limit_direction="both").ffill().bfill()

    # 变成模型输入需要的形状: (T, N, C) = (T, 1, 1)
    data = ts.to_numpy(dtype=np.float32).reshape(-1, 1, 1)

    return data, pd.DatetimeIndex(full_index)


# =========================================================
# 3. 用 2025 年当前序列自身拟合 scaler
#    这里为了和第一个“单站点独立预测脚本”保持简单一致，
#    直接用当前全年序列拟合均值方差。
# =========================================================
def fit_simple_scaler(data):
    mean = data.mean(axis=0, keepdims=True).astype(np.float32)   # (1,1,1)
    std = data.std(axis=0, keepdims=True).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std)
    return mean, std


def transform(data, mean, std):
    return (data - mean) / std


def inverse_transform_tensor(x: torch.Tensor, mean: np.ndarray, std: np.ndarray):
    """
    x: (B, T, N, C)
    mean/std: (1, N, C)
    """
    x_np = x.detach().cpu().numpy()
    return x_np * std[None, :, :, :] + mean[None, :, :, :]


# =========================================================
# 4. 构建模型
# =========================================================
def build_model():
    model = MultiScaleGSTN(
        c_in=1,
        c_out=1,
        input_len=input_len,
        pred_len=pred_len,
        d_model=d_model,
        num_heads=num_heads,
        d_ff=d_ff,
        dropout=dropout,
        scales=scales,
    )
    return model


# =========================================================
# 主程序
# =========================================================
if __name__ == "__main__":
    os.makedirs(save_dir, exist_ok=True)

    # -----------------------------------------------------
    # 1. 读取目标100日csv
    # -----------------------------------------------------
    if not os.path.exists(target_csv):
        raise FileNotFoundError(f"找不到目标CSV: {target_csv}")

    target_df = pd.read_csv(target_csv)
    if "date" not in target_df.columns or "true" not in target_df.columns:
        raise ValueError("target_csv 必须包含 'date' 和 'true' 两列")

    target_df["date"] = pd.to_datetime(target_df["date"]).dt.floor("D")

    # -----------------------------------------------------
    # 2. 找站点编码
    # -----------------------------------------------------
    station_code = get_station_code(
        xlsx_path=station_list_path,
        city=target_city,
        station_name=target_station_name
    )

    # -----------------------------------------------------
    # 3. 读取第二个数据集的完整小时级序列
    # -----------------------------------------------------
    data, timestamps = load_station_hourly_series(
        zip_file=zip_path,
        station_code=station_code,
        station_name=target_station_name,
        pollutant_type=target_type
    )

    print(f"小时级序列长度: {len(data)}")
    print(f"起始时间: {timestamps[0]}")
    print(f"结束时间: {timestamps[-1]}")

    timestamp_to_idx = {ts: i for i, ts in enumerate(timestamps)}

    # -----------------------------------------------------
    # 4. 归一化
    # -----------------------------------------------------
    mean, std = fit_simple_scaler(data)
    data_norm = transform(data, mean, std).astype(np.float32)

    # -----------------------------------------------------
    # 5. 加载模型
    # -----------------------------------------------------
    model = build_model().to(device)

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"找不到模型权重文件: {ckpt_path}")

    state_dict = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    print("模型加载成功。")
    print(f"Device       : {device}")
    print(f"Checkpoint   : {ckpt_path}")

    # -----------------------------------------------------
    # 6. 对这100天逐日滚动预测
    # -----------------------------------------------------
    pred_daily_values = []

    for cur_date in target_df["date"]:
        pred_start_time = pd.Timestamp(cur_date)

        if pred_start_time not in timestamp_to_idx:
            raise ValueError(f"原始数据时间轴中找不到时间: {pred_start_time}")

        pred_start_idx = timestamp_to_idx[pred_start_time]
        input_start_idx = pred_start_idx - input_len
        input_end_idx = pred_start_idx

        if input_start_idx < 0:
            raise ValueError(
                f"历史窗口不足，无法构造输入。date={cur_date}, input_len={input_len}"
            )

        x_input = data_norm[input_start_idx:input_end_idx]   # (input_len, 1, 1)
        if x_input.shape[0] != input_len:
            raise ValueError(
                f"输入窗口长度不正确，期望 {input_len}，实际 {x_input.shape[0]}"
            )

        x_tensor = torch.from_numpy(x_input).unsqueeze(0).float().to(device)  # (1,T,1,1)

        with torch.no_grad():
            y_pred_norm, _ = model(x_tensor)   # (1, pred_len, 1, 1)

        y_pred = inverse_transform_tensor(
            y_pred_norm,
            mean,
            std
        )[0]   # (pred_len, 1, 1)

        # 取未来第1天 24小时，做日均
        pred_day1 = y_pred[0:24, 0, 0]
        pred_day1_mean = float(np.mean(pred_day1))
        pred_daily_values.append(pred_day1_mean)

    # -----------------------------------------------------
    # 7. 保存结果
    # -----------------------------------------------------
    out_df = pd.DataFrame({
        "date": target_df["date"],
        "true": target_df["true"].to_numpy(dtype=np.float32),
        "pred": np.array(pred_daily_values, dtype=np.float32),
    })
    out_df["abs_error"] = np.abs(out_df["pred"] - out_df["true"])

    out_path = os.path.join(save_dir, save_csv_name)
    out_df.to_csv(out_path, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print("第二个数据集 100日预测完成")
    print(f"结果已保存到: {out_path}")
    print(out_df.head())
    print("=" * 80)