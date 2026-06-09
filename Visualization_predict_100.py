from __future__ import annotations
import os
import numpy as np
import pandas as pd
import torch

from data_loader import (
    load_any_supported_source,
    split_time_series_indices_by_year,
    fit_scaler_on_train,
)
from model import MultiScaleGSTN


# =========================================================
# 方式2：直接在代码里改参数
# =========================================================

# ---------- 原始数据路径 ----------
data_path = r"D:\Project\AQIbeijng\data_quanguo"

# ---------- 训练好的模型权重 ----------
ckpt_path = r"D:\Project\AQIbeijng\best_multiscale_gstn.pt"

# ---------- 第一步生成的100日真实值csv ----------
target_csv = r"D:\Project\AQIbeijng\visualization_outputs\aotizhongxin_pm25_true_daily_100_China1.csv"

# ---------- 输出结果 ----------
save_dir = r"D:\Project\AQIbeijng\visualization_outputs"
save_csv_name = "aotizhongxin_pm25_true_pred_daily_100_China1.csv"

# ---------- 目标站点与变量 ----------
station_name = "朝阳奥体中心"
used_types = ["PM2.5"]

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

train_years = (2022, 2023)
val_years = (2024,)
test_years = (2025,)

device = "cuda" if torch.cuda.is_available() else "cpu"


def inverse_transform_tensor(x: torch.Tensor, mean: np.ndarray, std: np.ndarray):
    """
    x: (B, T, N, C)
    mean/std: (1, N, C)
    """
    x_np = x.detach().cpu().numpy()
    return x_np * std[None, :, :, :] + mean[None, :, :, :]


def build_model():
    model = MultiScaleGSTN(
        c_in=len(used_types),
        c_out=len(used_types),
        input_len=input_len,
        pred_len=pred_len,
        d_model=d_model,
        num_heads=num_heads,
        d_ff=d_ff,
        dropout=dropout,
        scales=scales,
    )
    return model


if __name__ == "__main__":
    os.makedirs(save_dir, exist_ok=True)

    # -----------------------------------------------------
    # 1. 读取目标日级 csv
    # -----------------------------------------------------
    if not os.path.exists(target_csv):
        raise FileNotFoundError(f"找不到目标CSV: {target_csv}")

    target_df = pd.read_csv(target_csv)
    if "date" not in target_df.columns or "true" not in target_df.columns:
        raise ValueError("target_csv 必须包含 'date' 和 'true' 两列")

    target_df["date"] = pd.to_datetime(target_df["date"]).dt.floor("D")

    # -----------------------------------------------------
    # 2. 读取完整小时级原始数据
    # -----------------------------------------------------
    data, timestamps, stations, variables = load_any_supported_source(
        data_path=data_path,
        used_types=used_types
    )

    timestamps = pd.to_datetime(pd.Index(timestamps))
    timestamp_to_idx = {ts: i for i, ts in enumerate(timestamps)}

    if station_name not in stations:
        raise ValueError(f"原始数据中找不到站点: {station_name}")

    station_idx = stations.index(station_name)
    var_idx = 0

    # -----------------------------------------------------
    # 3. 构造 scaler（保持与训练时一致）
    # -----------------------------------------------------
    train_idx, val_idx, test_idx = split_time_series_indices_by_year(
        timestamps=timestamps,
        input_len=input_len,
        pred_len=pred_len,
        train_years=train_years,
        val_years=val_years,
        test_years=test_years,
    )

    scaler = fit_scaler_on_train(data, train_idx, input_len)
    data_norm = scaler.transform(data).astype(np.float32)

    # -----------------------------------------------------
    # 4. 加载模型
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
    # 5. 对这100天逐日滚动预测
    # -----------------------------------------------------
    pred_daily_values = []

    for cur_date in target_df["date"]:
        # 以当天00:00作为预测起点，预测未来24小时（日均）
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

        x_input = data_norm[input_start_idx:input_end_idx]   # (input_len, N, C)
        if x_input.shape[0] != input_len:
            raise ValueError(
                f"输入窗口长度不正确，期望 {input_len}，实际 {x_input.shape[0]}"
            )

        x_tensor = torch.from_numpy(x_input).unsqueeze(0).float().to(device)

        with torch.no_grad():
            y_pred_norm, weights = model(x_tensor)   # (1, pred_len, N, C)

        y_pred = inverse_transform_tensor(
            y_pred_norm,
            scaler.mean,
            scaler.std
        )[0]   # (pred_len, N, C)

        # 取未来第1天 24小时，做日均
        pred_day1_station = y_pred[0:24, station_idx, var_idx]
        pred_day1_mean = float(np.mean(pred_day1_station))

        pred_daily_values.append(pred_day1_mean)

    # -----------------------------------------------------
    # 6. 保存结果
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
    print("100日预测完成")
    print(f"结果已保存到: {out_path}")
    print(out_df.head())
    print("=" * 80)