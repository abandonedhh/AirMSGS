
from __future__ import annotations
import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence, Tuple, Union
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

USED_TYPES = ["PM2.5"]


@dataclass
class StandardScaler:
    mean: np.ndarray
    std: np.ndarray

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        return x * self.std + self.mean



def natural_sort_key(text: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(text))]


def read_csv_bytes_robust(raw_bytes):
    """
    读取 zip 内 csv 的二进制内容，自动尝试多种常见编码。
    只有当列名中真正包含 date/hour/type 时，才认为读取成功。
    """
    encodings = ["utf-8", "utf-8-sig", "gbk", "gb2312"]
    required = {"date", "hour", "type"}
    last_err = None

    for enc in encodings:
        try:
            df = pd.read_csv(
                io.BytesIO(raw_bytes),
                encoding=enc,
                low_memory=False
            )
            cols = {str(c).strip() for c in df.columns}

            if required.issubset(cols):
                print(f"[INFO] CSV 读取成功，编码格式: {enc}")
                return df
            else:
                print(f"[WARN] 编码 {enc} 虽可读取，但列名不匹配: {list(df.columns)[:10]}")
        except Exception as e:
            last_err = e

    # 最后再尝试 latin1，但仍然必须校验列名
    try:
        df = pd.read_csv(
            io.BytesIO(raw_bytes),
            encoding="latin1",
            low_memory=False
        )
        cols = {str(c).strip() for c in df.columns}
        if required.issubset(cols):
            print("[INFO] CSV 读取成功，编码格式: latin1")
            return df
        else:
            print(f"[WARN] latin1 可读取但列名仍不匹配: {list(df.columns)[:10]}")
    except Exception as e:
        last_err = e

    if last_err is not None:
        raise ValueError("无法正确读取 CSV：所有编码都未能解析出 date/hour/type 列") from last_err
    else:
        raise ValueError("无法正确读取 CSV：所有编码都未能解析出 date/hour/type 列")


def _parse_single_daily_csv(df: pd.DataFrame, used_types: Sequence[str] = USED_TYPES):
    # 去掉列名前后空格，避免隐藏字符导致列名不一致
    df.columns = [str(c).strip() for c in df.columns]

    required = {"date", "hour", "type"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV missing required columns: {required - set(df.columns)}")

    station_cols = [c for c in df.columns if c not in ["date", "hour", "type"]]

    # 只保留我们需要的 3 个变量
    df = df[df["type"].isin(used_types)].copy()

    for c in station_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["date"] = df["date"].astype(str)
    df["hour"] = pd.to_numeric(df["hour"], errors="coerce")
    df = df.dropna(subset=["hour"])
    df["hour"] = df["hour"].astype(int)

    # 优先按 20240103 这种格式解析
    date_parsed = pd.to_datetime(df["date"], errors="coerce", format="%Y%m%d")
    bad = date_parsed.isna()
    if bad.any():
        date_parsed.loc[bad] = pd.to_datetime(df.loc[bad, "date"], errors="coerce")

    if date_parsed.isna().any():
        bad_dates = df.loc[date_parsed.isna(), "date"].unique().tolist()
        raise ValueError(f"Unrecognized date values: {bad_dates[:5]}")

    df["timestamp"] = date_parsed + pd.to_timedelta(df["hour"], unit="h")

    long_df = df.melt(
        id_vars=["timestamp", "type"],
        value_vars=station_cols,
        var_name="station",
        value_name="value"
    )

    wide = long_df.pivot_table(
        index="timestamp",
        columns=["station", "type"],
        values="value",
        aggfunc="first"
    ).sort_index()

    stations = sorted(list({c[0] for c in wide.columns}), key=natural_sort_key)

    # 统一列顺序：station × type
    wide = wide.reindex(
        columns=pd.MultiIndex.from_product([stations, list(used_types)]),
        fill_value=np.nan
    )

    return wide, stations


def load_single_csv(csv_path: Union[str, Path], used_types: Sequence[str] = USED_TYPES):
    df = pd.read_csv(csv_path)
    wide, stations = _parse_single_daily_csv(df, used_types)

    vars_ = list(used_types)
    T, N, C = len(wide), len(stations), len(vars_)
    data = np.empty((T, N, C), dtype=np.float32)

    for i, s in enumerate(stations):
        for j, v in enumerate(vars_):
            data[:, i, j] = wide[(s, v)].to_numpy(dtype=np.float32)

    return data, list(wide.index), stations, vars_


def load_yearly_zip_daily_csv_dir(data_dir: Union[str, Path], used_types: Sequence[str] = USED_TYPES):
    data_dir = Path(data_dir)
    zips = sorted(list(data_dir.glob("*.zip")), key=natural_sort_key)
    if not zips:
        raise FileNotFoundError(f"No zip files found in {data_dir}")

    daily = []
    stations_ref = None

    for zp in zips:
        with zipfile.ZipFile(zp, "r") as zf:
            members = sorted(
                [n for n in zf.namelist() if n.lower().endswith(".csv")],
                key=natural_sort_key
            )

            for m in members:
                with zf.open(m) as f:
                    raw = f.read()
                    df = read_csv_bytes_robust(raw)

                wide, stations = _parse_single_daily_csv(df, used_types)

                # 第一份文件确定标准站点顺序
                if stations_ref is None:
                    stations_ref = stations

                # 后续所有文件都按标准站点顺序对齐
                wide = wide.reindex(
                    columns=pd.MultiIndex.from_product([stations_ref, list(used_types)]),
                    fill_value=np.nan
                )

                daily.append(wide)

    if len(daily) == 0:
        raise ValueError("No valid CSV data was parsed from the zip files.")

    full = pd.concat(daily, axis=0).sort_index()
    full = full[~full.index.duplicated(keep="first")]

    # 补成连续小时序列
    full_index = pd.date_range(full.index.min(), full.index.max(), freq="H")
    full = full.reindex(full_index)

    # 缺失值处理
    full = full.interpolate(method="linear", limit_direction="both").ffill().bfill()

    vars_ = list(used_types)
    stations = stations_ref or []
    T, N, C = len(full), len(stations), len(vars_)
    data = np.empty((T, N, C), dtype=np.float32)

    for i, s in enumerate(stations):
        for j, v in enumerate(vars_):
            data[:, i, j] = full[(s, v)].to_numpy(dtype=np.float32)

    return data, list(full.index), stations, vars_


def load_any_supported_source(data_path: Union[str, Path], used_types: Sequence[str] = USED_TYPES):
    p = Path(data_path)
    if p.is_file() and p.suffix.lower() == ".csv":
        return load_single_csv(p, used_types)
    if p.is_dir():
        return load_yearly_zip_daily_csv_dir(p, used_types)
    raise ValueError("data_path must be a CSV file or a dataset directory")


class AirQualityWindowDataset(Dataset):
    def __init__(self, data: np.ndarray, input_len: int, pred_len: int, indices):
        self.data = data.astype(np.float32)
        self.input_len = int(input_len)
        self.pred_len = int(pred_len)
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        s = int(self.indices[idx])
        x = self.data[s:s + self.input_len]
        y = self.data[s + self.input_len:s + self.input_len + self.pred_len]
        return torch.from_numpy(x).float(), torch.from_numpy(y).float()


def split_time_series_indices(total_length: int, input_len: int, pred_len: int, train_ratio=0.7, val_ratio=0.1):
    num = total_length - input_len - pred_len + 1
    if num <= 0:
        raise ValueError(
            f"Sequence too short: total_length={total_length}, input_len={input_len}, pred_len={pred_len}"
        )
    all_idx = np.arange(num, dtype=np.int64)
    train_end = int(num * train_ratio)
    val_end = int(num * (train_ratio + val_ratio))
    return all_idx[:train_end], all_idx[train_end:val_end], all_idx[val_end:]


def split_time_series_indices_by_year(
    timestamps,
    input_len: int,
    pred_len: int,
    train_years=(2022, 2023),
    val_years=(2024,),
    test_years=(2025,),
):
    """
    根据预测窗口起始时刻所属年份来划分 train / val / test。
    """
    num_samples = len(timestamps) - input_len - pred_len + 1
    if num_samples <= 0:
        raise ValueError(
            f"Sequence too short: len={len(timestamps)}, input_len={input_len}, pred_len={pred_len}"
        )

    train_idx, val_idx, test_idx = [], [], []

    for start in range(num_samples):
        y_start = timestamps[start + input_len]
        year = y_start.year

        if year in train_years:
            train_idx.append(start)
        elif year in val_years:
            val_idx.append(start)
        elif year in test_years:
            test_idx.append(start)

    return (
        np.asarray(train_idx, dtype=np.int64),
        np.asarray(val_idx, dtype=np.int64),
        np.asarray(test_idx, dtype=np.int64),
    )


def fit_scaler_on_train(data: np.ndarray, train_indices, input_len: int):
    start = int(np.min(train_indices))
    end = int(np.max(train_indices)) + input_len
    train_slice = data[start:end]

    mean = train_slice.mean(axis=0, keepdims=True).astype(np.float32)
    std = train_slice.std(axis=0, keepdims=True).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std)

    return StandardScaler(mean, std)


def build_dataloaders(
    data_path,
    input_len=168,
    pred_len=168,
    batch_size=16,
    train_ratio=0.7,
    val_ratio=0.1,
    num_workers=0,
    used_types: Sequence[str] = USED_TYPES,
    split_mode: str = "ratio",
    train_years=(2022, 2023),
    val_years=(2024,),
    test_years=(2025,),
):
    data, timestamps, stations, variables = load_any_supported_source(data_path, used_types)

    if split_mode == "ratio":
        train_idx, val_idx, test_idx = split_time_series_indices(
            len(data), input_len, pred_len, train_ratio, val_ratio
        )
    elif split_mode == "year":
        train_idx, val_idx, test_idx = split_time_series_indices_by_year(
            timestamps=timestamps,
            input_len=input_len,
            pred_len=pred_len,
            train_years=train_years,
            val_years=val_years,
            test_years=test_years,
        )
    else:
        raise ValueError(f"Unsupported split_mode: {split_mode}")

    if len(train_idx) == 0 or len(val_idx) == 0 or len(test_idx) == 0:
        raise ValueError(
            f"Empty split detected. "
            f"train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}. "
            f"Please check split settings and timestamps."
        )

    scaler = fit_scaler_on_train(data, train_idx, input_len)
    data_norm = scaler.transform(data).astype(np.float32)

    train_ds = AirQualityWindowDataset(data_norm, input_len, pred_len, train_idx)
    val_ds = AirQualityWindowDataset(data_norm, input_len, pred_len, val_idx)
    test_ds = AirQualityWindowDataset(data_norm, input_len, pred_len, test_idx)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    meta = {
        "num_stations": len(stations),
        "num_variables": len(variables),
        "stations": stations,
        "variables": variables,
        "timestamps": timestamps,
        "sequence_length": len(data),
        "train_samples": len(train_idx),
        "val_samples": len(val_idx),
        "test_samples": len(test_idx),
        "split_mode": split_mode,
        "train_years": train_years,
        "val_years": val_years,
        "test_years": test_years,
    }

    return train_loader, val_loader, test_loader, scaler, meta



