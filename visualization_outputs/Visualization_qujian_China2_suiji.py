
import os
import io
import zipfile
import random
import pandas as pd
import numpy as np
from pandas.errors import ParserError


# =========================================================
# 方式2：直接在代码里改参数
# =========================================================

# 第三个数据集：城市级 2025 压缩包
zip_path = r"D:\Project\AQIbeijng\data_China2\城市_20250101-20251231.zip"

# 输出目录
save_dir = r"D:\Project\AQIbeijng\visualization_outputs"
save_csv_name = "aotizhongxin_pm25_true_daily_100_China2_suiji.csv"

# ---------------------------------------------------------
# 目标城市（平替奥体中心）
# ---------------------------------------------------------
target_city = "北京"

# ---------------------------------------------------------
# 目标污染物
# ---------------------------------------------------------
target_type = "PM2.5"

# ---------------------------------------------------------
# 连续天数
# ---------------------------------------------------------
window_days = 100

# ---------------------------------------------------------
# 为了后续预测时不报“历史窗口不足”
# 这里要和你的模型 input_len 对应
# ---------------------------------------------------------
input_len = 72
history_days = (input_len + 23) // 24   # 72小时 -> 3天

# ---------------------------------------------------------
# 随机候选数量
# 候选越多，越容易选出好看的区间
# ---------------------------------------------------------
candidate_num = 30

# ---------------------------------------------------------
# 随机种子
# 想每次都不同就设为 None
# ---------------------------------------------------------
random_seed = 42


# =========================================================
# 1. 读取 zip 中单个 csv 的原始字节，并尝试多种编码解析
# =========================================================
def read_csv_text_from_bytes(raw: bytes, file_name: str):
    """
    更稳的 CSV 读取方式：
    1) 先尝试多种编码手动 decode
    2) 再交给 pandas 解析
    3) 使用 engine='python'，对异常分隔情况更宽容
    """
    encodings_to_try = [
        "utf-8-sig",
        "utf-8",
        "gb18030",
        "gbk",
        "gb2312",
        "latin1",   # 最后的兜底，不一定语义正确，但至少能读出来
    ]

    last_err = None

    for enc in encodings_to_try:
        try:
            text = raw.decode(enc)
            df = pd.read_csv(io.StringIO(text), engine="python")
            return df, enc
        except (UnicodeDecodeError, ParserError, pd.errors.EmptyDataError) as e:
            last_err = e
            continue

    raise ValueError(f"文件 {file_name} 无法成功解析。最后一次错误：{last_err}")


# =========================================================
# 2. 从 zip 中读取某个城市的小时级序列
# =========================================================
def load_city_hourly_from_zip(zip_file, city_name, pollutant_type):
    if not os.path.exists(zip_file):
        raise FileNotFoundError(f"找不到压缩文件: {zip_file}")

    all_parts = []
    success_files = 0
    skipped_files = []

    with zipfile.ZipFile(zip_file, "r") as z:
        # 只保留真正的 csv 文件，跳过目录项
        csv_files = sorted([
            n for n in z.namelist()
            if n.lower().endswith(".csv") and not n.endswith("/")
        ])

        if len(csv_files) == 0:
            raise ValueError("压缩包中没有找到 CSV 文件")

        for csv_name in csv_files:
            try:
                with z.open(csv_name) as f:
                    raw = f.read()

                df, used_enc = read_csv_text_from_bytes(raw, csv_name)
                df.columns = [str(c).strip() for c in df.columns]

                required_cols = ["date", "hour", "type"]
                missing = [c for c in required_cols if c not in df.columns]
                if missing:
                    skipped_files.append((csv_name, f"缺少必要列: {missing}"))
                    continue

                if city_name not in df.columns:
                    skipped_files.append((csv_name, f"缺少城市列: {city_name}"))
                    continue

                sub_df = df[df["type"].astype(str) == pollutant_type][["date", "hour", city_name]].copy()
                sub_df = sub_df.rename(columns={city_name: "value"})
                all_parts.append(sub_df)
                success_files += 1

                print(f"[OK] {csv_name} | encoding={used_enc} | rows={len(sub_df)}")

            except Exception as e:
                skipped_files.append((csv_name, str(e)))
                print(f"[SKIP] {csv_name} | reason={e}")

    if len(all_parts) == 0:
        print("以下文件读取失败：")
        for name, reason in skipped_files[:10]:
            print(f"  - {name}: {reason}")
        raise ValueError(f"没有成功读取到 {city_name} 的 {pollutant_type} 数据")

    full_df = pd.concat(all_parts, ignore_index=True)

    # 时间处理
    full_df["date"] = full_df["date"].astype(str)
    full_df["hour"] = pd.to_numeric(full_df["hour"], errors="coerce")
    full_df = full_df.dropna(subset=["hour"])
    full_df["hour"] = full_df["hour"].astype(int)

    # 优先按 YYYYMMDD 格式解析
    date_parsed = pd.to_datetime(full_df["date"], errors="coerce", format="%Y%m%d")
    bad = date_parsed.isna()
    if bad.any():
        date_parsed.loc[bad] = pd.to_datetime(full_df.loc[bad, "date"], errors="coerce")

    full_df["time"] = date_parsed + pd.to_timedelta(full_df["hour"], unit="h")
    full_df["value"] = pd.to_numeric(full_df["value"], errors="coerce")

    full_df = full_df.dropna(subset=["time", "value"]).copy()
    full_df = full_df.sort_values("time").reset_index(drop=True)

    print("=" * 80)
    print(f"成功读取文件数: {success_files}")
    print(f"跳过文件数    : {len(skipped_files)}")
    if skipped_files:
        print("前5个跳过文件示例：")
        for name, reason in skipped_files[:5]:
            print(f"  - {name}: {reason}")
    print("=" * 80)

    return full_df[["time", "value"]]


# =========================================================
# 3. 小时级 -> 日均值
# =========================================================
def hourly_to_daily(df_hourly):
    df = df_hourly.copy()
    df["date"] = df["time"].dt.floor("D")
    daily_df = df.groupby("date", as_index=False)["value"].mean()
    daily_df = daily_df.rename(columns={"value": "true"})
    return daily_df


# =========================================================
# 4. 给一个候选窗口打分
#    分数越高，越适合做可视化
# =========================================================
def score_window(values):
    values = np.asarray(values, dtype=float)
    std = np.std(values)
    val_range = np.max(values) - np.min(values)

    # 评分公式：既考虑整体波动，也考虑峰谷跨度
    score = std + 0.3 * val_range
    return float(score)


# =========================================================
# 5. 随机抽多个候选，再挑更好看的
# =========================================================
def random_select_better_window(daily_df, window_days, history_days, candidate_num=30, seed=None):
    if len(daily_df) < window_days + history_days:
        raise ValueError(
            f"数据长度不足，无法在保留 {history_days} 天历史后再截取 {window_days} 天。"
        )

    if seed is not None:
        random.seed(seed)

    min_start_idx = history_days
    max_start_idx = len(daily_df) - window_days

    if max_start_idx < min_start_idx:
        raise ValueError(
            f"可选区间不足。min_start_idx={min_start_idx}, max_start_idx={max_start_idx}"
        )

    candidates = []
    used_starts = set()

    max_trials = candidate_num * 5
    trials = 0

    while len(candidates) < candidate_num and trials < max_trials:
        start_idx = random.randint(min_start_idx, max_start_idx)
        trials += 1

        if start_idx in used_starts:
            continue
        used_starts.add(start_idx)

        end_idx = start_idx + window_days
        seg_df = daily_df.iloc[start_idx:end_idx].copy().reset_index(drop=True)
        score = score_window(seg_df["true"].to_numpy())

        candidates.append((score, start_idx, end_idx, seg_df))

    if len(candidates) == 0:
        raise ValueError("没有成功生成候选区间。")

    # 按分数从高到低排序，取最好的一段
    candidates.sort(key=lambda x: x[0], reverse=True)
    best_score, best_start, best_end, best_seg = candidates[0]

    return best_seg, best_start, best_end, best_score, candidates


# =========================================================
# 主程序
# =========================================================
if __name__ == "__main__":
    os.makedirs(save_dir, exist_ok=True)

    # 1. 读取北京的小时级 PM2.5
    hourly_df = load_city_hourly_from_zip(
        zip_file=zip_path,
        city_name=target_city,
        pollutant_type=target_type
    )

    print("小时级数据示例：")
    print(hourly_df.head())
    print(hourly_df.tail())

    # 2. 聚合成日均
    daily_df = hourly_to_daily(hourly_df)

    print("日均数据示例：")
    print(daily_df.head())
    print(daily_df.tail())
    print(f"全年日数: {len(daily_df)}")

    # 3. 随机抽多个候选，再选更好看的
    seg_df, start_idx, end_idx, best_score, candidates = random_select_better_window(
        daily_df=daily_df,
        window_days=window_days,
        history_days=history_days,
        candidate_num=candidate_num,
        seed=random_seed
    )

    print("=" * 80)
    print(f"最终选中的区间: {seg_df['date'].iloc[0].date()} -> {seg_df['date'].iloc[-1].date()}")
    print(f"区间长度: {len(seg_df)} 天")
    print(f"起始索引: {start_idx}, 结束索引: {end_idx - 1}")
    print(f"已预留历史天数: {history_days}")
    print(f"最佳评分: {best_score:.4f}")
    print("=" * 80)

    print("前5个候选区间：")
    for i, (score, s, e, _) in enumerate(candidates[:5], start=1):
        print(f"Top{i}: score={score:.4f}, start_idx={s}, end_idx={e - 1}")

    # 4. 保存
    save_path = os.path.join(save_dir, save_csv_name)
    seg_df.to_csv(save_path, index=False, encoding="utf-8-sig")

    print(f"随机+更好看的100日真实值已保存到: {save_path}")