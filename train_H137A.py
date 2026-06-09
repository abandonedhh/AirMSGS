from __future__ import annotations
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from tqdm import tqdm

from data_loader import build_dataloaders
from model import MultiScaleGSTN


def mae(pred, true):
    return float(np.mean(np.abs(pred - true)))


def rmse(pred, true):
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def mape(pred, true, threshold=10.0, eps=1e-5):
    """
    Masked MAPE:
    仅在真实值绝对值大于 threshold 的位置计算 MAPE，
    避免真实值过小时导致百分比误差异常放大。
    """
    mask = np.abs(true) > threshold
    if mask.sum() == 0:
        return 0.0

    denom = np.maximum(np.abs(true[mask]), eps)
    return float(np.mean(np.abs((pred[mask] - true[mask]) / denom)) * 100.0)


def inverse_transform_tensor(x: torch.Tensor, mean: np.ndarray, std: np.ndarray):
    """
    将归一化后的张量恢复到原始数值空间。

    x shape:
        (B, T, N, C)
    mean/std shape:
        (N, C)
    """
    x_np = x.detach().cpu().numpy()
    return x_np * std[None, None, :, :] + mean[None, None, :, :]


def compute_horizon_metrics(pred_full, true_full):
    """
    pred_full, true_full shape:
        (B, pred_len, N, C)

    这里默认 pred_len = 168，对应未来 7 天（每小时粒度）。
    输出：
        Day1    -> 第 1 天 (0:24)
        Day3    -> 第 3 天 (48:72)
        Day7    -> 第 7 天 (144:168)
        Average -> 全部 7 天 (0:168)
    """
    results = {}

    horizon_slices = {
        "Day1": (0, 24),
        "Day3": (48, 72),
        "Day7": (144, 168),
        "Average": (0, 168),
    }

    for name, (start, end) in horizon_slices.items():
        pred_part = pred_full[:, start:end, :, :]
        true_part = true_full[:, start:end, :, :]

        results[name] = {
            "MAE": mae(pred_part, true_part),
            "RMSE": rmse(pred_part, true_part),
            "MAPE": mape(pred_part, true_part),
        }

    return results


def run_one_epoch(model, loader, criterion, optimizer, device, scaler_mean, scaler_std, train=True):
    """
    运行一个 epoch（训练或验证/测试）。

    返回：
        avg_loss
        metrics
        pred_full
        true_full
    """
    model.train() if train else model.eval()

    total_loss, total_samples = 0.0, 0
    all_pred, all_true = [], []

    pbar = tqdm(loader, desc="Train" if train else "Eval", leave=False)

    for batch_x, batch_y in pbar:
        # batch_x: (B, input_len, N, C)
        # batch_y: (B, pred_len, N, C)
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        if train:
            optimizer.zero_grad()

        with torch.set_grad_enabled(train):
            pred, _ = model(batch_x)
            loss = criterion(pred, batch_y)

            if train:
                loss.backward()
                optimizer.step()

        bs = batch_x.size(0)
        total_loss += loss.item() * bs
        total_samples += bs

        all_pred.append(inverse_transform_tensor(pred, scaler_mean, scaler_std))
        all_true.append(inverse_transform_tensor(batch_y, scaler_mean, scaler_std))

        pbar.set_postfix(loss=f"{loss.item():.4f}")

    avg_loss = total_loss / max(total_samples, 1)

    pred_full = np.concatenate(all_pred, axis=0)
    true_full = np.concatenate(all_true, axis=0)

    metrics = {
        "MAE": mae(pred_full, true_full),
        "RMSE": rmse(pred_full, true_full),
        "MAPE": mape(pred_full, true_full),
    }

    return avg_loss, metrics, pred_full, true_full


def main():
    parser = argparse.ArgumentParser()

    # =========================
    # 数据参数
    # 你是“方式2”，所以这里建议直接把 default 改成你自己的路径
    # =========================
    parser.add_argument(
        "--data_path",
        type=str,
        default=r"D:\Project\AQIbeijng\data_beijing35"
    )

    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--input_len", type=int, default=72)
    parser.add_argument("--pred_len", type=int, default=168)
    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--num_workers", type=int, default=0)

    # =========================
    # 切分方式
    # 默认按年份切分
    # =========================
    parser.add_argument("--split_mode", type=str, default="year", choices=["ratio", "year"])
    parser.add_argument("--train_years", type=str, default="2022,2023")
    parser.add_argument("--val_years", type=str, default="2024")
    parser.add_argument("--test_years", type=str, default="2025")

    # =========================
    # 模型参数
    # =========================
    parser.add_argument("--d_model", type=int, default=16)
    parser.add_argument("--num_heads", type=int, default=1)
    parser.add_argument("--d_ff", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--scales", type=str, default="1,3,6,12,24")

    # =========================
    # 训练参数
    # =========================
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-5)

    # =========================
    # Early stopping
    # =========================
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--min_delta", type=float, default=1e-4)

    # =========================
    # 其他
    # =========================
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save_path", type=str, default="best_multiscale_gstn.pt")

    args = parser.parse_args()

    scales = [int(s.strip()) for s in args.scales.split(",") if s.strip()]
    train_years = tuple(int(y.strip()) for y in args.train_years.split(",") if y.strip())
    val_years = tuple(int(y.strip()) for y in args.val_years.split(",") if y.strip())
    test_years = tuple(int(y.strip()) for y in args.test_years.split(",") if y.strip())

    train_loader, val_loader, test_loader, scaler, meta = build_dataloaders(
        data_path=args.data_path,
        input_len=args.input_len,
        pred_len=args.pred_len,
        batch_size=args.batch_size,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        num_workers=args.num_workers,
        split_mode=args.split_mode,
        train_years=train_years,
        val_years=val_years,
        test_years=test_years,
    )

    device = torch.device(args.device)

    model = MultiScaleGSTN(
        c_in=meta["num_variables"],
        c_out=meta["num_variables"],
        input_len=args.input_len,
        pred_len=args.pred_len,
        d_model=args.d_model,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        dropout=args.dropout,
        scales=scales,
    ).to(device)

    criterion = nn.L1Loss()
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val_mae = float("inf")
    epochs_no_improve = 0

    print("=" * 80)
    print(f"Data path       : {args.data_path}")
    print(f"Split mode      : {meta['split_mode']}")
    print(f"Train years     : {meta['train_years']}")
    print(f"Val years       : {meta['val_years']}")
    print(f"Test years      : {meta['test_years']}")
    print(f"Stations        : {meta['num_stations']}")
    print(f"Variables       : {meta['variables']}")
    print(f"Sequence length : {meta['sequence_length']}")
    print(f"Train samples   : {meta['train_samples']}")
    print(f"Val samples     : {meta['val_samples']}")
    print(f"Test samples    : {meta['test_samples']}")
    print(f"Input length    : {args.input_len}")
    print(f"Pred length     : {args.pred_len}")
    print("=" * 80)

    for epoch in range(1, args.epochs + 1):
        train_loss, train_metrics, _, _ = run_one_epoch(
            model, train_loader, criterion, optimizer, device,
            scaler.mean[0], scaler.std[0], train=True
        )

        val_loss, val_metrics, _, _ = run_one_epoch(
            model, val_loader, criterion, optimizer, device,
            scaler.mean[0], scaler.std[0], train=False
        )

        print(
            f"[Epoch {epoch:03d}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Train MAE: {train_metrics['MAE']:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val MAE: {val_metrics['MAE']:.4f} | "
            f"Val RMSE: {val_metrics['RMSE']:.4f} | "
            f"Val MAPE: {val_metrics['MAPE']:.2f}%"
        )

        if val_metrics["MAE"] < best_val_mae - args.min_delta:
            best_val_mae = val_metrics["MAE"]
            epochs_no_improve = 0
            torch.save(model.state_dict(), args.save_path)
            print(f"Saved new best model to: {args.save_path}")
        else:
            epochs_no_improve += 1
            print(f"No improvement for {epochs_no_improve} epoch(s).")

        if epochs_no_improve >= args.patience:
            print(f"Early stopping triggered. Stop training at epoch {epoch}.")
            break

    print("\nLoading best model for final test evaluation...")
    model.load_state_dict(torch.load(args.save_path, map_location=device))

    test_loss, test_metrics, test_pred_full, test_true_full = run_one_epoch(
        model, test_loader, criterion, optimizer, device,
        scaler.mean[0], scaler.std[0], train=False
    )

    print("=" * 80)
    print("Final Test Results")
    print(f"Test Loss   : {test_loss:.4f}")
    print(f"Overall MAE : {test_metrics['MAE']:.4f}")
    print(f"Overall RMSE: {test_metrics['RMSE']:.4f}")
    print(f"Overall MAPE: {test_metrics['MAPE']:.2f}%")
    print("-" * 80)

    if args.pred_len >= 168:
        horizon_results = compute_horizon_metrics(test_pred_full, test_true_full)

        for key in ["Day1", "Day3", "Day7", "Average"]:
            print(
                f"{key} -> "
                f"MAE: {horizon_results[key]['MAE']:.4f}, "
                f"RMSE: {horizon_results[key]['RMSE']:.4f}, "
                f"MAPE: {horizon_results[key]['MAPE']:.2f}%"
            )
    else:
        print("pred_len < 168, skipping Day1/Day3/Day7/Average horizon evaluation.")

    print("=" * 80)


if __name__ == "__main__":
    main()