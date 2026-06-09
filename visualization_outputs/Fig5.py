import os
import pandas as pd
import matplotlib.pyplot as plt

# =========================================================
# 全局风格设置（论文风格）
# =========================================================
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["font.size"] = 12
plt.rcParams["axes.unicode_minus"] = False

# =========================================================
# 路径参数（方式2：直接写在代码里）
# =========================================================
csv_path = r"D:\Project\AQIbeijng\visualization_outputs\aotizhongxin_pm25_true_pred_daily_100_China1_suiji.csv"
save_dir = r"D:\Project\AQIbeijng\visualization_outputs"
save_name = "fig_side_by_side_China1_suiji.png"

# =========================================================
# 基本信息
# =========================================================
xlabel = "Date"
ylabel_left = r"PM$_{2.5}$"
ylabel_right = "Residual"

# =========================================================
# 样式参数
# =========================================================
figsize = (14, 4.8)
dpi = 600

true_color = "#1f77b4"
pred_color = "#d62728"
residual_color = "#1f77b4"

true_linewidth = 2.0
pred_linewidth = 2.0
residual_linewidth = 1.8

zero_line_color = "black"
zero_linewidth = 1.0
zero_line_style = "--"

grid_alpha = 0.25
grid_linewidth = 0.6

legend_fontsize = 11
tick_rotation = 40
spine_width = 1.0

# 关键：减少横轴标签数量
num_xticks = 6

# 子图标题
left_title = "(a) Ground Truth vs Prediction"
right_title = "(b) Residual Series"

# 残差定义
residual_mode = "pred_minus_true"   # 或 "true_minus_pred"

# =========================================================
# 读取数据
# =========================================================
df = pd.read_csv(csv_path)
df["date"] = pd.to_datetime(df["date"])

if residual_mode == "pred_minus_true":
    df["residual"] = df["pred"] - df["true"]
elif residual_mode == "true_minus_pred":
    df["residual"] = df["true"] - df["pred"]
else:
    raise ValueError("residual_mode 只能是 'pred_minus_true' 或 'true_minus_pred'")

# =========================================================
# 创建保存目录
# =========================================================
os.makedirs(save_dir, exist_ok=True)
save_path = os.path.join(save_dir, save_name)

# =========================================================
# 更稀疏的横轴刻度
# =========================================================
n = len(df)
if n <= num_xticks:
    show_idx = list(range(n))
else:
    show_idx = list(range(0, n, max(1, n // (num_xticks - 1))))
    if show_idx[-1] != n - 1:
        show_idx.append(n - 1)

# 如果还是超过 num_xticks，就再抽稀
while len(show_idx) > num_xticks:
    show_idx = show_idx[::2]
    if show_idx[-1] != n - 1:
        show_idx.append(n - 1)

xticks = [df["date"].iloc[i] for i in show_idx]
xticklabels = [df["date"].iloc[i].strftime("%m-%d") for i in show_idx]

# =========================================================
# 并排绘图
# =========================================================
fig, axes = plt.subplots(1, 2, figsize=figsize)

# -------------------------
# 左图：真实值 vs 预测值
# -------------------------
ax1 = axes[0]
ax1.plot(
    df["date"], df["true"],
    label="Ground Truth",
    color=true_color,
    linewidth=true_linewidth
)
ax1.plot(
    df["date"], df["pred"],
    label="Prediction",
    color=pred_color,
    linewidth=pred_linewidth
)

ax1.set_xlabel(xlabel)
ax1.set_ylabel(ylabel_left)
ax1.set_title(left_title, pad=8)
ax1.grid(True, alpha=grid_alpha, linewidth=grid_linewidth)
ax1.legend(frameon=False, fontsize=legend_fontsize, loc="upper right")
ax1.set_xticks(xticks)
ax1.set_xticklabels(xticklabels, rotation=tick_rotation, ha="right")

for spine in ax1.spines.values():
    spine.set_linewidth(spine_width)

# -------------------------
# 右图：残差图
# -------------------------
ax2 = axes[1]
ax2.plot(
    df["date"], df["residual"],
    color=residual_color,
    linewidth=residual_linewidth
)
ax2.axhline(
    y=0,
    color=zero_line_color,
    linewidth=zero_linewidth,
    linestyle=zero_line_style
)

ax2.set_xlabel(xlabel)
ax2.set_ylabel(ylabel_right)
ax2.set_title(right_title, pad=8)
ax2.grid(True, alpha=grid_alpha, linewidth=grid_linewidth)
ax2.set_xticks(xticks)
ax2.set_xticklabels(xticklabels, rotation=tick_rotation, ha="right")

for spine in ax2.spines.values():
    spine.set_linewidth(spine_width)

# 调整子图间距
plt.subplots_adjust(wspace=0.28, bottom=0.22)

plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
plt.show()

print(f"Figure saved to: {save_path}")