import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

# =========================
# 1. 全局风格设置
# =========================
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 13
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['figure.dpi'] = 1200
plt.rcParams['savefig.dpi'] = 1200

FIG_BG = '#e9e9e9'
AX_BG = '#f2f2f2'
colors = ['#2f4f5c', '#347b7b', '#35a39a', '#89ad77']

# =========================
# 2. 数据
# =========================
datasets = ['Beijing35', 'China1', 'China2']
# 例如可改成：
# datasets = ['AQI', 'PM2.5', 'PM10']

data = {
    'num_heads': {
        'labels': ['1', '2', '4', '8'],
        'values': np.array([
            [13.07, 15.08, 19.34],
            [13.31, 15.42, 19.71],
            [13.39, 15.56, 19.88],
            [13.32, 15.47, 19.76],
        ])
    },
    'dropout': {
        'labels': ['0.1', '0.2', '0.3', '0.4'],
        'values': np.array([
            [13.31, 15.39, 19.68],
            [13.49, 15.63, 19.95],
            [13.07, 15.08, 19.34],
            [13.64, 15.84, 19.98],
        ])
    },
    'd_model': {
        'labels': ['16', '32', '64', '128'],
        'values': np.array([
            [13.07, 15.08, 19.34],
            [13.57, 15.74, 19.98],
            [13.43, 15.51, 19.79],
            [13.46, 15.58, 19.87],
        ])
    },
    'input_length': {
        'labels': ['24', '48', '72', '168'],
        'values': np.array([
            [13.23, 15.31, 19.57],
            [13.26, 15.36, 19.63],
            [13.07, 15.08, 19.34],
            [13.86, 16.02, 20.38],
        ])
    }
}

# =========================
# 3. 子图标题
# =========================
subtitles = {
    'num_heads': r'(a) Number of attention heads $num\_heads$',
    'dropout': r'(b) Dropout',
    'd_model': r'(c) Hidden dimension $d_{model}$',
    'input_length': r'(d) Input history length $input\_length$'
}

# =========================
# 4. 统一纵轴范围
# =========================
y_min, y_max = 10, 20.8

# =========================
# 5. 绘图函数
# =========================
def plot_panel(fig, outer_spec, panel_key):
    inner = GridSpecFromSubplotSpec(
        2, 1,
        subplot_spec=outer_spec,
        height_ratios=[0.16, 0.84],
        hspace=0.08
    )

    # ---------- 图例 ----------
    ax_leg = fig.add_subplot(inner[0])
    ax_leg.set_facecolor(AX_BG)
    ax_leg.set_xticks([])
    ax_leg.set_yticks([])
    for spine in ax_leg.spines.values():
        spine.set_linewidth(1.1)

    labels = data[panel_key]['labels']
    x_positions = np.linspace(0.08, 0.78, len(labels))
    for i, (xp, lab) in enumerate(zip(x_positions, labels)):
        rect = Rectangle(
            (xp, 0.25), 0.09, 0.5,
            transform=ax_leg.transAxes,
            facecolor=colors[i],
            edgecolor='black',
            linewidth=0.8
        )
        ax_leg.add_patch(rect)
        ax_leg.text(
            xp + 0.10, 0.5, lab,
            va='center', ha='left',
            fontsize=15,
            transform=ax_leg.transAxes
        )

    # ---------- 柱状图 ----------
    ax = fig.add_subplot(inner[1])
    ax.set_facecolor(AX_BG)

    values = data[panel_key]['values']

    x = np.array([0.0, 0.95, 1.90])   # 压缩组间距
    width = 0.22                      # 柱子更宽
    offsets = np.array([-1.5, -0.5, 0.5, 1.5]) * width

    for i in range(values.shape[0]):
        ax.bar(
            x + offsets[i],
            values[i],
            width=width * 0.98,
            color=colors[i],
            edgecolor='black',
            linewidth=0.35
        )

    ax.set_xticks(x)
    ax.set_xticklabels(datasets, fontsize=13)
    ax.set_ylabel('MAE', fontsize=16)

    # 关键：固定纵坐标范围
    ax.set_ylim(y_min, y_max)
    ax.set_yticks([10, 12, 14, 16, 18, 20])

    ax.grid(axis='y', linestyle='--', linewidth=0.7, alpha=0.6, color='gray')
    ax.set_axisbelow(True)
    ax.tick_params(direction='in', length=4, width=1.0)

    ax.set_xlim(-0.50, 2.40)

    ax.text(
        0.5, -0.16,
        subtitles[panel_key],
        transform=ax.transAxes,
        ha='center', va='top',
        fontsize=15,
        fontweight='bold'
    )

    return ax

# =========================
# 6. 主画布
# =========================
fig = plt.figure(figsize=(13.6, 9.6), facecolor=FIG_BG)
outer = GridSpec(2, 2, figure=fig, wspace=0.12, hspace=0.22)

plot_panel(fig, outer[0, 0], 'num_heads')
plot_panel(fig, outer[0, 1], 'dropout')
plot_panel(fig, outer[1, 0], 'd_model')
plot_panel(fig, outer[1, 1], 'input_length')



'''
fig.text(
    0.5, 0.018,
    r'The MAE values of AirMSGS under different hyperparameters',
    ha='center', fontsize=16
)
'''

plt.tight_layout(rect=[0.02, 0.05, 0.98, 0.98])
plt.savefig('hyperparameter_analysis_mae_y10_20.png', bbox_inches='tight')
plt.show()