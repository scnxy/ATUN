import json
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict
from matplotlib.ticker import MultipleLocator, AutoMinorLocator

# ==========================================
# 1. 核心配置 (高信息密度 SCI 风格)
# ==========================================
STYLE_CONFIG = {
    "font_family": "serif", 
    "size_title": 18,
    "size_axis_label": 14,
    "size_tick_label": 11, # 稍微缩小，容纳更多刻度
    "size_legend": 12,
    "line_width": 1.8,      # 不平滑时，线条稍细一点更有质感
    "marker_size": 4,       # 添加微小 Marker
    "dpi": 600,
    "color_o": "#2878B5", 
    "color_s": "#C82423", 
}

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman'],
    'axes.grid': False, # 手动控制 Grid 以免太乱
    'mathtext.fontset': 'stix',
})


# ==========================================
# 2. 数据加载函数
# ==========================================
def load_and_process(path, is_atun_o=False):
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        stats = defaultdict(list)
        for subj_id, epochs_data in data.items():
            # ATUN-O 特有的 HC 过滤逻辑
            if is_atun_o:
                parts = subj_id.split("_")
                if len(parts) <= 1 or parts[1] != "HC":
                    continue
            
            for ep_str, metrics in epochs_data.items():
                if 'dice' in metrics:
                    stats[int(ep_str)].append(metrics['dice'])
        
        # 仅取 1-40 epoch
        epochs_sorted = sorted([e for e in stats.keys() if 1 <= e <= 40])
        avg_vals = [np.mean(stats[e]) for e in epochs_sorted]
        std_vals = [np.std(stats[e]) for e in epochs_sorted]
        return epochs_sorted, avg_vals, std_vals
    except FileNotFoundError:
        print(f"错误: 找不到文件 {path}")
        return [], [], []

# --- 设置你的真实路径 ---
path_o = "metrics_80_100_epoch.json"
path_s = "/Volumes/XPG/Content/metrics_A_trial_3_lr5e-05_bs8_epoch.json"

# 加载数据
eps_o, avg_o, std_o = load_and_process(path_o, is_atun_o=True)
eps_s, avg_s, std_s = load_and_process(path_s, is_atun_o=False)

# ==========================================
# 3. 绘图（顶会最终版）
# ==========================================
# ... [前面的数据加载部分保持不变] ...

if not avg_o or not avg_s:
    print("数据加载失败，请检查文件路径是否正确。")
else:
    # 使用原始数据（保持高信息密度）
    np_avg_o, np_std_o = np.array(avg_o), np.array(std_o)
    np_avg_s, np_std_s = np.array(avg_s), np.array(std_s)
    
    fig, ax = plt.subplots(figsize=(8, 6))

    # ===== 1. 坐标轴与精细刻度设计 (核心修改) =====
    # 稍微拓宽边界以完整显示 0 和 40 的 Ticks
    ax.set_xlim(-1, 42) 
    
    # 设置刻度定位器
    from matplotlib.ticker import MultipleLocator
    ax.xaxis.set_major_locator(MultipleLocator(5))   # 每 5 个 epoch 一个主刻度
    ax.xaxis.set_minor_locator(MultipleLocator(1))   # 每个 epoch 一个次刻度
    ax.yaxis.set_major_locator(MultipleLocator(0.02)) # 主刻度间距 0.02
    ax.yaxis.set_minor_locator(MultipleLocator(0.005)) # 次刻度间距 0.005

    # 自动计算 Y 轴范围并增加 15% 的呼吸空间
    all_vals = np.concatenate([np_avg_o, np_avg_s])
    y_min, y_max = all_vals.min(), all_vals.max()
    y_margin = (y_max - y_min) * 0.15
    ax.set_ylim(y_min - y_margin, y_max + y_margin)

    # 网格线设计：主刻度稍深，次刻度极淡
    ax.grid(which='major', axis='both', linestyle='-', alpha=0.12, color='black', zorder=0)
    ax.grid(which='minor', axis='both', linestyle=':', alpha=0.05, color='gray', zorder=0)

    # ===== 2. 绘制原始数据 (原始波动更能体现稳定性) =====
    # ATUN-O (Baseline)
    ax.plot(eps_o, np_avg_o, 
            color=STYLE_CONFIG["color_o"], 
            linewidth=1.5, 
            alpha=0.6, 
            marker='o', markersize=4,
            markerfacecolor='white', markeredgewidth=0.8,
            label='ATUN-O', zorder=3)
    
    # 极轻微的阴影表示标准差
    ax.fill_between(eps_o, np_avg_o - np_std_o*0.1, np_avg_o + np_std_o*0.1, 
                    color=STYLE_CONFIG["color_o"], alpha=0.05, zorder=2)

    # ATUN-S (Ours)
    ax.plot(eps_s, np_avg_s, 
            color=STYLE_CONFIG["color_s"], 
            linewidth=2.2, 
            marker='s', markersize=4.5,
            label=r'ATUN-S', zorder=5)
    
    ax.fill_between(eps_s, np_avg_s - np_std_s*0.15, np_avg_s + np_std_s*0.15, 
                    color=STYLE_CONFIG["color_s"], alpha=0.1, zorder=4)

    # ===== 3. 细节微调 =====
    ax.set_xlabel("Epochs", fontsize=STYLE_CONFIG["size_axis_label"], fontweight='bold', labelpad=10)
    ax.set_ylabel("Dice Coefficient", fontsize=STYLE_CONFIG["size_axis_label"], fontweight='bold', labelpad=10)
    
    # 刻度向内，且四周显示刻度线以增强参考感
    ax.tick_params(which='both', direction='in', top=True, right=True, labelsize=STYLE_CONFIG["size_tick_label"])
    
    # 移除顶部和右侧边框线条，但保留刻度
    ax.spines['top'].set_alpha(0.3)
    ax.spines['right'].set_alpha(0.3)
    
    # 图例设计
    ax.legend(loc='lower right', frameon=True, fontsize=STYLE_CONFIG["size_legend"], 
              facecolor='white', framealpha=0.8, edgecolor='none')

    plt.tight_layout()
    plt.savefig('Publication_High_Density_Plot.png', dpi=STYLE_CONFIG["dpi"], bbox_inches='tight')
    plt.show()