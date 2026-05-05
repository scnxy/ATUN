import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.patches import Circle
from scipy.stats import t
from scipy.stats import linregress
import os

def plot_scatter_with_ci(ax, x, y, xlabel, ylabel, title, base_color, min_val, max_val, label_letter):
    """
    绘制带置信区间的散点回归图
    """
    # --- 散点与回归线 ---
    ax.scatter(x, y, s=60, c=base_color, edgecolors='#333333', linewidth=0.7, alpha=0.7, zorder=4)
    
    # Identity line
    ax.plot([min_val, max_val], [min_val, max_val], ls='--', lw=1.2, c='#7F8C8D', label='Identity', zorder=1)

    # 线性回归计算
    slope, intercept, r_val, p_val, _ = linregress(x, y)
    x_fit = np.linspace(min_val, max_val, 100)
    y_fit = slope * x_fit + intercept
    ax.plot(x_fit, y_fit, color=base_color, lw=2.2, zorder=5, label='Linear fit')

    # 95% CI 计算
    n = len(x)
    t_val = t.ppf(0.975, n - 2)
    s_err = np.sqrt(np.sum((y - (slope * x + intercept))**2) / (n - 2))
    ci = t_val * s_err * np.sqrt(1/n + (x_fit - np.mean(x))**2 / np.sum((x - np.mean(x))**2))
    ax.fill_between(x_fit, y_fit - ci, y_fit + ci, color=base_color, alpha=0.15, linewidth=0, zorder=2)

    # --- 比例与坐标轴控制 (确保正方形) ---
    ax.set_xlim(min_val, max_val)
    ax.set_ylim(min_val, max_val)
    ax.set_aspect('equal', adjustable='box') # 核心：强制正方形
    
    ax.set_xlabel(xlabel, fontsize=18)
    ax.set_ylabel(ylabel, fontsize=18)
    
    # 标题左对齐，符合顶刊风格
    ax.set_title(f'{title}', fontsize=18, fontweight='bold', pad=10)

    # --- 纯黑字体 Legend (应用户要求) ---
    ax.legend(frameon=False, loc='upper left', fontsize=10, labelcolor='black')

    # --- 纯黑统计信息文本框 (右下角) ---
    p_str = r'$P < 0.001$' if p_val < 0.001 else rf'$P = {p_val:.3f}$'
    stats_label = rf"$r = {r_val:.3f}$" + "\n" + p_str
    ax.text(0.95, 0.05, stats_label, transform=ax.transAxes,
            va='bottom', ha='right', fontsize=11, fontweight='bold', 
            color='black', # 字体设为纯黑
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white', alpha=0.85, edgecolor='#dddddd'))



# =================== 全局绘图风格 (SCI Standard) ===================


# =================== 样式配置 ===================
STYLE_CONFIG = {
    # 点的样式
    'point_color': '#5DADE2',     # 升级版 Skyblue，更适合打印
    'point_edge_color': 'k',      # 黑色边框，高对比度
    'point_size': 80,             # 点的大小
    'point_lw': 0.8,              # 点的边框粗细
    'point_alpha': 0.85,          # 实点透明度

    # 投影样式
    'shadow_color': '#808080',    # 纯灰
    'shadow_alpha': 0.15,         # 非常淡，仅作位置参考

    # 网格样式 (关键：要细！)
    'grid_color': '#C0C0C0',      
    'grid_style': '--',           
    'grid_width': 0.5,            # 0.5 是 SCI 图表的黄金粗细

    # 对角线样式
    'identity_line_color': '#333333', 
    'identity_line_width': 1.5,
}
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman'],
    'mathtext.fontset': 'stix',
    'font.size': 12,
    'axes.labelsize': 16,
    'figure.dpi': 300,
    'savefig.dpi': 600
})

# =================== 2. 通用处理函数 ===================
def build_scan_df(df, n_scan):
    counts = df.groupby('SampleID')['TimePoint'].nunique()
    valid_ids = counts[counts == n_scan].index
    df_sub = df[df['SampleID'].isin(valid_ids)]
    df_clean = df_sub.groupby(['SampleID', 'TimePoint'], as_index=False)['Value'].mean()
    records = []
    for sid, g in df_clean.groupby('SampleID'):
        g = g.sort_values('TimePoint')
        values = g['Value'].dropna().values
        if len(values) == n_scan:
            records.append([sid] + list(values))
    cols = ['SampleID'] + [f'Scan{i+1}' for i in range(n_scan)]
    return pd.DataFrame(records, columns=cols)

def plot_3d_identity(df_wide, cfg):
    """绘制 3D 一致性散点图"""
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # 强制正方体比例
    ax.set_box_aspect((1, 1, 1))
    
    min_v, max_v = cfg['min_val'], cfg['max_val']
    
    # --- 1. 绘制投影 (Shadows) ---
    shadow_params = {'s': 40, 'alpha': 0.15, 'c': '#808080', 'edgecolors': 'none'}
    ax.scatter(df_wide['Scan1'], df_wide['Scan2'], zs=min_v, zdir='z', **shadow_params)
    ax.scatter(df_wide['Scan1'], df_wide['Scan3'], zs=max_v, zdir='y', **shadow_params)
    ax.scatter(df_wide['Scan2'], df_wide['Scan3'], zs=min_v, zdir='x', **shadow_params)

    # --- 2. 绘制实际数据点 ---
    ax.scatter(
        df_wide['Scan1'], df_wide['Scan2'], df_wide['Scan3'],
        c=cfg['point_color'],
        s=120,
        edgecolors='k',
        linewidth=0.6,
        alpha=0.8,
        depthshade=True
    )

    # --- 3. 绘制对角线 ---
    ax.plot([min_v, max_v], [min_v, max_v], [min_v, max_v],
            ls='--', c='#333333', lw=1.5, label='Identity Line')

    # --- 4. 美化轴与网格 ---
    ax.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))

    grid_params = {'color': '#C0C0C0', 'linestyle': '--', 'linewidth': 0.5}
    ax.xaxis._axinfo["grid"].update(grid_params)
    ax.yaxis._axinfo["grid"].update(grid_params)
    ax.zaxis._axinfo["grid"].update(grid_params)

    # 标签与刻度
    label_font = {'fontsize': 24, 'family': 'Times New Roman'}
    ax.set_xlabel('Scan 1', labelpad=10, **label_font)
    ax.set_ylabel('Scan 2', labelpad=10, **label_font)
    ax.set_zlabel('Scan 3', labelpad=10, **label_font)
    ax.tick_params(labelsize=20)

    ticks = np.arange(min_v, max_v + 1, 5)
    ax.set_xticks(ticks); ax.set_yticks(ticks); ax.set_zticks(ticks)
    ax.set_xlim(min_v, max_v); ax.set_ylim(min_v, max_v); ax.set_zlim(min_v, max_v)
    ax.set_title(
        f'Joint Distribution of Three Scans ({cfg["task_name"]})',
        fontsize=24,
        fontweight='bold',
        pad=12
    )

    # --- 5. 视角与保存控制 (核心修复) ---
    ax.view_init(elev=25, azim=-60)
    # 增加 dist 值：让图形在框内缩小，给标签留出空间
    # ax.dist = 11.5 

    # 手动微调边距，不要用负数
    # plt.subplots_adjust(left=0.05, right=0.95, bottom=0.05, top=0.95)
    
    plt.savefig(cfg['save_name'], bbox_inches='tight', pad_inches=0.3)
    print(f"Saved: {cfg['save_name']}")
    plt.close()

# =================== 3. 任务配置与执行 ===================

tasks = [
    {
        'task_name': 'ATUN-O',
        'file_path': 'melted_data.csv',
        'min_val': 17,
        'max_val': 37,
        'point_color': '#2c7bb6',
        'save_name': 'ICC3D_ATUN-O.png'
    },
    {
        'task_name': 'ATUN-S',
        'file_path': '/Volumes/XPG/Content/melted_data_4to1.csv',
        'min_val': 13,
        'max_val': 33,
        'point_color': '#fdae61',
        'save_name': 'ICC3D_ATUN-S.png'
    }
]

for task in tasks:
    if os.path.exists(task['file_path']):
        df_raw = pd.read_csv(task['file_path'])
        df_wide = build_scan_df(df_raw, 3)
        
        # 裁剪数据范围
        mask = (df_wide['Scan1'] >= task['min_val']) & (df_wide['Scan1'] <= task['max_val']) & \
               (df_wide['Scan2'] >= task['min_val']) & (df_wide['Scan2'] <= task['max_val']) & \
               (df_wide['Scan3'] >= task['min_val']) & (df_wide['Scan3'] <= task['max_val'])
        df_ready = df_wide.loc[mask].copy()
        
        plot_3d_identity(df_ready, task)

        df_3scan = df_wide
        X = df_3scan[['Scan1', 'Scan2', 'Scan3']].values
        v = np.array([1, 1, 1]) / np.sqrt(3)
        e1 = np.array([1, -1, 0]) / np.sqrt(2)
        e2 = np.array([1, 1, -2]) / np.sqrt(6)
        X_perp = X - np.outer(X @ v, v)
        u_proj, w_proj = X_perp @ e1, X_perp @ e2

        # 创建 2x2 画布
        fig, axes = plt.subplots(2, 2, figsize=(8, 7))
        axes_flat = axes.flatten()

        # SCI 配色方案 (用于点和线，非字体)
        sci_palette = ['#2E5A88', '#C0392B', '#27AE60', '#8E44AD']
        pairs = [('Scan1', 'Scan2'), ('Scan1', 'Scan3'), ('Scan2', 'Scan3')]
        letters = ['(A)', '(B)', '(C)', '(D)']

        # --- 绘制子图 A, B, C (两两相关性) ---
        pair_titles = [
            'Scan 1 vs Scan 2',
            'Scan 1 vs Scan 3',
            'Scan 2 vs Scan 3'
        ]
        for i in range(3):
            x_n, y_n = pairs[i]
            plot_scatter_with_ci(
                axes_flat[i],
                df_3scan[x_n].values,
                df_3scan[y_n].values,
                xlabel=f"{x_n.replace('Scan', 'Scan ')}",
                ylabel=f"{y_n.replace('Scan', 'Scan ')}",
                title=f'{pair_titles[i]}',
                base_color=sci_palette[i],
                min_val=task['min_val'],
                max_val=task['max_val'],
                label_letter=letters[i]
            )


        # --- 绘制子图 D (投影图) ---
        ax_p = axes_flat[3]
        proj_color = sci_palette[3]

        # 绘制投影点
        ax_p.scatter(u_proj, w_proj, s=60, c=proj_color, edgecolors='#333333', linewidth=0.7, alpha=0.7, zorder=3)

        # 绘制参考圆 (SD 圈)
        for r in [1, 2, 3]: # 增加一个圈
            ax_p.add_patch(Circle((0, 0), r, fill=False, ls='--', lw=1, edgecolor='#BDC3C7', alpha=0.6, zorder=1))

        # 自动计算投影图的最佳坐标范围，确保也是正方形且对称
        limit = max(np.max(np.abs(u_proj)), np.max(np.abs(w_proj))) * 1.2
        ax_p.set_xlim(-limit, limit)
        ax_p.set_ylim(-limit, limit)
        ax_p.set_aspect('equal', adjustable='box') # 强制 D 图也是严格正方形

        # 辅助线
        ax_p.axhline(0, ls=':', lw=1, color='#BDC3C7', zorder=1)
        ax_p.axvline(0, ls=':', lw=1, color='#BDC3C7', zorder=1)

        # 美化 D 图标签
        ax_p.set_xlabel('Deviation Component 1', fontsize=18)
        ax_p.set_ylabel('Deviation Component 2', fontsize=18)
        # ax_p.set_title(f'{letters[3]} Orthogonal Projection', fontsize=14, fontweight='bold', loc='left', pad=12)
        ax_p.set_title(
            f'Orthogonal Projection',
            fontsize=18,
            fontweight='bold',
            pad=10
        )

        # D 图说明文字 (纯黑字体)
        ax_p.text(0.95, 0.05, "Center (0,0): Perfect Agreement\nCircles: Deviation Scales", 
                transform=ax_p.transAxes, va='bottom', ha='right', fontsize=10, 
                color='black', fontstyle='italic',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='white', alpha=0.85, edgecolor='#dddddd'))

        # --- 全局布局优化 ---
        plt.subplots_adjust(
            left=0.08, 
            right=0.95, 
            top=0.92, 
            bottom=0.08, 
            hspace=0.44, # 缩小上下子图的垂直间距
            wspace=0.01  # 缩小左右子图的水平间距
        )
        plt.savefig(f'Integrated_{task['task_name']}_Analysis_2x2_Final.png', dpi=600, bbox_inches='tight')
    else:
        print(f"Skipping: {task['file_path']} (Not found)")

