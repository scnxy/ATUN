import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, linregress, t
import os

# =================== 1. 全局绘图风格 (SCI Standard) ===================
FS_ADD = 6  # 你可以在这里修改，比如改为 6 或 8，所有字体会同步放大

# =================== 2. 全局绘图风格 (动态计算) ===================
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman'],
    'font.size': 12 + FS_ADD,
    'axes.titlesize': 14 + FS_ADD,
    'axes.labelsize': 20 + FS_ADD,   # 对应 xlabel/ylabel
    'xtick.labelsize': 18 + FS_ADD,  # 对应刻度
    'ytick.labelsize': 18 + FS_ADD,  # 对应刻度
    'legend.fontsize': 14 + FS_ADD,
    'figure.dpi': 300,
    'axes.facecolor': 'white',
    'figure.facecolor': 'white',
    'savefig.dpi': 600
})

# =================== 2. 核心处理函数 ===================
def build_scan_df(df, n_scan):
    """从长表构建宽表"""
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

def plot_icc_comparison(df_wide, cfg):
    """根据配置绘制 2D 一致性图"""
    x = df_wide['Scan1'].values
    y = df_wide['Scan2'].values
    
    # 统计计算
    r, p = pearsonr(x, y)
    slope, intercept, _, _, _ = linregress(x, y)
    
    # 准备拟合线与 CI
    x_fit = np.linspace(cfg['min_val'], cfg['max_val'], 100)
    y_fit = slope * x_fit + intercept
    
    n = len(x)
    t_val = t.ppf(0.975, n - 2)
    s_err = np.sqrt(np.sum((y - (slope * x + intercept))**2) / (n - 2))
    ci = t_val * s_err * np.sqrt(1/n + (x_fit - np.mean(x))**2 / np.sum((x - np.mean(x))**2))

    # 开始绘图
    fig, ax = plt.subplots(figsize=(7, 7))
    
    # 层级 1: Identity Line (背景参考)
    ax.plot([cfg['min_val'], cfg['max_val']], [cfg['min_val'], cfg['max_val']], 
            '--', color='#7F8C8D', lw=1.5, label='Identity', zorder=1)
    
    # 层级 2: 95% CI 阴影
    ax.fill_between(x_fit, y_fit - ci, y_fit + ci, 
                    color=cfg['ci_color'], alpha=0.35, lw=0, label='95% CI', zorder=2)
    
    # 层级 3: 散点
    ax.scatter(x, y, color=cfg['ci_color'], alpha=0.75, edgecolor='k', s=80, zorder=4)
    
    # 层级 4: 拟合线
    ax.plot(x_fit, y_fit, color=cfg['line_color'], lw=3, label='Linear fit', zorder=5)

    # 文本信息 (保持黑色字体)
    p_str = r'$P < 0.001$' if p < 0.001 else rf'$P = {p:.3f}$'
    stats_text = rf'$r = {r:.3f}$' + '\n' + p_str
    ax.text(0.05, 0.95, stats_text, transform=ax.transAxes, 
            fontsize=18 + FS_ADD,  # 动态增加
            fontweight='bold', va='top', ha='left',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white', alpha=0.8, edgecolor='#eeeeee'))

    # 美化
    ax.set_xlabel('Scan 1', fontsize=20 + FS_ADD + 3)
    ax.set_ylabel('Scan 2', fontsize=20 + FS_ADD + 3)
    ax.set_xlim(cfg['min_val'], cfg['max_val'])
    ax.set_ylim(cfg['min_val'], cfg['max_val'])
    ax.set_title(
        cfg['title'],
        fontweight='bold',
        fontsize=25,
        pad=18
    )

    ax.grid(True, linestyle=':', alpha=0.4)
    ax.legend(frameon=False, loc='lower right', fontsize=14 + FS_ADD)
    
    plt.tight_layout()
    plt.savefig(cfg['save_name'], bbox_inches='tight')
    print(f"Successfully saved: {cfg['save_name']}")
    plt.close()

# =================== 3. 任务执行控制台 ===================

# 定义两个任务的差异化配置
tasks = [
    {
        'file_path': 'melted_data.csv',
        'min_val': 17,
        'max_val': 43,
        'ci_color': '#2c7bb6',    # 科技蓝
        'line_color': '#1a4a6e',  # 深蓝
        'save_name': 'ICC2D_Original_Blue.png',
        'title': 'Test–Retest Consistency (ATUN-O)'
    },
    {
        'file_path': '/Volumes/XPG/Content/melted_data_4to1.csv',
        'min_val': 13,
        'max_val': 33,
        'ci_color': '#fdae61',    # 温暖橙
        'line_color': '#E67E22',  # 深橙
        'save_name': 'ICC2D_4to1_Orange.png',
        'title': 'Test–Retest Consistency (ATUN-S)'
    }
]

for task in tasks:
    if os.path.exists(task['file_path']):
        # 读取数据
        df_raw = pd.read_csv(task['file_path'])
        
        # 预处理
        df_processed = build_scan_df(df_raw, 2)
        
        # 异常值过滤 (Scan1 < 50)
        df_processed = df_processed[df_processed['Scan1'] < 50]
        
        # 绘图
        plot_icc_comparison(df_processed, task)
    else:
        print(f"Warning: File not found - {task['file_path']}")

print("\nAll tasks completed.")