import pandas as pd
import pingouin as pg
import numpy as np


def get_dataset_summary(df, name, age_col='age'):
    summary = {
        "数据集 (Dataset)": name,
        "样本量 (Size)": len(df),
        "年龄范围 (Age Range)": f"{df[age_col].min()} - {df[age_col].max()}",
        "平均年龄 (Mean Age)": round(df[age_col].mean(), 2)
    }
    return summary

# 读取预测结果数据
melted_data = pd.read_csv('/Volumes/XPG/Content/安定/melted_data.csv')
melted_data_4to1 = pd.read_csv('/Volumes/XPG/Content/安定/melted_data_4to1.csv')

# 读取Test-Retest数据集
ds1 = pd.read_csv('/Volumes/XPG/Content/Test-Retest/DS1.csv')
ds10 = pd.read_csv('/Volumes/XPG/Content/Test-Retest/DS10.csv')
ds11 = pd.read_csv('/Volumes/XPG/Content/Test-Retest/DS11.csv')

# 拆分DS1为HC和MDD两个数据集
ds1_hc = ds1[ds1['SampleID'].str.startswith('HC')].copy()
ds1_mdd = ds1[ds1['SampleID'].str.startswith('MDD')].copy()

results = [
    get_dataset_summary(ds1_hc, "DS1 HC"),
    get_dataset_summary(ds1_mdd, "DS1 MDD"),
    get_dataset_summary(ds10, "DS10"),
    get_dataset_summary(ds11, "DS11")
]

summary_df = pd.DataFrame(results)
print(summary_df.to_markdown(index=False))


def calculate_icc_for_dataset(dataset_df, melted_df, dataset_name, model_name):
    """
    计算指定数据集的ICC值

    使用ICC(A,k): 绝对一致性，平均评分版本
    这对应于传统分类中的ICC(2,k)

    参数:
    - dataset_df: 包含TimepointCombination的数据集
    - melted_df: melted_data或melted_data_4to1
    - dataset_name: 数据集名称(用于输出)
    - model_name: 模型名称(用于输出)
    """
    all_data = []

    # 确保melted_df的SampleID是字符串类型
    melted_df_copy = melted_df.copy()
    melted_df_copy['SampleID'] = melted_df_copy['SampleID'].astype(str)

    # 遍历数据集中的每个样本
    for idx, row in dataset_df.iterrows():
        sample_id = row['SampleID']
        # 如果是数字类型，格式化为8位字符串（补足前导零）
        if isinstance(sample_id, (int, float)):
            sample_id = f'{int(sample_id):08d}'
        else:
            sample_id = str(sample_id)
        timepoint_combo = row['TimepointCombination']

        # 解析时间点组合 (例如 "1_2" -> ['1', '2'])
        timepoints = timepoint_combo.split('_')

        # 从melted_df中提取该样本在这些时间点的数据
        sample_data = melted_df_copy[
            (melted_df_copy['SampleID'] == sample_id) &
            (melted_df_copy['TimePoint'].isin(timepoints))
        ][['SampleID', 'TimePoint', 'Value']].copy()

        if len(sample_data) >= 2:
            all_data.append(sample_data)

    if len(all_data) == 0:
        print(f"{dataset_name} - {model_name}: 无有效数据")
        return None

    # 合并所有样本数据
    combined_data = pd.concat(all_data, ignore_index=True)

    # 确保数据类型正确
    combined_data['Value'] = pd.to_numeric(combined_data['Value'], errors='coerce')
    combined_data = combined_data.dropna(subset=['Value'])

    # 检查是否有足够的数据
    n_samples = combined_data['SampleID'].nunique()
    n_timepoints = combined_data['TimePoint'].nunique()

    print(f"{dataset_name} - {model_name}: {n_samples}个样本, {n_timepoints}个时间点, {len(combined_data)}条记录")

    if n_samples < 2 or n_timepoints < 2:
        print(f"{dataset_name} - {model_name}: 样本数或时间点不足")
        return None

    try:
        # 计算ICC
        icc_result = pg.intraclass_corr(
            data=combined_data,
            targets='SampleID',
            raters='TimePoint',
            ratings='Value'
        )
        # 获取ICC(A,k)值 - 这对应于ICC(2,k)，即绝对一致性平均评分版本
        icc_row = icc_result[icc_result['Type'] == 'ICC(A,k)']
        if len(icc_row) == 0:
            print(f"{dataset_name} - {model_name}: 无法获取ICC(A,k)结果")
            print(f"可用类型: {icc_result['Type'].tolist()}")
            return None

        icc_value = icc_row['ICC'].values[0]
        ci = icc_row['CI95'].values[0]

        if isinstance(ci, (list, tuple, np.ndarray)):
            ci_lower, ci_upper = ci[0], ci[1]
        else:
            ci_lower, ci_upper = ci, ci

        # 同时获取其他ICC类型用于参考
        icc_1k = icc_result[icc_result['Type'] == 'ICC(1,k)']['ICC'].values[0]
        icc_ck = icc_result[icc_result['Type'] == 'ICC(C,k)']['ICC'].values[0]

        print(f"{dataset_name} - {model_name}:")
        print(f"  ICC(1,k) = {icc_1k:.4f} (随机效应模型)")
        print(f"  ICC(A,k) = {icc_value:.4f} (绝对一致性, 95% CI: {ci_lower:.4f} - {ci_upper:.4f})")
        print(f"  ICC(C,k) = {icc_ck:.4f} (一致性)")

        return {
            'Dataset': dataset_name,
            'Model': model_name,
            'ICC_1k': icc_1k,
            'ICC_Ak': icc_value,
            'ICC_Ck': icc_ck,
            'CI95_lower': ci_lower,
            'CI95_upper': ci_upper,
            'N_Samples': n_samples,
            'N_Timepoints': n_timepoints,
            'N_Observations': len(combined_data)
        }

    except Exception as e:
        print(f"{dataset_name} - {model_name}: 计算ICC时出错 - {str(e)}")
        import traceback
        traceback.print_exc()
        return None


# 存储所有结果
all_results = []

print("\n" + "="*60)
print("开始计算ICC...")
print("="*60)

# 1. DS1 HC - 两个模型都测试
print("\n--- DS1 HC (1:1划分模型) ---")
result = calculate_icc_for_dataset(ds1_hc, melted_data, 'DS1_HC', '1:1_Model')
if result:
    all_results.append(result)

print("\n--- DS1 HC (4:1划分模型) ---")
result = calculate_icc_for_dataset(ds1_hc, melted_data_4to1, 'DS1_HC', '4:1_Model')
if result:
    all_results.append(result)

# 2. DS1 MDD - 两个模型都测试
print("\n--- DS1 MDD (1:1划分模型) ---")
result = calculate_icc_for_dataset(ds1_mdd, melted_data, 'DS1_MDD', '1:1_Model')
if result:
    all_results.append(result)

print("\n--- DS1 MDD (4:1划分模型) ---")
result = calculate_icc_for_dataset(ds1_mdd, melted_data_4to1, 'DS1_MDD', '4:1_Model')
if result:
    all_results.append(result)

# 3. DS10 - 两个模型都测试
print("\n--- DS10 (1:1划分模型) ---")
result = calculate_icc_for_dataset(ds10, melted_data, 'DS10', '1:1_Model')
if result:
    all_results.append(result)

print("\n--- DS10 (4:1划分模型) ---")
result = calculate_icc_for_dataset(ds10, melted_data_4to1, 'DS10', '4:1_Model')
if result:
    all_results.append(result)

# 4. DS11 - 两个模型都测试
print("\n--- DS11 (1:1划分模型) ---")
result = calculate_icc_for_dataset(ds11, melted_data, 'DS11', '1:1_Model')
if result:
    all_results.append(result)

print("\n--- DS11 (4:1划分模型) ---")
result = calculate_icc_for_dataset(ds11, melted_data_4to1, 'DS11', '4:1_Model')
if result:
    all_results.append(result)

# 汇总结果
print("\n" + "="*60)
print("ICC计算结果汇总")
print("="*60)

results_df = pd.DataFrame(all_results)
if not results_df.empty:
    # 重新排列列顺序
    col_order = ['Dataset', 'Model', 'ICC_Ak', 'CI95_lower', 'CI95_upper',
                 'ICC_1k', 'ICC_Ck', 'N_Samples', 'N_Timepoints', 'N_Observations']
    results_df = results_df[col_order]
    print(results_df.to_string(index=False))

    # 保存结果到CSV
    output_path = '/Volumes/XPG/Content/安定/icc_results.csv'
    results_df.to_csv(output_path, index=False)
    print(f"\n结果已保存到: {output_path}")

    # 计算加权平均ICC
    print("\n" + "="*60)
    print("加权平均ICC结果")
    print("="*60)

    weighted_results = []
    for model in ['1:1_Model', '4:1_Model']:
        model_data = results_df[results_df['Model'] == model]
        if len(model_data) > 0:
            # 按样本数加权平均
            weights = model_data['N_Samples']
            weighted_icc = np.average(model_data['ICC_Ak'], weights=weights)
            total_samples = weights.sum()

            weighted_results.append({
                'Model': model,
                'Weighted_ICC_Ak': weighted_icc,
                'Total_Samples': total_samples
            })
            print(f"{model}: 加权平均ICC = {weighted_icc:.4f} (总样本数: {total_samples})")

    # 保存加权平均结果
    weighted_df = pd.DataFrame(weighted_results)
    weighted_output_path = '/Volumes/XPG/Content/安定/icc_weighted_average.csv'
    weighted_df.to_csv(weighted_output_path, index=False)
    print(f"\n加权平均结果已保存到: {weighted_output_path}")

    # 绘制折线图
    print("\n" + "="*60)
    print("绘制折线图...")
    print("="*60)

    import matplotlib.pyplot as plt

    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman'] + plt.rcParams['font.serif']
    plt.rcParams['axes.unicode_minus'] = False

    # 强化边框与线条粗细 (骨架感)
    plt.rcParams['axes.linewidth'] = 2.5       # 坐标轴线加粗
    # plt.rcParams['xtick.major.width'] = 2.0    # x轴刻度加粗
    # plt.rcParams['ytick.major.width'] = 2.0    # y轴刻度加粗
    plt.rcParams['lines.linewidth'] = 4.0      # 全局折线更粗

    # 隐藏多余边框
    plt.rcParams['axes.spines.top'] = False
    plt.rcParams['axes.spines.right'] = False

    # 准备数据
    datasets = ['DS1_HC', 'DS1_MDD', 'DS10', 'DS11']
    model_1_1 = results_df[results_df['Model'] == '1:1_Model'].set_index('Dataset').loc[datasets, 'ICC_Ak'].values
    model_4_1 = results_df[results_df['Model'] == '4:1_Model'].set_index('Dataset').loc[datasets, 'ICC_Ak'].values

    datasets_labels = datasets + ['Average']
    m1_vals = list(model_1_1) + [weighted_df[weighted_df['Model'] == '1:1_Model']['Weighted_ICC_Ak'].values[0]]
    m4_vals = list(model_4_1) + [weighted_df[weighted_df['Model'] == '4:1_Model']['Weighted_ICC_Ak'].values[0]]

    # --- 2. 创建画布 (保持 6:7 比例) ---
    fig, ax = plt.subplots(figsize=(9, 8), dpi=300)

    # 颜色与标记 (蓝红配)
    c1, c2 = '#1F77B4', '#D62728'
    x = np.arange(len(datasets_labels))

    # --- 3. 背景辅助线 (增加透明度减少干扰，但加粗) ---
    ax.grid(axis='y', linestyle='--', alpha=0.4, zorder=0, linewidth=1.5)
    ax.axvline(x=3.5, color='#000000', linestyle=':', linewidth=2.5, alpha=0.8)
    ax.axvspan(3.5, 4.5, color='gray', alpha=0.1, zorder=0)

    # --- 4. 核心折线图 (Ultra-Bold 线条与 Marker) ---
    ax.plot(x, m1_vals, 'o-', color=c1, linewidth=4.0, markersize=13, 
            label='ATUN-O', markerfacecolor=c1, markeredgecolor='white', markeredgewidth=2.5, zorder=3)
    ax.plot(x, m4_vals, 's-', color=c2, linewidth=4.0, markersize=12, 
            label='ATUN-S', markerfacecolor=c2, markeredgecolor='white', markeredgewidth=2.5, zorder=3)

    # --- 5. 数值标注 (字号提升至 13) ---
    for i in range(len(x)):
        m1_offset = 16 if m1_vals[i] >= m4_vals[i] else -25
        m4_offset = 16 if m4_vals[i] > m1_vals[i] else -25
        
        ax.annotate(f'{m1_vals[i]:.3f}', (x[i], m1_vals[i]), textcoords="offset points", 
                    xytext=(0, m1_offset), ha='center', fontsize=20, fontweight='bold', color=c1)
        ax.annotate(f'{m4_vals[i]:.3f}', (x[i], m4_vals[i]), textcoords="offset points", 
                    xytext=(0, m4_offset), ha='center', fontsize=20, fontweight='bold', color=c2)

    # --- 6. 坐标轴与标签 (字号全面大幅提升) ---
    # X轴刻度字号提升至 15
    ax.set_xticks(x)
    ax.set_xticklabels(datasets_labels, fontsize=22)
    
    # Y轴刻度字号提升至 14
    ax.tick_params(axis='y', labelsize=20)
    
    # 坐标轴 Label 字号提升至 18
    ax.set_ylabel('Score (ICC)', fontsize=28, labelpad=15)
    ax.set_xlabel('Dataset', fontsize=28, labelpad=15)
    
    # 限制范围
    ax.set_ylim(0.35, 1.05) 
    ax.set_yticks(np.arange(0.4, 1.1, 0.1))

    # --- 7. 标题与图例 (极致震撼字号) ---
    # 标题提升至 22
    ax.set_title('ICC Performance Comparison', fontsize=32, fontweight='bold', pad=30)
    
    # 图例字号提升至 15
    ax.legend(loc='lower left', frameon=False, fontsize=24, ncol=2, columnspacing=0.8)

    # 紧凑布局
    plt.tight_layout()

    # --- 8. 保存 ---
    plot_path = '/Volumes/XPG/Content/安定/icc_times_ultra_bold.png'
    plt.savefig(plot_path, dpi=600, bbox_inches='tight')
    print(f"超大Times字体强化图已保存到: {plot_path}")
    # plt.show()

else:
    print("没有成功计算任何ICC结果")
