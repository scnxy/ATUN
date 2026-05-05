import pandas as pd
import pingouin as pg
from itertools import combinations
import numpy as np
import argparse
import logging

# 配置日志记录
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='计算模型预测值的重测信度')
    parser.add_argument('--input', type=str, required=True, help='输入CSV文件路径')
    parser.add_argument('--output', type=str, default='ICC_results.csv', help='输出文件名')
    parser.add_argument('--method', type=str, choices=['ICC', 'Pearson'], default='ICC',
                       help='计算方法: ICC 或 Pearson')
    parser.add_argument('--min_samples', type=int, default=20,
                       help='最小共同样本数量阈值')
    return parser.parse_args()

def extract_id_and_time(col):
    """从列名中提取样本ID和时间点"""
    if '_' in col:
        parts = col.split('_')
        if len(parts) == 2:
            ID, time = parts
        else:
            ID = parts[0]
            time = '_'.join(parts[1:])
    elif len(col) >= 3 and col[-3] == 'V':
        ID = col[:-3]
        time = col[-3:]
    else:
        ID = col
        time = None
    return ID, time

def process_data(df):
    """处理数据并提取时间点信息"""
    columns_info = [extract_id_and_time(col) for col in df.columns]
    columns_df = pd.DataFrame(columns_info, columns=['SampleID', 'TimePoint'])
    # 跳过第一列（假设第一列是模型信息）
    columns_df = columns_df.iloc[1:].reset_index(drop=True)
    return columns_df

def find_valid_combinations(columns_df, min_samples):
    """寻找有效的时间点组合"""
    time_groups = columns_df.groupby('TimePoint').groups
    
    samples_per_timepoint = {}
    for time, indices in time_groups.items():
        samples_per_timepoint[time] = set(columns_df.loc[indices, 'SampleID'])
    
    valid_combinations = []
    for r in range(2, len(samples_per_timepoint)+1):
        for combo in combinations(samples_per_timepoint.keys(), r):
            common_samples = set.intersection(
                *(samples_per_timepoint[time] for time in combo))
            if len(common_samples) >= min_samples:
                valid_combinations.append((combo, common_samples))
    return valid_combinations

def calculate_reliability(df, columns_df, valid_combinations, method):
    """计算重测信度"""
    final_df = pd.DataFrame(index=range(df.shape[0]), columns=['Model'])
    final_df['Model'] = range(1, df.shape[0]+1)
    
    weights = []
    column_names = []
    melted_list = []
    for combo, samples in valid_combinations:
        combo_name = f"{'_'.join(combo)}_{len(samples)}"
        column_names.append(combo_name)
        weights.append(len(samples))
        
        logging.info(f"处理组合: {combo}，共同样本数: {len(samples)}")
        
        icc_values = []
        
        for model_idx in range(df.shape[0]):
            sample_values = pd.DataFrame(index=list(samples))
            
            for time_point in combo:
                for sample in samples:
                    mask = (columns_df['SampleID'] == sample) & (columns_df['TimePoint'] == time_point)
                    col_idx = columns_df[mask].index
                    if not col_idx.empty:
                        # 注意: DataFrame列索引比columns_df的行索引多1（因为跳过了第一列）
                        sample_values.loc[sample, time_point] = df.iloc[model_idx, col_idx[0]+1]
            
            melted = sample_values.reset_index().melt(
                id_vars='index', var_name='TimePoint', value_name='Value')
            melted.columns = ['SampleID', 'TimePoint', 'Value']
            melted['ModelIndex'] = len(samples)

            melted_list.append(melted)

            try:
                if method == 'ICC':
                    icc_result = pg.intraclass_corr(
                        data=melted, targets='SampleID', raters='TimePoint', ratings='Value')
                    icc_value = icc_result.loc[icc_result['Type'] == 'ICC2k', 'ICC'].values[0]
                else:  # Pearson
                    if len(combo) == 2:
                        corr, _ = pg.corr(
                            melted[melted['TimePoint'] == combo[0]]['Value'],
                            melted[melted['TimePoint'] == combo[1]]['Value'])
                        icc_value = corr['r'].values[0]
                    else:
                        icc_value = np.nan
                icc_values.append(icc_value)
            except Exception as e:
                logging.error(f"模型 {model_idx+1} 计算失败: {str(e)}")
                icc_values.append(np.nan)
        
        final_df[combo_name] = icc_values

    all_melted = pd.concat(melted_list, ignore_index=True)

    # 保存到 CSV
    all_melted.to_csv('melted_data.csv', index=False)
    
    if weights and len(weights) == len(column_names):
        total = sum(weights)
        weights = [w/total for w in weights]
        final_df['Weighted_Average'] = final_df[column_names].apply(
            lambda row: np.average(row, weights=weights), axis=1)
    
    return final_df

def main():
    args = parse_arguments()
    
    try:
        logging.info(f"正在读取数据文件: {args.input}")
        df = pd.read_csv(args.input)
        columns_df = process_data(df)
        
        logging.info("寻找有效的时间点组合...")
        valid_combinations = find_valid_combinations(columns_df, args.min_samples)
        
        if not valid_combinations:
            logging.warning("没有找到有效的时间点组合！")
            return
        
        logging.info("开始计算重测信度...")
        results = calculate_reliability(df, columns_df, valid_combinations, args.method)
        
        # logging.info(f"保存结果到 {args.output}")
        # results.to_csv(args.output, index=False)
        # logging.info("处理完成！")
        
    except Exception as e:
        logging.error(f"程序运行出错: {str(e)}", exc_info=True)

if __name__ == "__main__":
    main()
