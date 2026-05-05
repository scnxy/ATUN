import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.atun import UNetWithTransformerEncoder
import numpy as np
import torch
import pandas as pd
import zlib
import pickle
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import nibabel as nib
import torch.nn.functional as F
import lmdb
import random
from torch import nn
import logging
import json
from scipy.spatial.distance import directed_hausdorff
from scipy.ndimage import distance_transform_edt, label
from scipy import ndimage
import time


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)

logging.basicConfig(
    filename='NC.log',
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
LOG = logging.getLogger()
PORCEPTION = 80
ATP = 80
MINCLS = 100

class dataGenerator(Dataset):
    def __init__(self, diagnosis, env):
        self.paths = diagnosis['subjid'].tolist()
        self.ages = diagnosis['age'].tolist()
        self.groups = diagnosis['group'].tolist()  # 新增：存储类别名称
        
        nifti_image = nib.load("/home/CaoJiaxiang/Rend/ba_for_paper/ADNI/brainmask_new.nii")
        self.maskdata = np.array(nifti_image.get_fdata())
        self.affine = None
        with env.begin(write=False) as txn:
            affine_key = "affine"
            raw_affine = txn.get(affine_key.encode())
            if raw_affine is not None:
                self.affine = pickle.loads(zlib.decompress(raw_affine))
        self.env = env

    def __len__(self):
        return len(self.ages)

    def __getitem__(self, index):
        ID, age, group = self.paths[index], self.ages[index], self.groups[index]  # 新增group
        with self.env.begin(write=False) as txn:
            ids = str(ID) + 'Flair'
            raw = txn.get(ids.encode())
            decompressed = zlib.decompress(raw)
            img_data = pickle.loads(decompressed)
            id_pet = str(ID) + 'PET'
            # print(id_pet)
            pet = txn.get(id_pet.encode())
            decompressed = zlib.decompress(pet)
            pet_data = pickle.loads(decompressed)
        
        img = torch.from_numpy(img_data)
        label = torch.FloatTensor([float(age)])
        pet_data = torch.from_numpy(pet_data)
        
        # 返回结果增加group
        sample = (img, label, ID, pet_data, self.affine, group)
        return sample

def batch_region_overlap_analysis(attention_maps, pet_data, 
                                 att_percentile=90, pet_percentile=90, 
                                 min_cluster_size=10):
    """
    批量执行区域重叠分析
    参数:
        attention_maps: 注意力图张量 [B, D, H, W]
        pet_data: PET数据张量 [B, D, H, W]
    返回:
        包含各指标的字典列表
    """
    device = attention_maps.device
    batch_size = attention_maps.shape[0]
    
    # 计算注意力阈值
    att_flat = attention_maps.flatten(start_dim=1)
    att_thresh = torch.quantile(att_flat, att_percentile/100.0, dim=1)
    M_att = (attention_maps >= att_thresh.view(-1, 1, 1, 1)).to(torch.uint8)
    
    # 计算PET阈值
    pet_flat = pet_data.flatten(start_dim=1)
    pet_thresh = torch.quantile(pet_flat, pet_percentile/100.0, dim=1)
    M_pet = (pet_data >= pet_thresh.view(-1, 1, 1, 1)).to(torch.uint8)

    if min_cluster_size > 1:
        M_att_np = M_att.cpu().numpy()
        
        # 使用向量化操作替代循环
        for i in range(batch_size):
            labeled, num_features = ndimage.label(M_att_np[i])
            
            # 优化1: 使用np.bincount快速计算各区域大小
            region_sizes = np.bincount(labeled.ravel())
            
            # 优化2: 创建区域大小查找表
            size_lut = np.zeros(num_features + 1, dtype=bool)
            size_lut[1:] = region_sizes[1:] < min_cluster_size  # 标记小区域
            
            # 优化3: 使用向量化操作直接过滤小区域
            small_regions_mask = size_lut[labeled]
            M_att_np[i][small_regions_mask] = 0
        
        M_att = torch.tensor(M_att_np, dtype=torch.uint8, device=device)
    
    # 批量计算重叠指标
    intersection = torch.sum(M_att & M_pet, dim=(1, 2, 3)).float()
    union = torch.sum(M_att | M_pet, dim=(1, 2, 3)).float()
    sum_att = torch.sum(M_att, dim=(1, 2, 3)).float()
    sum_pet = torch.sum(M_pet, dim=(1, 2, 3)).float()
    
    dice = (2.0 * intersection) / (sum_att + sum_pet + 1e-8)
    jaccard = intersection / (union + 1e-8)
    
    # 计算敏感性和特异性
    true_positives = intersection
    false_negatives = sum_pet - true_positives
    false_positives = sum_att - true_positives
    true_negatives = torch.sum((~M_pet) & (~M_att), dim=(1, 2, 3)).float()
    
    sensitivity = true_positives / (true_positives + false_negatives + 1e-8)
    specificity = true_negatives / (true_negatives + false_positives + 1e-8)
    
    results = []
    M_att_np = M_att.cpu().numpy()
    M_pet_np = M_pet.cpu().numpy()
    
    for i in range(batch_size):
        # print(i)
        results.append({
            "dice": dice[i].item(),
            "jaccard": jaccard[i].item(),
            "sensitivity": sensitivity[i].item(),
            "specificity": specificity[i].item(),
        })
    
    return results



def calculate_metrics(epoch,img,pet_data_tensor,attention_maps,subj_id, groups, metrics_results=None):

    if metrics_results is None:
        metrics_results = {}
    fused_attention = None
    total_weight = 0
    # 使用最后一个注意力图
    orig_shape = img.shape[2:]
    # for att_map in attention_maps:
    #     # att_map: [B, 1, D', H', W']
    #     up_att = F.interpolate(att_map, size=orig_shape, mode='trilinear', align_corners=False)
    #     up_att[img == 0] = 0  # 去掉背景或无效区域
    #     up_att = up_att.squeeze(1)  # [B, D, H, W]

    #     # 累加
    #     if fused_attention is None:
    #         fused_attention = up_att
    #     else:
    #         fused_attention += up_att
    for i, att_map in enumerate(attention_maps):
        # att_map: [B, 1, D', H', W']
        up_att = F.interpolate(att_map, size=orig_shape, mode='trilinear', align_corners=False)
        up_att[img == 0] = 0
        up_att = up_att.squeeze(1)  # [B, D, H, W]

        # 权重：越靠后越大
        weight = 2 ** i   # 或者 weight = 2**i, np.exp(i), etc.

        if fused_attention is None:
            fused_attention = weight * up_att
        else:
            fused_attention += weight * up_att

        total_weight += weight

    # 最后做归一化，避免数值过大
    fused_attention = fused_attention / total_weight
    # （可选）平均融合
    # fused_attention = fused_attention / len(attention_maps)

    
    # 批量计算重叠指标
    overlap_results = batch_region_overlap_analysis(
        fused_attention, pet_data_tensor,
        att_percentile=ATP,
        pet_percentile=PORCEPTION,
        min_cluster_size=MINCLS
    )
    
    # 计算空间指标并存储结果
    for j, result in enumerate(overlap_results):
        subjid = subj_id[j]
        group = groups[j]
        subjid = subjid + "_" + group
        subject_dict = metrics_results.setdefault(subjid, {})
        epoch_dict = subject_dict.setdefault(epoch, {})
        
        epoch_dict.update({
            "dice": result["dice"],
            "jaccard": result["jaccard"],
            "sensitivity": result["sensitivity"],
            "specificity": result["specificity"]
        })
    
    return metrics_results



def train_model(model, train_loader, test_loader, category_name, lr, batch_size, trial_idx, epochs=40):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    # 使用传入的学习率
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    criterion = nn.MSELoss()
    best_loss = float('inf')
    metrics_results = {}
    global_metrics = {}
    
    # 为当前试验创建独立的日志
    trial_suffix = f"trial_{trial_idx}_lr{lr}_bs{batch_size}"
    trial_log_file = f"NC_{trial_suffix}.log"
    
    # 局部 Logger 处理，避免日志混淆
    logger = logging.getLogger(trial_suffix)
    handler = logging.FileHandler(trial_log_file)
    handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

    print(f"\n>>> Starting {trial_suffix}")
    
    for epoch in range(epochs):
        # ========== 训练阶段 ==========
        epoch_global_metrics = {}
        model.train()
        epoch_loss = 0
        start_time = time.time()
        
        for img, age, _, _, _, _ in tqdm(train_loader, desc=f"Trial {trial_idx} Ep {epoch+1} Train"):
            img = img.float().to(device)
            age = age.float().to(device).view(-1)
            optimizer.zero_grad()
            pred_age, _ = model(img)
            loss = criterion(pred_age.squeeze(), age)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        
        avg_train_loss = epoch_loss / len(train_loader)
        train_time = time.time() - start_time
        epoch_global_metrics['train_loss'] = float(avg_train_loss)
        
        # ========== 测试阶段 ==========
        model.eval()
        test_loss = 0
        start_time = time.time()
        group_results = {'CN': [], 'AD': [], 'MCIc': [], 'MCInc': []}
        # 为了计算 MAE，这里简化一下存储结构
        true_ages_all = {k: [] for k in group_results.keys()}
        pred_ages_all = {k: [] for k in group_results.keys()}
        
        with torch.no_grad():
            for img, age, subj_id, pet_data, affine, groups in tqdm(test_loader, desc=f"Trial {trial_idx} Ep {epoch+1} Test"):
                img = img.float().to(device)
                pet_data_tensor = pet_data.float().squeeze().to(device)
                age = age.float().to(device).view(-1)
                
                pred_age, attention_maps = model(img)
                loss = criterion(pred_age.squeeze(), age)
                test_loss += loss.item()
                
                metrics_results = calculate_metrics(epoch+1, img, pet_data_tensor, attention_maps, subj_id, groups, metrics_results)
                
                pred_age_cpu = pred_age.cpu().numpy().flatten()
                true_age_cpu = age.cpu().numpy().flatten()
                for i in range(len(groups)):
                    g = groups[i]
                    true_ages_all[g].append(true_age_cpu[i])
                    pred_ages_all[g].append(pred_age_cpu[i])

        avg_test_loss = test_loss / len(test_loader)
        test_time = time.time() - start_time
        epoch_global_metrics['test_loss'] = float(avg_test_loss)
        
        # 计算分类 MAE
        for g in group_results.keys():
            if len(true_ages_all[g]) > 0:
                mae = np.mean(np.abs(np.array(true_ages_all[g]) - np.array(pred_ages_all[g])))
                epoch_global_metrics[g] = float(mae)
            else:
                epoch_global_metrics[g] = None

        global_metrics[epoch] = epoch_global_metrics
        
        # 保存中间指标（带试验后缀）
        with open(f"metrics_A_{trial_suffix}_epoch.json", "w") as f:
            json.dump(metrics_results, f, indent=2)
        with open(f"metrics_A_loss_{trial_suffix}.json", "w") as f:
            json.dump(global_metrics, f, indent=2)

        # 保存最佳模型
        if avg_test_loss < best_loss:
            best_loss = avg_test_loss
            torch.save(model.state_dict(), f'best_model_{trial_suffix}.pth')
            logger.info(f"Epoch {epoch+1}: New best test loss {best_loss:.6f}")

    # 移除 handler 以防下次试验重叠
    logger.removeHandler(handler)
    handler.close()
    
    return global_metrics


def stratified_age_split(df, test_size=0.2, n_bins=5):
    """保持年龄分布的划分 (修复单一成员类别的Bug)"""
    df = df.copy()
    
    # 动态调整分箱数量，确保没有只含1个样本的类别
    while n_bins > 1:
        try:
            # 使用 qcut (分位数) 保证每个 bin 里的样本数量相对均匀
            df['age_bin'] = pd.qcut(df['age'], q=n_bins, labels=False, duplicates='drop')
            
            # 检查是否有类别数量少于 2
            value_counts = df['age_bin'].value_counts()
            if (value_counts < 2).any():
                n_bins -= 1
                continue
            break
        except ValueError:
            n_bins -= 1
            
    if n_bins <= 1:
        print("警告: 样本分布过于稀疏，无法进行分层抽样，将回退为随机划分。")
        train_df, test_df = train_test_split(df, test_size=test_size, random_state=42)
    else:
        train_df, test_df = train_test_split(
            df, 
            test_size=test_size, 
            stratify=df['age_bin'],
            random_state=42
        )
        
    # 清理辅助列
    train_df = train_df.drop(columns=['age_bin'])
    test_df = test_df.drop(columns=['age_bin'])
    
    return train_df, test_df


def main():
    set_seed(2025)
    lmdb_path = '/home/CaoJiaxiang/lmdbData/LKlmdb/LK_mask'
    env = lmdb.open(lmdb_path, readonly=True, lock=False, readahead=False, meminit=False)
    
    data = pd.read_excel("/home/CaoJiaxiang/LK_ADNI_RID&age.xlsx")
    
    # 仅提取 NC 组
    NC = data[['group2:NC', 'Unnamed: 3']].dropna().rename(
        columns={'group2:NC': 'subjid', 'Unnamed: 3': 'age'}
    ).drop(index=0).reset_index(drop=True)
    NC['age'] = pd.to_numeric(NC['age'], errors='coerce')
    # 可选：剔除任何因无法转换而变成 NaN 的脏数据行
    NC = NC.dropna(subset=['age']).reset_index(drop=True)
    valid_subjids = pd.read_excel('/home/CaoJiaxiang/valid_subjids_Flair.xlsx')['subjid'].astype(str).tolist()
    NC = NC[NC['subjid'].astype(str).isin(valid_subjids)].reset_index(drop=True)
    print(NC)

    
    # 分层划分数据集
    train_df, test_df = stratified_age_split(NC)
    test_df['subjid'] = test_df['subjid'].astype(str)
    train_df['subjid'] = train_df['subjid'].astype(str)

    # 【修改点】不再对测试集使用 FIXED_IDS 过滤，保留所有测试集 NC 样本
    print(f"训练集 NC 样本数量: {len(train_df)}")
    print(f"测试集 NC 样本数量 (全部可视化): {len(test_df)}")
    
    search_space = [
        {'lr': 2e-5, 'bs': 6},
        {'lr': 1e-5, 'bs': 4},
        {'lr': 5e-5, 'bs': 8},
        {'lr': 2e-5, 'bs': 4},
        {'lr': 1e-4, 'bs': 6}
    ]
    all_trial_results = {}

    for i, params in enumerate(search_space):
        lr = params['lr']
        bs = params['bs']
        
        # 每次试验重新创建 DataLoader
        train_dataset = dataGenerator(train_df, env)
        test_dataset = dataGenerator(test_df, env)
        train_loader = DataLoader(train_dataset, batch_size=bs, shuffle=True, num_workers=0, pin_memory=True)
        test_loader = DataLoader(test_dataset, batch_size=bs, shuffle=False, num_workers=0, pin_memory=True)
        
        # 每次试验重新初始化模型
        model = UNetWithTransformerEncoder(32, 8, 6, 512, 0.1, visualization=True)
        
        # 运行训练
        trial_results = train_model(
            model=model,
            train_loader=train_loader,
            test_loader=test_loader,
            category_name='FDG',
            lr=lr,
            batch_size=bs,
            trial_idx=i+1,
            epochs=40
        )
        
        all_trial_results[f"trial_{i+1}"] = {
            "params": params,
            "best_test_loss": min([v['test_loss'] for v in trial_results.values()])
        }

    # 保存最终所有试验的总览结果
    with open("hyperparameter_search_summary_Abeta.json", "w") as f:
        json.dump(all_trial_results, f, indent=2)
    
    print("\nAll 5 trials completed. Summary saved to hyperparameter_search_summary.json")

if __name__ == "__main__":
    main()