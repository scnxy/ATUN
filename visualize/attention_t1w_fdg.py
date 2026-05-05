import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.atun import UNetWithTransformerEncoder
import numpy as np
import torch
import pandas as pd
import zlib
import pickle
import shutil
from glob import glob
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset,Dataset
from models.datasets import save_attention_to_nii
from tqdm import tqdm
import matplotlib.pyplot as plt
import nibabel as nib
from monai import transforms
import torch.nn.functional as F
from nilearn import image
import lmdb
import random
from matplotlib import cm
from torch import nn
from scipy import stats
import logging
import json
from scipy.spatial.distance import directed_hausdorff
from scipy.ndimage import distance_transform_edt
from scipy import ndimage


def set_seed(seed=42):
    random.seed(seed)                      # Python 随机模块
    np.random.seed(seed)                   # NumPy 随机模块
    torch.manual_seed(seed)                # CPU 上的 PyTorch
    torch.cuda.manual_seed(seed)           # 当前 GPU
    torch.cuda.manual_seed_all(seed)       # 所有 GPU（多卡训练时）

    # 保证 cudnn 可复现
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # 如果你用到数据加载器的多线程操作（如 num_workers > 0），也推荐加：
    os.environ["PYTHONHASHSEED"] = str(seed)

logging.basicConfig(
    filename='NC.log',  # 日志文件名
    level=logging.INFO,  # 日志级别
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',  # 日志格式
    datefmt='%Y-%m-%d %H:%M:%S'  # 日期格式
)

# 获取日志记录器
LOG = logging.getLogger()
PORCEPTION = 80
MINCLS = 100

train_HC = {'0295', '0498', '0553', '1261', '4081', '4119', '4213', '4225', '4872', '4900'}
test_HC  = {'0685', '1206', '1280', '4262', '4288', '4350', '4387'}
AD       = {'4211', '4172', '4672', '5275', '5015', '4954', '4863', '4676', '5123', '4792'}
MCIc     = {'0671', '1268', '1318', '2047', '2216'}
MCInc    = {'0106', '0112', '0200', '0225', '0546'}

FIXED_IDS = ['0295',
# '0413',
'0685',
'1261',
'1280',
'4213',
'4225',
'4262',
'4270',
# '0981',
'4081',
'4119',
'4288',
'4350',
# '4555',
'4872',
'4900',
'0553',
'0498',
# '4485',
'1206',
'4387',
'4211', #AD
'4172',
'4672',
'5275',
'5015',
'4954',
'4863',
'4676',
'5123',
'4792',
'0671', #MCI-c
'1268',
'1318',
'2047',
'2216',
'0106', #MCI-nc
'0112',
'0200',
'0225',
'0546'
]# 替换为实际需要固定的subjid
VISUALIZATION_IDS = {
    'train': [],
    'test': []
}




def get_group_name(subj_id):
    if subj_id in train_HC:
        return 'train_HC'
    elif subj_id in test_HC:
        return 'test_HC'
    elif subj_id in AD:
        return 'AD'
    elif subj_id in MCIc:
        return 'MCIc'
    elif subj_id in MCInc:
        return 'MCInc'
    else:
        return 'Unknown'

def region_overlap_analysis(attention_map, pet_data, 
                           att_percentile=90, pet_threshold=None, 
                           pet_percentile=90, min_cluster_size=10):
    """
    执行区域重叠分析，计算Dice系数和Jaccard指数
    
    参数:
        attention_map: 注意力图张量 (3D)
        pet_data: PET数据张量 (3D)
        att_percentile: 用于选择高注意力区域的百分位数 (默认90%)
        pet_threshold: PET的绝对阈值 (如果提供，则忽略pet_percentile)
        pet_percentile: PET的百分位数阈值 (默认90%)
        min_cluster_size: 最小聚类大小 (用于连通域分析)
    
    返回:
        dice: Dice系数
        jaccard: Jaccard指数
        sensitivity: 敏感性 (以PET为金标准)
        specificity: 特异性 (以PET为金标准)
        M_att: 高注意力区域二值掩码
        M_pet: 高PET沉积区域二值掩码
    """
    # 确保输入是PyTorch张量
    if not isinstance(attention_map, torch.Tensor):
        attention_map = torch.tensor(attention_map, dtype=torch.float32)
    if not isinstance(pet_data, torch.Tensor):
        pet_data = torch.tensor(pet_data, dtype=torch.float32)
    
    # 1. 创建高注意力区域二值掩码
    att_thresh = torch.quantile(attention_map.flatten(), att_percentile/100.0)
    M_att = (attention_map >= att_thresh).to(torch.uint8)
    
    # 可选：使用连通域分析去除小聚类
    if min_cluster_size > 1:
        M_att_np = M_att.cpu().numpy()
        labeled, num_features = ndimage.label(M_att_np)
        
        for i in range(1, num_features + 1):
            if np.sum(labeled == i) < min_cluster_size:
                M_att_np[labeled == i] = 0
        
        M_att = torch.tensor(M_att_np, dtype=torch.uint8)
    
    # 2. 创建高PET沉积区域二值掩码
    if pet_threshold is not None:
        M_pet = (pet_data >= pet_threshold).to(torch.uint8)
    else:
        pet_thresh = torch.quantile(pet_data.flatten(), pet_percentile/100.0)
        M_pet = (pet_data >= pet_thresh).to(torch.uint8)
    
    # 3. 计算重叠指标
    intersection = torch.sum(M_att & M_pet).float()
    union = torch.sum(M_att | M_pet).float()
    
    # 避免除以零
    dice = (2.0 * intersection) / (torch.sum(M_att) + torch.sum(M_pet) + 1e-8)
    jaccard = intersection / (union + 1e-8)
    
    # 4. 计算敏感性和特异性 (以PET为金标准)
    true_positives = intersection
    false_negatives = torch.sum(M_pet) - true_positives
    false_positives = torch.sum(M_att) - true_positives
    true_negatives = torch.sum(~M_pet & ~M_att)
    
    sensitivity = true_positives / (true_positives + false_negatives + 1e-8)
    specificity = true_negatives / (true_negatives + false_positives + 1e-8)
    
    return dice.item(), jaccard.item(), sensitivity.item(), specificity.item(), M_att, M_pet


def distance_based_metrics(M_att, M_pet, voxel_size=(1.0, 1.0, 1.0)):
    """
    计算基于距离的空间一致性指标
    
    参数:
        M_att: 高注意力区域二值掩码 (3D)
        M_pet: 高PET沉积区域二值掩码 (3D)
        voxel_size: 体素尺寸 (mm) (x, y, z)
    
    返回:
        centroid_distance: 质心间欧氏距离 (mm)
        hausdorff_distance: Hausdorff距离 (mm)
        avg_surface_distance: 平均表面距离 (mm)
    """
    # 确保输入是PyTorch张量
    if not isinstance(M_att, torch.Tensor):
        M_att = torch.tensor(M_att, dtype=torch.uint8)
    if not isinstance(M_pet, torch.Tensor):
        M_pet = torch.tensor(M_pet, dtype=torch.uint8)
    
    # 转换为NumPy数组进行空间计算
    M_att_np = M_att.cpu().numpy()
    M_pet_np = M_pet.cpu().numpy()
    
    # 1. 计算质心间距离
    def calculate_centroid(mask):
        indices = np.argwhere(mask)
        if len(indices) == 0:
            return None
        centroid = np.mean(indices, axis=0)
        return centroid
    
    centroid_att = calculate_centroid(M_att_np)
    centroid_pet = calculate_centroid(M_pet_np)
    
    if centroid_att is None or centroid_pet is None:
        centroid_distance = float('nan')
    else:
        # 转换为物理距离 (考虑体素尺寸)
        scaled_diff = (centroid_att - centroid_pet) * np.array(voxel_size)
        centroid_distance = np.linalg.norm(scaled_diff)
    
    # 2. 计算Hausdorff距离
    def get_coordinates(mask, voxel_size):
        coords = np.argwhere(mask)
        if len(coords) == 0:
            return None
        # 转换为物理坐标
        physical_coords = coords * np.array(voxel_size)
        return physical_coords
    
    coords_att = get_coordinates(M_att_np, voxel_size)
    coords_pet = get_coordinates(M_pet_np, voxel_size)
    
    if coords_att is None or coords_pet is None:
        hausdorff_distance = float('nan')
    else:
        # Hausdorff距离是双向最大最小距离
        hd1 = directed_hausdorff(coords_att, coords_pet)[0]
        hd2 = directed_hausdorff(coords_pet, coords_att)[0]
        hausdorff_distance = max(hd1, hd2)
    
    # 3. 计算平均表面距离
    def calculate_avg_surface_distance(mask1, mask2, voxel_size):
        # 计算mask2的距离变换 (到mask2表面的距离)
        dist_transform = distance_transform_edt(~mask2, sampling=voxel_size)
        
        # 获取mask1的表面点
        surface_mask1 = find_surface_points(mask1)
        
        # 计算表面点到mask2的平均距离
        surface_distances = dist_transform[surface_mask1]
        return np.mean(surface_distances) if len(surface_distances) > 0 else float('nan')
    
    def find_surface_points(mask):
        # 使用卷积找到边界点
        from scipy.ndimage import convolve
        kernel = np.ones((3, 3, 3))
        conv = convolve(mask.astype(float), kernel, mode='constant', cval=0.0)
        surface = (conv > 0) & (conv < 27) & mask
        return surface
    
    # 计算双向平均表面距离
    asd1 = calculate_avg_surface_distance(M_att_np, M_pet_np, voxel_size)
    asd2 = calculate_avg_surface_distance(M_pet_np, M_att_np, voxel_size)
    avg_surface_distance = (asd1 + asd2) / 2
    
    return centroid_distance, hausdorff_distance, avg_surface_distance


def downsample_4x_3d(img, factor=4,annotation=False):
    # 获取原始图像的维度
    
    depth, height, width = img.shape

    # 计算新的深度、高度和宽度，使其可以整除 factor
    new_depth = depth // factor * factor
    new_height = height // factor * factor
    new_width = width // factor * factor

    # 裁剪图像以确保每个维度都能被 factor 整除
    img = img[:new_depth, :new_height, :new_width]
    if annotation == True:
        print(f'---------测试代码: 裁剪图像后{img.shape}')

    # 对每 4 层、4 行、4 列进行池化
    # 对深度进行压缩
    img = img.reshape(new_depth // factor, factor, new_height, new_width)  # 重新排列为 (depth//factor, factor, height, width)
    img = img.mean(axis=1)  # 对深度轴进行池化，计算每 4 层的平均
    if annotation == True:
        print(f'---------测试代码: 深度轴进行压缩后{img.shape}')

    # # 对高度进行压缩
    # img = img.reshape(new_depth // factor, new_height // factor, factor, new_width)  # 重新排列为 (depth, height//factor, factor, width)
    # img = img.mean(axis=2)  # 对高度轴进行池化，计算每 4 行的平均
    # if annotation == True:
    #     print(f'---------测试代码: 高度轴进行压缩后{img.shape}')

    # # 对宽度进行压缩
    # img = img.reshape(new_depth // factor, new_height // factor, new_width // factor, factor)  # 重新排列为 (depth, height, width//factor, factor)
    # img = img.mean(axis=3)  # 对宽度轴进行池化，计算每 4 列的平均
    # if annotation == True:
    #     print(f'---------测试代码: 宽度轴进行压缩后{img.shape}')

    return img

class dataGenerator(Dataset):

    def __init__(self,dignosis,env,RBA=False,i=0,to1=False):
        self.paths = dignosis['subjid'].tolist()
        self.ages = dignosis['age'].tolist()
        self.RBA = RBA
        self.i = i
        nifti_image = nib.load("/home/CaoJiaxiang/Rend/ba_for_paper/ADNI/brainmask_new.nii")
        self.maskdata = np.array(nifti_image.get_fdata())
        self.affine = None
        with env.begin(write=False) as txn:
            # 获取 AAL 仿射矩阵
            affine_key = "affine"
            raw_affine = txn.get(affine_key.encode())

            if raw_affine is not None:
                self.affine = pickle.loads(zlib.decompress(raw_affine))
                print("affine matrix:\n", self.affine)
            else:
                print("affine 不存在于数据库中")
        self.env = env
        self.to1 = to1



    def __len__(self):  # 返回整个数据集的大小
        return len(self.ages)

    def __getitem__(self, index):  # 根据索引index返回dataset[index]
#         id, age,sex = self.data.iloc[index] sex改动
        ID, age = self.paths[index], self.ages[index]

        with self.env.begin(write=False) as txn:
            # 根据 subjid 获取数据
            ids = str(ID)+'T1'
            raw = txn.get(ids.encode()) #PET
            decompressed = zlib.decompress(raw)
            img_data = pickle.loads(decompressed)
            # img_data = np.frombuffer(raw, dtype=np.float32).reshape((91, 109, 91))
            
            id_pet = str(ID)+'FDG'
            pet = txn.get(id_pet.encode())
            decompressed = zlib.decompress(pet)
            pet_data = pickle.loads(decompressed)
            # pet_data = np.frombuffer(pet, dtype=np.float32).reshape((91, 109, 91))
            # print(pet_data)
            # print('=======================================================')


        if self.to1:
            img_data = downsample_4x_3d(img_data, factor=4,annotation=False)

        # data_min = np.min(img_data)
        # data_max = np.max(img_data)
        # img_data = (img_data - data_min) / (data_max - data_min)

        # pet_min = np.min(pet_data)
        # pet_max = np.max(pet_data)
        # pet_data = (pet_data - pet_min) / (pet_max - pet_min)
        
        if self.RBA:
            img_data[~(self.aaldata == self.i)] = 0

        # img_data = np.expand_dims(img_data, 0)
        # pet_data = np.expand_dims(pet_data, 0)
        img = torch.from_numpy(img_data)
        # pet = torch.from_numpy(pet_data)
        label = torch.FloatTensor([float(age)])
        sample = img, label,ID,pet_data,self.affine

        return sample

def visualize_3d_heatmap(raw_img, heatmap, affine, save_path):
    """
    生成3个正交视图的可视化
    """
    # 规范化处理
    heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())
    raw_img = (raw_img - raw_img.min()) / (raw_img.max() - raw_img.min())

    # 维度校验
    assert raw_img.ndim == 3, f"预期3D输入，实际维度为{raw_img.shape}"
    assert heatmap.ndim == 3, f"预期3D热力图，实际维度为{heatmap.shape}"

    # 获取中位切片
    slice_sag = raw_img.shape[0]//2  # 矢状面
    slice_cor = raw_img.shape[1]//2  # 冠状面
    slice_axi = raw_img.shape[2]//2  # 横断面

    # 创建figure
    fig, axes = plt.subplots(1, 3, figsize=(18,6))


    print(f">>> Debug维度: raw_img.shape={raw_img.shape}, heatmap.shape={heatmap.shape}") 

    # 修正三视图切片逻辑



    titles = ['Sagittal', 'Coronal', 'Axial']
    cmap = cm.jet  # 使用高对比度颜色映射

    planes = [
        # （视图名称，切片轴，是否需要转置，旋转参数）
        ('sagittal', 0, True, (0,1)),   # 矢状面：通常需要水平翻转并旋转90°
        ('coronal', 1, True, (0,1)),   # 冠状面：只需旋转90°
        ('axial', 2, True, (0,1))      # 横断面：标准视图
    ]
    for ax, plane, title in zip(axes, planes, titles):
        name, axis, need_transpose, rot_axes = plane
        center_idx = raw_img.shape[axis] // 2
        img_slice = np.take(raw_img, center_idx, axis=axis)
        hm_slice = np.take(heatmap, center_idx, axis=axis)
    
        # 视图变换（可选，比如转置或旋转）
        if need_transpose:
            img_slice = img_slice.T
            hm_slice = hm_slice.T
    
        # 显示融合图像
        ax.imshow(img_slice, cmap='gray')
        im = ax.imshow(hm_slice, cmap=cmap, alpha=0.3)
        ax.set_title(f'{title} View', fontsize=12)
        ax.axis('off')


    # 添加颜色条
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.5)
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close()


def prepare_fixed_samples(dataset, split_type):
    """准备固定ID的样本索引"""
    indices = []
    for idx in range(len(dataset)):
        subjid = dataset.paths[idx]  # 假设dataset包含paths属性
        if subjid in FIXED_IDS:
            indices.append(idx)
            print(f"Found {subjid} in {split_type} set")
    return indices


# 新增函数：年龄分层划分
def stratified_age_split(df, test_size=0.2, n_bins=5):
    """保持年龄分布的划分"""
    # 创建年龄分箱
    df = df.copy()
    df['age_bin'] = pd.cut(df['age'], bins=n_bins, labels=False)
    
    # 分层划分
    train_df, test_df = train_test_split(
        df, 
        test_size=test_size, 
        stratify=df['age_bin'],
        random_state=42
    )
    return train_df, test_df



def generate_fixed_visualization(loader, model, env, category_name, split_type, epoch=0,corr_results=None,aal=None,calculate="mask",metrics_results=None):
    """新版可视化生成函数"""
    model.eval()
    device = next(model.parameters()).device
    
    # 创建基础目录
    
    if metrics_results is None:
        metrics_results = {}
    

    for idx in range(len(loader.dataset)):
        subjid = loader.dataset.paths[idx]
        if subjid not in FIXED_IDS:
            continue
        name = get_group_name(subjid)
        base_dir = f'./CAM_results/{category_name}/{split_type}/{name}/'
        os.makedirs(base_dir, exist_ok=True)    
        # 创建ID专属目录
        id_dir = os.path.join(base_dir, subjid)
        os.makedirs(id_dir, exist_ok=True)

        if epoch == 0:
            group_map = {
                'AD': 'group1',
                'train_HC': 'group2',
                'test_HC': 'group2',
                'MCIc': 'group3',
                'MCInc': 'group4'
            }

            group_name = group_map.get(name)
            if group_name is None:
                raise ValueError(f'未知的组名: {name}')

            # 待查找的源目录
            source_dirs = [f'/home/CaoJiaxiang/LKdata/LKdata/{group_name}_FDGSUVr', f'/home/CaoJiaxiang/LKdata/LKdata/{group_name}_T1proc']
            print('---------------------------------------------')
            print(group_name,subjid)
            for src_dir in source_dirs:
                if not os.path.isdir(src_dir):
                    continue  # 忽略不存在的目录

                # 查找符合条件的文件：以 'r' 开头，包含 subjid
                pattern = os.path.join(src_dir, f'r*{subjid}*')
                matched_files = glob(pattern)
                print(matched_files)
                # 复制到目标目录
                for file_path in matched_files:
                    shutil.copy(file_path, id_dir)
                    print(f'已复制: {file_path} -> {id_dir}')
        
        # 获取样本数据
        sample = loader.dataset[idx]
        img, age, subj_id, pet_data, affine = sample
        img = img.unsqueeze(0).float().to(device)
        
        # 生成attention map
        with torch.no_grad():
            _, attention_maps = model(img)
        attention_map = None
        fused_attention = None
        # 上采样处理
        orig_shape = img.shape[2:]
        orig_img = img.squeeze().cpu().numpy()
        
        for att_map in attention_maps:
            # att_map: [B, 1, D', H', W']
            up_att = F.interpolate(att_map, size=orig_shape, mode='trilinear', align_corners=False)
            up_att[img == 0] = 0  # 去掉背景或无效区域
            up_att = up_att.squeeze(1)  # [B, D, H, W]

            # 累加
            if fused_attention is None:
                fused_attention = up_att
            else:
                fused_attention += up_att

        # （可选）平均融合
        attention_map = fused_attention / len(attention_maps)
        save_path = os.path.join(id_dir, f"epoch_{epoch}_att.png")

        if calculate == "mask":
            att_flat = attention_map.flatten()
            pet_flat = pet_data.flatten()
            ori_flat = orig_img.flatten()
    
    
            mode_value = stats.mode(ori_flat, keepdims=False).mode
            print(f'众数:{mode_value}')
            attention_map[orig_img == mode_value] = 0
            output_nii_path = os.path.join(id_dir, f"epoch_{epoch}_{map_idx}.nii")
            save_attention_to_nii(attention_map, "/home/CaoJiaxiang/Rend/ba_for_paper/ADNI/brainmask_new.nii", output_nii_path, input_affine=affine)
            valid_mask = ori_flat != mode_value

            
    
            
            att_valid = att_flat[valid_mask]
            pet_valid = pet_flat[valid_mask]
            print(f"Step 1 - After removing background (== mode): {len(att_valid)} voxels")
            # 去除 NaN 的位置
            non_nan_mask = ~np.isnan(pet_valid)
    
            # 同时应用到 att_valid 和 pet_valid 上
            att_valid = att_valid[non_nan_mask]
            pet_valid = pet_valid[non_nan_mask]
            print(f"Step 2 - After removing NaN in PET: {len(att_valid)} voxels")
            # 新增：筛选 attention > 0.4 的位置
            # att_thresh_mask = pet_valid > 0.8
            # att_valid = att_valid[att_thresh_mask]
            # pet_valid = pet_valid[att_thresh_mask]
            # print(f"Step 3 - After filtering attention > 0.4: {len(att_valid)} voxels")
    
            nan_count = np.isnan(pet_valid).sum()
    
    
            corr_coef = 0
            # 如果有效值数量足够，才计算相关系数
            if len(att_valid) > 1 and np.std(att_valid) > 0 and np.std(pet_valid) > 0:
                corr_matrix = np.corrcoef(att_valid, pet_valid)
                corr_coef = corr_matrix[0, 1]
            else:
                print('相关系数直接为nan')
                corr_coef = np.nan  # 无法计算时设为nan
            # 更新结果字典
            if corr_results is not None:
                corr_results.setdefault(subjid, {})[f"epoch_{epoch}_{map_idx}"] = corr_coef
        elif calculate == "aal":
            att_flat = attention_map.flatten()
            pet_flat = pet_data.flatten()
            ori_flat = orig_img.flatten()
            aal_flat = aal.flatten()  # AAL 分区标签
        
            mode_value = stats.mode(ori_flat, keepdims=False).mode
            print(f'众数: {mode_value}')
        
            # 将脑外区域设为 0
            attention_map[orig_img == mode_value] = 0
            output_nii_path = os.path.join(id_dir, f"epoch_{epoch}_{map_idx}.nii")
            save_attention_to_nii(attention_map, "/home/CaoJiaxiang/Rend/ba_for_paper/ADNI/brainmask_new.nii", output_nii_path,input_affine=affine)
        
            # 构建有效掩码
            valid_mask = (ori_flat != mode_value) & (~np.isnan(pet_flat)) & (~np.isnan(att_flat))
        
            att_flat = att_flat[valid_mask]
            pet_flat = pet_flat[valid_mask]
            aal_flat = aal_flat[valid_mask]
        
            att_stats = []
            pet_stats = []
        
            for region_id in np.unique(aal_flat):
                if region_id == 0:
                    continue  # 0 通常为背景
        
                region_mask = aal_flat == region_id
                att_region = att_flat[region_mask]
                pet_region = pet_flat[region_mask]
        
                # 如果区域体素太少或全为nan则跳过
                if len(att_region) < 5:
                    continue
        
                # 你可以选择使用均值、方差或其他统计特征，这里用的是均值
                att_mean = np.mean(att_region)
                pet_mean = np.mean(pet_region)
        
                att_stats.append(att_mean)
                pet_stats.append(pet_mean)
        
            att_stats = np.array(att_stats)
            pet_stats = np.array(pet_stats)
        
            # 计算统计特征的相关系数
            if len(att_stats) > 1 and np.std(att_stats) > 0 and np.std(pet_stats) > 0:
                corr_coef = np.corrcoef(att_stats, pet_stats)[0, 1]
            else:
                print("统计向量无效，相关系数为 NaN")
                corr_coef = np.nan
        
            # 存储结果
            # if corr_results is not None:
            #     corr_results.setdefault(subjid, {})[f"epoch_{epoch}_{map_idx}"] = corr_coef
        elif calculate == "overlap":
            # print(attention_map.shape)
            # print(pet_data.shape)
            # attention_map[orig_img == 0] = 0
            attention_map = attention_map.squeeze()
            dice, jaccard, sens, spec, M_att, M_pet = region_overlap_analysis(attention_map, pet_data, att_percentile=PORCEPTION, pet_threshold=None, pet_percentile=PORCEPTION, min_cluster_size=MINCLS)
            # centroid_dist, hausdorff_dist, avg_surf_dist = distance_based_metrics(M_att, M_pet, voxel_size=(1.0, 1.0, 1.0))

            subject_dict = metrics_results.setdefault(subjid, {})
            epoch_dict = subject_dict.setdefault(epoch, {})
            # map_dict = epoch_dict.setdefault(map_idx, {})
            
            # 保存所有指标
            # map_dict.update({
            #     "dice": dice,
            #     "jaccard": jaccard,
            #     "sensitivity": sens,
            #     "specificity": spec,
            #     # "centroid_distance": centroid_dist,
            #     # "hausdorff_distance": hausdorff_dist,
            #     # "avg_surface_distance": avg_surf_dist
            # })
            print(f"[Subject {subjid}, Epoch {epoch}]")
            print(f"Dice系数: {dice:.4f}")
            print(f"Jaccard指数: {jaccard:.4f}")
            print(f"敏感性: {sens:.4f}")
            print(f"特异性: {spec:.4f}")
            if dice > 0.45:
                output_nii_path = os.path.join(id_dir, f"epoch_{epoch}_.nii")
                save_attention_to_nii(attention_map.cpu().numpy()*M_att.cpu().numpy(), "/home/CaoJiaxiang/Rend/ba_for_paper/ADNI/brainmask_new.nii", output_nii_path,input_affine=affine)


                
    return corr_results,metrics_results


def train_with_visualization(model, train_loader, test_loader, env, category_name, epochs=50,calculate="mask"):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # optimizer = torch.optim.Adam(model.parameters(), lr=5e-4) # 当前最好5e-4
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=1e-2)
    criterion = nn.MSELoss()
    best_loss = float('inf')
    corr_results = {}
    metrics_results = {}
    aal_data = None
    with env.begin(write=False) as txn:
        # 根据 subjid 获取数据
        ids = 'AAL'
        raw = txn.get(ids.encode()) 
        decompressed = zlib.decompress(raw)
        aal_data = pickle.loads(decompressed)
    
    print("\n=== Generating Initial Visualizations ===")
    unique_vals = np.unique(aal_data)
    print('AAL中的可用值为：')
    print(unique_vals)
    
    corr_results,metrics_results = generate_fixed_visualization(train_loader, model, env, category_name, 'train', epoch=0,corr_results=corr_results,aal=aal_data,calculate=calculate,metrics_results=metrics_results)
    corr_results,metrics_results = generate_fixed_visualization(test_loader, model, env, category_name, 'test', epoch=0,corr_results=corr_results,aal=aal_data,calculate=calculate,metrics_results=metrics_results)
    save_correlation_csv(corr_results, category_name)
    
    for epoch in range(epochs):
        # 训练阶段
        model.train()
        epoch_loss = 0
        for img, age, _, _, _ in tqdm(train_loader, desc=f"Epoch {epoch+1} Training"):
            img = img.float().to(device)
            age = age.float().to(device)
            
            optimizer.zero_grad()
            
            pred_age, _ = model(img)
            loss = criterion(pred_age.squeeze(), age)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
        
        avg_loss = epoch_loss / len(train_loader)
        print(f"Epoch {epoch+1} Train Loss: {avg_loss:.4f}")
        
        # 验证阶段
        model.eval()
        test_loss = 0
        with torch.no_grad():
            for img, age, ids, _, _ in test_loader:
                img = img.float().to(device)
                age = age.float().to(device)
                
                pred_age, _ = model(img)
                loss = criterion(pred_age.squeeze(), age)
                test_loss += loss.item()
        
        avg_test_loss = test_loss / len(test_loader)
        print(f"Epoch {epoch+1} Test Loss: {avg_test_loss:.4f}")
        LOG.info(f"Epoch {epoch+1} Train Loss: {avg_loss:.4f}  Test Loss: {avg_test_loss:.4f}")
        # 训练集可视化
        corr_results,metrics_results = generate_fixed_visualization(train_loader, model, env, category_name, 'train', epoch+1, corr_results,aal=aal_data,calculate=calculate,metrics_results=metrics_results)

        corr_results,metrics_results = generate_fixed_visualization(test_loader, model, env, category_name, 'test', epoch+1, corr_results,aal=aal_data,calculate=calculate,metrics_results=metrics_results)
        # save_correlation_csv(corr_results, category_name)
        
        
    #     # 保存最佳模型
    #     if avg_test_loss < best_loss:
    #         best_loss = avg_test_loss
    #         torch.save(model.state_dict(), f'best_model_{category_name}.pth')
    # with open(f"metrics_{PORCEPTION}_{MINCLS}.json", "w") as f:
    #         json.dump(metrics_results, f, indent=2)

def save_correlation_csv(results, name):
    """将相关系数结果保存为CSV文件"""
    df = pd.DataFrame.from_dict(results, orient='index')
    df.sort_index(inplace=True)


    df.to_csv(f'correlation_{name}.csv', float_format='%.4f')
    print(f"Updated correlation results saved to correlation_{name}.csv")

    
    # 将 index（subjid）变为显式的一列
    df['subjid'] = df.index
    
    # 提取所有 map_idx
    map_idx_set = set()
    for col in df.columns:
        if col.startswith('epoch_'):
            parts = col.split('_')
            if len(parts) == 3:
                map_idx_set.add(parts[2])  # 获取 map_idx 部分
    
    # 为每个 map_idx 保存一个独立的 CSV 文件
    for map_idx in sorted(map_idx_set):
        # 找出所有该 map_idx 对应的列
        cols_for_map = [col for col in df.columns if col.endswith(f"_{map_idx}")]
        
        # 添加 subjid 列
        df_map = df[['subjid'] + cols_for_map]
    
        # 可选：重命名列名，只保留 epoch 编号
        new_columns = [col.split('_')[1] if col.startswith('epoch_') else col for col in df_map.columns]
        df_map.columns = new_columns
    
        # 保存为 CSV
        df_map.to_csv(f"correlation_{name}_map{map_idx}.csv", index=False, float_format='%.4f')
        print(f"Saved correlation_{name}_map{map_idx}.csv with shape {df_map.shape}")

# 主流程调整
def main():
    # 数据准备
    set_seed(2025)
    lmdb_path = '/home/CaoJiaxiang/lmdbData/LKlmdb/LK_mask'
    env = lmdb.open(lmdb_path, readonly=True, lock=False, readahead=False, meminit=False)
    
    data = pd.read_excel("/home/CaoJiaxiang/LK_ADNI_RID&age.xlsx")
    NC = data[['group2:NC', 'Unnamed: 3']].dropna().rename(
        columns={'group2:NC': 'subjid', 'Unnamed: 3': 'age'}
    ).drop(index=0).reset_index(drop=True)
    AD = data[['group1:AD', 'Unnamed: 1']].dropna().rename(columns={'group1:AD': 'subjid', 'Unnamed: 1': 'age'}).drop(index=0).reset_index(drop=True).iloc[:-1,:]
    MCIc = data[['group3:MCI-c', 'Unnamed: 5']].dropna().rename(columns={'group3:MCI-c': 'subjid', 'Unnamed: 5': 'age'}).drop(index=0).reset_index(drop=True)
    MCInc = data[['group4:MCI-nc', 'Unnamed: 7']].dropna().rename(columns={'group4:MCI-nc': 'subjid', 'Unnamed: 7': 'age'}).drop(index=0).reset_index(drop=True)

    # valid_subjids = pd.read_excel("/home/CaoJiaxiang/valid_subjids.xlsx")['subjid'].astype(str).tolist()
    valid_subjids = pd.read_excel('/home/CaoJiaxiang/valid_subjids_FDG.xlsx')['subjid'].astype(str).tolist()
    # 筛选：只保留在 valid_subjids 中的项
    NC = NC[NC['subjid'].astype(str).isin(valid_subjids)].reset_index(drop=True)
    AD = AD[AD['subjid'].astype(str).isin(valid_subjids)].reset_index(drop=True)
    MCIc = MCIc[MCIc['subjid'].astype(str).isin(valid_subjids)].reset_index(drop=True)
    MCInc = MCInc[MCInc['subjid'].astype(str).isin(valid_subjids)].reset_index(drop=True)

    
    # 分层划分数据集
    train_df, test_df = stratified_age_split(NC)

    test_df = pd.concat([test_df, AD, MCIc, MCInc], ignore_index=True)
    # 确保 subjid 是字符串类型
    test_df['subjid'] = test_df['subjid'].astype(str)

    # 仅保留 FIXED_IDS 中的 subjid
    test_df = test_df[test_df['subjid'].isin(FIXED_IDS)].reset_index(drop=True)
    print("保留的测试样本数量:", len(test_df))
    print("未匹配的FIXED_IDS:", set(FIXED_IDS) - set(test_df['subjid']))

 
    
    # 创建DataLoader
    train_dataset = dataGenerator(train_df, env, False)
    test_dataset = dataGenerator(test_df, env, False)
    
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)
    
    # 初始化模型
    model = UNetWithTransformerEncoder(32, 8, 6, 512, 0.1, visualization=True)
    # print('加载模型权重...')
    # checkpoint = torch.load("/home/CaoJiaxiang/Rend/ba_for_paper/checkpoint_T1w.pth", map_location="cpu")
    # model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(torch.device("cuda:0" if torch.cuda.is_available() else "cpu"))

    global VISUALIZATION_IDS
    VISUALIZATION_IDS['train'] = prepare_fixed_samples(train_dataset, 'train')
    VISUALIZATION_IDS['test'] = prepare_fixed_samples(test_dataset, 'test')

    # 开始训练
    train_with_visualization(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        env=env,
        category_name='FDG',
        epochs=40,
        calculate="overlap"
    )
# 80 30 5e-4 epoch100
if __name__ == "__main__":
    main()

# 这个代码速度比较慢，因为有大量的保存可视化的操作，现在我希望关闭保存操作，只进行训练，并给出每个epoch下的metric.json文件，同时不限制ID，对所有测试集样本的各个指标进行保存