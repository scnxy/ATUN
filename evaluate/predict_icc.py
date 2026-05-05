import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pandas as pd
import random
from torch import nn
from tqdm import tqdm
from audtorch.metrics.functional import pearsonr
import numpy as np
from models.atun import UNetWithTransformerEncoder, AttU_Net
import logging
from accelerate import Accelerator
import torch
from torch.utils.data import DataLoader,Dataset
import nibabel as nib
from monai import transforms
from nilearn import image
import lmdb
import pickle




# 新增配置参数（可以通过argparse从命令行传入）
config = {
    'use_4to1': True,  # 控制分支的核心参数
    # 'model_path_4to1': '/home/CaoJiaxiang/pths/ATUND4to1pretrain.pth',
    'model_path_4to1': '/home/CaoJiaxiang/pths/checkpoint_T1w_4to1_fold1.pth',
    'model_path_normal': '/home/CaoJiaxiang/pths/ATUND.pth',
    'output_csv_suffix': 'ICC4to1'  # 文件后缀区分输出
}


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


class UnifiedDataGenerator(Dataset):
    """统一数据加载器，根据use_4to1参数自动选择处理模式"""
    def __init__(self, env, use_4to1=False, RBA=False, i=0):
        self.use_4to1 = use_4to1
        self.RBA = RBA
        self.i = i
        
        # 加载AAL模板
        nifti_image = nib.load("../ROI_MNI_V4.nii")
        self.aaldata = np.array(nifti_image.get_fdata())
        self.affine = nifti_image.affine
        self.env = env

        # 加载LMDB键列表
        with self.env.begin(write=False) as txn:
            self.keys = [key.decode() for key, _ in txn.cursor()]

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        ID = self.keys[index]
        
        # 从LMDB加载原始数据
        with self.env.begin(write=False) as txn:
            if (raw_data := txn.get(ID.encode())) is None:
                raise ValueError(f"Subjid {ID} not found in the database")
            img_data = pickle.loads(raw_data)

        # 分支处理
        if self.use_4to1:
            img_data = downsample_4x_3d(img_data, factor=4, annotation=False)
            
        # 数据标准化
        img_data = (img_data - np.min(img_data)) / (np.max(img_data) - np.min(img_data) + 1e-8)
        
        if self.RBA:
            img_data[~(self.aaldata == self.i)] = 0

        # 转换张量
        img_data = np.expand_dims(img_data, 0)
        img_tensor = torch.from_numpy(img_data)
        
        # 统一尺寸调整
        return transforms.Resize([91,109,91])(img_tensor).float(), ID

def main_process(env, config):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    # 模型初始化（根据分支选择参数路径）
    model = UNetWithTransformerEncoder(32,8,6,512,0.1)  # 也可参数化结构参数
    # checkpoint = torch.load(checkpoint_path, map_location='cpu')

# 加载模型、优化器、调度器的参数
# self.model.load_state_dict(checkpoint['model_state_dict'])
    model_path = config['model_path_4to1'] if config['use_4to1'] else config['model_path_normal']
    model.load_state_dict(torch.load(model_path)['model_state_dict'])
    model = model.to(device).eval()

    # 数据加载（统一接口）
    dataset = UnifiedDataGenerator(env, use_4to1=config['use_4to1'])
    val_loader = DataLoader(dataset, batch_size=16, num_workers=2, pin_memory=True)

    # 预测流程
    bag_list, sample_ids = [], []
    with torch.no_grad():
        for imgs, IDs in tqdm(val_loader, desc="Predicting"):
            preds = model(imgs.to(device)).float().squeeze()
            bag_list.extend([p.cpu().numpy() for p in preds])
            sample_ids.extend(IDs)

    return pd.DataFrame(bag_list, index=sample_ids).T

# 执行入口
if __name__ == "__main__":
    lmdb_env = lmdb.open('/home/CaoJiaxiang/CHCEXIDU', readonly=True, 
                        lock=False, readahead=False, meminit=False)
    
    print("--- Start Prediction ---")
    df = main_process(lmdb_env, config)
    
    output_path = f'/home/CaoJiaxiang/Pictures/predictions_roi_BA{config["output_csv_suffix"]}.csv'
    df.to_csv(output_path, index_label="ROI")
    print(f"Saved to {output_path}")
    print("--- End Prediction ---")
