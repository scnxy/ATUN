import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from collections import defaultdict
import copy

import nibabel as nib
from matplotlib import cm
from scipy.ndimage import zoom
import pandas as pd
import random
from torch import nn
import torch.nn.functional as F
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
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, confusion_matrix, accuracy_score, classification_report
from collections import Counter
from sklearn.utils.class_weight import compute_class_weight
from sklearn.preprocessing import StandardScaler
from torch.utils.data import WeightedRandomSampler, Subset
from datetime import datetime


# from torch.utils.data import Subset


def compute_pos_weight(train_loader,accelerator,logger):
    total_counts = None
    for batch in train_loader:
        labels = batch['label'] if isinstance(batch, dict) else batch[2]  # 根据你的 dataset 格式适配
        labels = labels.cpu().numpy().astype(int)
        if total_counts is None:
            total_counts = labels.sum()
        else:
            total_counts += labels.sum()

    num_samples = len(train_loader.dataset)
    neg_counts = num_samples - total_counts
    pos_weight = neg_counts / total_counts
    print(f"neg_counts:{neg_counts} | total_counts:{total_counts}")
    if accelerator.is_local_main_process:
        logger.info(f"neg_counts:{neg_counts} | total_counts:{total_counts} | num_samples:{num_samples}")
    return torch.FloatTensor([pos_weight])
    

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




class HyperParameters:
    def __init__(self):
        # 系统参数
        self.SEED = 42
        self.NUM_WORKERS = 0
        size_config = {
            'tiny':   {'ch_factor': 0.25, 'heads': 4, 'layers': 2, 'hid_ratio': 0.5},
            'small':  {'ch_factor': 0.5,  'heads': 6, 'layers': 3, 'hid_ratio': 0.75},
            'base':   {'ch_factor': 1.0,  'heads': 8, 'layers': 6, 'hid_ratio': 1.0},
            'large':  {'ch_factor': 2.0,  'heads': 12,'layers': 8, 'hid_ratio': 1.5},
            'xlarge': {'ch_factor': 4.0,  'heads': 16,'layers': 12,'hid_ratio': 2.0}
        }
        
        # 数据处理参数
        self.IMAGE_SHAPE = (91, 91, 109)
        self.RBA = False
        self.SPLIT_RATIO = 0.2
        
        # 模型架构参数
        self.UNET_CHANNELS = 32
        self.TRANSFORMER_HEADS = 8
        self.TRANSFORMER_LAYERS = 6
        self.EMBED_DIM = 512
        self.DROPOUT = 0.1
        self.MODEL = size_config['tiny']
        
        # 训练参数
        self.EPOCHS = 200
        self.PATIENCE = 30
        self.BATCH_SIZE = 8
        self.to1=True
        self.pths = "/home/CaoJiaxiang/pths/ATUND4to1pretrain.pth"
        self.OPTIMIZER = {
            'lr': 1e-3,
            'weight_decay': 1e-2,
            'betas': (0.9, 0.999)
        }
        self.SCHEDULER = {
            'max_lr': 1e-4,
            'div_factor': 20,
            'final_div_factor': 10
        }
        
        # 损失函数参数
        self.FOCAL_LOSS = {
            'alpha': 0.75,
            'gamma': 2.0
        }
        self.ROBUST_LOSS = {
            'T_init': 0.8,
            'balance_weight': 0.2,
            'ce_focal_ratio': 0.7
        }
        # self.MODEL = {
        #     'adjusted': 256,
        #     'hidden': 64
        # }
        self.ACCELERATOR_CONFIG = {
            'gradient_accumulation_steps': 1,
            'mixed_precision': 'fp16',  # 可选 'no'/'fp16'/'bf16'
            'log_with': 'tensorboard',
            'project_dir': 'accelerate_logs'
        }
        # 新增日志配置
        self.LOG_CONFIG = {
            'log_dir': './training_logs',
            'log_level': 'INFO',
            'max_bytes': 10 * 1024 * 1024,  # 10MB
            'backup_count': 3,
            'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            'datefmt': '%Y-%m-%d %H:%M:%S'
        }

    def save(self, path):
        """ 保存到JSON文件 """
        import json
        with open(path, 'w') as f:
            json.dump(self.__dict__, f, indent=2)

    def load(self, path):
        """ 从JSON加载 """
        import json
        with open(path) as f:
            params = json.load(f)
            self.__dict__.update(params)


def setup_logging(log_config, experiment_name=None):
    """初始化多进程安全日志系统"""
    log_dir = log_config['log_dir']
    os.makedirs(log_dir, exist_ok=True)
    
    # 生成带时间戳的日志文件名
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_name = f"{experiment_name}_{timestamp}.log" if experiment_name else f"train_{timestamp}.log"
    log_path = os.path.join(log_dir, log_name)
    
    # 主日志记录器
    logger = logging.getLogger()
    logger.setLevel(log_config['log_level'])
    
    # 清除现有handler防止重复
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    # 文件handler（带日志轮转）
    file_handler = logging.handlers.RotatingFileHandler(
        log_path,
        maxBytes=log_config['max_bytes'],
        backupCount=log_config['backup_count'],
        encoding='utf-8'
    )
    
    # 控制台handler（仅主进程）
    console_handler = logging.StreamHandler()
    
    # 格式化
    formatter = logging.Formatter(
        fmt=log_config['format'],
        datefmt=log_config['datefmt']
    )
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    # 添加handler
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger


def set_all_seeds(seed=42):
    
    # Python随机种子
    random.seed(seed)
    
    # NumPy随机种子
    np.random.seed(seed)
    
    # PyTorch随机种子（CPU和CUDA）
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # 确保CuDNN的确定性行为（可能影响性能）
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # 环境变量设置
    os.environ['PYTHONHASHSEED'] = str(seed)


def print_class_distribution(y_train, y_test, class_names=None,accelerator=None,logger=None):
    """ 改进版高精度分布统计 """
    # 自动处理张量转换
    y_train = y_train.cpu().numpy().astype(int) if torch.is_tensor(y_train) else np.array(y_train)
    y_test = y_test.cpu().numpy().astype(int) if torch.is_tensor(y_test) else np.array(y_test)
    
    # 动态确定最大类别
    max_class = max(np.max(y_train), np.max(y_test)) if len(y_test) > 0 else np.max(y_train)
    
    # 自动生成类别标签（如果没有提供）
    if class_names is None:
        class_names = [f'Class {i}' for i in range(max_class+1)]
    elif len(class_names) < max_class+1:  # 补全缺失的类别名
        class_names += [f'Class {i}' for i in range(len(class_names), max_class+1)]
    
    # 高精度统计（处理可能跳空的类别）
    train_counts = np.bincount(y_train, minlength=max_class+1)
    test_counts = np.bincount(y_test, minlength=max_class+1)
    
    total_train = len(y_train)
    total_test = len(y_test)
    
    # 表格输出
    print("\n{:=^50}".format(" 数据集分布统计 "))
    print(f"{'类别':<15}{'训练集':<12}{'测试集':<12}")
    print("-"*50)
    if accelerator.is_local_main_process:
        logger.info("\n{:=^50}".format(" 数据集分布统计 "))
        logger.info(f"{'类别':<15}{'训练集':<12}{'测试集':<12}")
        logger.info("-"*50)
        logger.info(f"train_counts:{train_counts}")
        logger.info(f"test_counts:{test_counts}")

    
    for idx in range(max_class+1):
        name = class_names[idx]
        train_num = train_counts[idx]
        test_num = test_counts[idx]
        
        train_ratio = train_num / total_train if total_train >0 else 0
        test_ratio = test_num / total_test if total_test >0 else 0
        
        print(f"{name:<15}{train_num:<12}{test_num:<12}")
        if accelerator.is_local_main_process:
            logger.info(f"{name:<15}{train_num:<12}{test_num:<12}")
            


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.5, gamma=2):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        loss = self.alpha * (1-pt)**self.gamma * ce_loss
        return loss.mean()

######################## 新增特征提取工具函数 ########################
class FeatureExtractor:
    def __init__(self, model, target_layer):
        self.model = model
        self.features = None
        
        # 在目标层注册前向钩子
        def hook_function(module, input, output):
            self.features = output.detach()  # 不记录梯度
            
        target_layer.register_forward_hook(hook_function)
    
    def get_features(self, x):
        self.model.eval()
        with torch.no_grad():
            _ = self.model(x)  # 前向传播触发钩子
        return self.features


def extract_features(model, data_loader, device):
    """ 提取特征的通用函数 """
    model.eval()
    features = []
    labels = []
    ids = []
    # encoder_last_layer = model.AttU_Net.Conv4.conv[3]
    # feat_extractor = FeatureExtractor(model, encoder_last_layer)
    # 修改后的特征提取方法
    encoder_layer = model.transformer_encoder.layers[-1]  # 取最后一个transformer层
    feat_extractor = FeatureExtractor(model, encoder_layer)  # 获取跨模态融合后的特征
    

    
    with torch.no_grad():
        for imgs, age, subj_ids in tqdm(data_loader):
            imgs = imgs.float().to(device)
            # 通过前向传播获取中间特征
            feature = feat_extractor.get_features(imgs)  # 获取的原始特征尺寸为 [seq_len, batch, d_model]
            feature = feature.permute(1, 0, 2)      # 转换为 [batch, seq_len, d_model]
            mean_features = torch.mean(feature, dim=1)  # 全局平均 效果稳定
            max_features = torch.max(feature, dim=1)[0] # 强调显著特征
            raw_feat = torch.cat([mean_features, max_features], dim=1)  # 组合特征
            # 假设模型最后一个卷积层的输出为特征
            feat = raw_feat.view(raw_feat.shape[0], -1)  # 全局平均池化
            features.append(feat.cpu())
            labels.append(age.cpu())  # 注意：这里需要换成真实诊断标签
            ids.append(subj_ids)
            # print(labels,subj_ids)
    return torch.cat(features), torch.cat(labels), torch.cat(ids)


class RobustLoss(nn.Module):
    def __init__(self, cls_weights, hp):
        super().__init__()
        self.base_loss = FocalLoss(alpha=hp.FOCAL_LOSS['alpha'], gamma=hp.FOCAL_LOSS['gamma']) 
        self.kldiv = nn.KLDivLoss(reduction='batchmean')
        self.cls_weights = nn.Parameter(cls_weights, requires_grad=False)
        self.T = nn.Parameter(torch.tensor([hp.ROBUST_LOSS['T_init']]), requires_grad=True)  # 可学习温度系数
        self.hp = hp

    def forward(self, inputs, targets):
        # Focal Loss计算
        ce_loss = self.base_loss(inputs, targets)
        
        # 类平衡约束
        probs = torch.softmax(inputs.detach(), dim=-1)
        class_avg = torch.stack([probs[targets==i].mean() for i in [0,1] if (targets==i).any()])
        balance_loss = 1.0 - class_avg.mean()  # 鼓励各类预测概率趋同
        
        # 温度调节
        scaled_inputs = inputs / (self.T.clamp(min=0.1, max=2.0) + 1e-8)
        # 总损失
        return self.hp.ROBUST_LOSS['ce_focal_ratio']*F.cross_entropy(scaled_inputs, targets, weight=self.cls_weights) \
                +  self.hp.ROBUST_LOSS['balance_weight']*balance_loss + (1-self.hp.ROBUST_LOSS['ce_focal_ratio']-self.hp.ROBUST_LOSS['balance_weight'])*ce_loss



class dataGenerator(Dataset):
    def __init__(self, dignosis, env, RBA=False, i=0, use_4to1=False,
                 target_diagnosis=None, classification_mode=False):
        """
        参数改进说明：
        - target_diagnosis: 指定包含的诊断类别列表 (默认None表示保留所有类别)
        - classification_mode: 切换输出年龄标签/诊断标签 (默认False-年龄预测模式)
        """
        # 初始过滤保留有效数据
        valid_df = dignosis.dropna(subset=['age', 'dignosis']).copy()
        
        # 诊断类别过滤逻辑
        if target_diagnosis is not None:
            valid_df = valid_df[valid_df['dignosis'].isin(target_diagnosis)]
            
        # 生成分类标签系统
        valid_df['diagnosis_label'] = valid_df['dignosis'].apply(
            lambda x: 1 if x.lower() == 'mdd' else 0
        )

        # 关键参数继承
        self.paths = valid_df['subjid'].tolist()
        self.ages = valid_df['age'].tolist()
        self.labels = valid_df['diagnosis_label'].tolist()
        self.RBA = RBA
        self.i = i
        self.use_4to1 = use_4to1
        self.classification_mode = classification_mode

        # 原始图像处理参数保持
        nifti_image = nib.load("ROI_MNI_V4.nii")
        self.aaldata = np.array(nifti_image.get_fdata())
        self.affine = nifti_image.affine
        self.env = env

    def __len__(self):
        return len(self.ages)
    def get_label(self, index):
            return self.labels[index]
    
    def __getitem__(self, index):
        ID = self.paths[index]
        
        # 保持原始数据加载逻辑
        with self.env.begin(write=False) as txn:
            raw_data = txn.get(ID.encode())
            if raw_data is None:
                raise ValueError(f"Subject {ID} not found in database")
            img_data = pickle.loads(raw_data)

        # 保持原始预处理流程
        if self.use_4to1:
            img_data = downsample_4x_3d(img_data, factor=4, annotation=False)
        img_data = (img_data - img_data.min()) / (img_data.max() - img_data.min() + 1e-6)
        if self.RBA:
            img_data[~(self.aaldata == self.i)] = 0

        # 保持原始张量转换流程
        img = torch.from_numpy(np.expand_dims(img_data, 0)).float()
        img = transforms.Resize([91, 91, 109])(img)

        # 动态标签选择
        
        label = torch.tensor(self.labels[index], dtype=torch.float)
        
        ages = torch.tensor([float(self.ages[index])], dtype=torch.float)

        return img, ages, label


def train_classifier_with_multiscale(model, train_loader, val_loader, device,
                                    epochs=200, patience=50, freeze_backbone=True,hp=None,accelerator=None):
    """多尺度特征分类训练函数"""
    logger = logging.getLogger("train")
    logger.info("Initializing training process")
    logger.info(f"HyperParameters:\n{hp.__dict__}")
     # === 初始化加速器 ===
    
    # === 模型初始化 ===
    if freeze_backbone:  # 冻结特征提取层参数
        for param in model.AttU_Net.parameters():
            param.requires_grad = False
        for layer_idx in range(6):  # 0到4共5层
            for param in model.transformer_encoder.layers[layer_idx].parameters():
                param.requires_grad = False
        for name, param in model.named_parameters():
            if "adjust_d" in name or "adjust_e4" in name:
                param.requires_grad = False  # 强制冻结

    if hp is not None:
        epochs = hp.EPOCHS
        patience = hp.PATIENCE
    
    
    # 替换分类头为多尺度分类器
    classifier = MultiScaleClassifier(model,hp)

    # === 优化器配置改进 ===
    optimizer = torch.optim.AdamW(
        classifier.parameters(),
        lr=hp.OPTIMIZER['lr']
    )
    pos_weight = compute_pos_weight(train_loader,accelerator,logger).to(accelerator.device)
    accelerator.print(pos_weight)
    if accelerator.is_local_main_process:
        logger.info(f"pos_weight:{pos_weight}")

    classifier, optimizer, train_loader, val_loader = accelerator.prepare(
        classifier, optimizer, train_loader, val_loader
    )
    
    # scheduler = torch.optim.lr_scheduler.OneCycleLR(
    #     optimizer,
    #     max_lr=hp.SCHEDULER['max_lr'],
    #     epochs=epochs,
    #     steps_per_epoch=len(train_loader),
    #     div_factor=hp.SCHEDULER['div_factor'],
    #     final_div_factor=hp.SCHEDULER['final_div_factor']
    # )

    # === 更新损失函数参数 ===
    # criterion = RobustLoss(
    #     cls_weights=torch.tensor([0.5, 1]).to(device),
    #     hp=hp
    # ).to(device)
    
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # criterion = nn.CrossEntropyLoss().to(device)

    # effective_ratio = len(train_loader.dataset) * weights / torch.sum(torch.tensor(weights))
    # print(f"实际有效权重比: {effective_ratio.numpy():.2%} ")

    # criterion = RobustLoss(cls_weights=torch.tensor([0.5, 1]).to(device), T=0.8).to(device)

    # === 训练监控 ===
    best_metrics = {'val_acc': 0.0, 'auc': 0.0, 'confusion_matrix': None}
    history = defaultdict(list)

    for epoch in range(epochs):
        # === 训练阶段 ===
        classifier.train()
        epoch_loss = 0.0
        all_train_preds, all_train_labels = [], []  # 新增训练集预测收集
        for imgs, _, labels in tqdm(train_loader, disable=not accelerator.is_local_main_process):
            optimizer.zero_grad()
            # with accelerator.accumulate(classifier):  # 支持梯度累积
            outputs = classifier(imgs)
            loss = criterion(outputs, labels.float())
            accelerator.backward(loss)
            optimizer.step()
            
            probs = torch.sigmoid(outputs)
            preds = (probs > 0.5).int()
            # 收集预测结果
            # preds = accelerator.gather_for_metrics(torch.argmax(outputs, dim=1))
            preds,labels = accelerator.gather_for_metrics((preds,labels))

            all_train_preds.extend(preds.cpu().numpy())
            all_train_labels.extend(labels.cpu().numpy())

            
            # if accelerator.sync_gradients:  # 梯度同步
            #     accelerator.clip_grad_norm_(classifier.parameters(), 1.0)
            
            # scheduler.step()
            

            epoch_loss += loss.item()
    
        
        
        # === 验证阶段 ===
        val_metrics = evaluate_multiscale(classifier, val_loader, device,accelerator)
        accelerator.print("val_metrics =", val_metrics)

        
        

        # === 扩展打印信息 ===
        if accelerator.is_local_main_process:
            # === 生成训练集混淆矩阵 ===
            train_cm = confusion_matrix(all_train_labels, all_train_preds)
            train_cm_df = pd.DataFrame(train_cm,
                                      index=['True Healthy','True MDD'],
                                      columns=['Pred Healthy','Pred MDD'])
            # === 保存训练数据 ===
            history['train_loss'].append(epoch_loss/len(train_loader))
            history['train_cm'].append(train_cm)  # 可选保存原始矩阵
            history['val_acc'].append(val_metrics['accuracy'])
            history['auc'].append(val_metrics['auc'])
            # === 早停与模型保存 ===
            if val_metrics['auc'] > best_metrics['auc']:
                best_metrics.update({
                    'auc': val_metrics['auc'],
                    'val_acc': val_metrics['accuracy'],
                    'confusion_matrix': val_metrics['confusion_matrix']
                })
                # best_metrics['auc'] = val_metrics['auc']
                no_improve = 0
            else:
                no_improve += 1
            accelerator.print(f"Epoch {epoch+1:03d}/{epochs} | "
                 f"Train Loss: {history['train_loss'][-1]:.4f} | "
                 f"Val Acc: {val_metrics['accuracy']:.4f} | "
                 f"AUC: {val_metrics['auc']:.3f} | "
                 f"LR: {optimizer.param_groups[0]['lr']:.2e}\n"
                 f"=> Train CM:\n{train_cm_df.to_string()}\n"
                 f"=> Val CM:\n{val_metrics['confusion_matrix'].to_string()}")
            logger.info(
                f"Epoch {epoch+1}/{epochs} | "
                f"Train Loss: {history['train_loss'][-1]:.4f} | "
                f"Val Acc: {val_metrics['accuracy']:.4f} | "
                f"AUC: {val_metrics['auc']:.3f} | "
                f"LR: {optimizer.param_groups[0]['lr']:.2e}\n"
                f"=> Train CM:\n{train_cm_df.to_string()}\n"
                f"=> Val CM:\n{val_metrics['confusion_matrix'].to_string()}")
            
            
            # 记录混淆矩阵
            # logger.debug(f"Validation CM:\n{val_metrics['confusion_matrix']}")

    # === 最终模型加载 ===
    accelerator.wait_for_everyone()
    logger.info(f"Best Acc: {best_metrics['val_acc']:.4f} | "
             f"AUC: {best_metrics['auc']:.3f} | "
             f"=> Val CM:\n{best_metrics['confusion_matrix'].to_string()}")
    if accelerator.is_main_process:
        unwrapped_model = accelerator.unwrap_model(classifier)
        torch.save(unwrapped_model.state_dict(), "final_model.pth")
        print(f"Best Acc: {best_metrics['val_acc']:.4f} | "
             f"AUC: {best_metrics['auc']:.3f} | "
             f"=> Val CM:\n{best_metrics['confusion_matrix'].to_string()}")
        logger.info(f"Best Acc: {best_metrics['val_acc']:.4f} | "
             f"AUC: {best_metrics['auc']:.3f} | "
             f"=> Val CM:\n{best_metrics['confusion_matrix'].to_string()}")
    return classifier, history
    

def compute_class_weights(loader,device):
    """动态计算类别权重"""
    all_labels = []
    for _, _, labels in loader:
        all_labels.append(labels)
    all_labels = torch.cat(all_labels).numpy()
    class_weights = compute_class_weight('balanced', classes=np.unique(all_labels), y=all_labels)
    return torch.FloatTensor(class_weights).to(device)

def evaluate_multiscale(model, loader, device,accelerator):
    model.eval()
    total, correct = 0, 0
    all_preds, all_labels, all_probs = [], [], []
    
    with torch.no_grad():
        for imgs, _, labels in loader:
            labels = labels.long()
            outputs = model(imgs)
            
            # 收集所有设备的预测
            
            all_outputs,all_label = accelerator.gather_for_metrics((outputs,labels))
            probs = torch.sigmoid(all_outputs)
            predicted = (probs > 0.5).int()

            all_labels.extend(all_label.cpu().numpy())
            all_probs.extend(predicted.cpu().numpy())
            
    metrics = {}
    
    if accelerator.is_local_main_process:

        if len(np.unique(all_labels)) > 1:
            metrics['auc'] = roc_auc_score(all_labels, all_probs)
        else:
            metrics['auc'] = float('nan')
        
        cm = confusion_matrix(all_labels, all_probs)
        metrics['accuracy'] = np.sum(np.diag(cm)) / np.sum(cm)
        cm_df = pd.DataFrame(cm, 
                        index=['True Healthy','True MDD'],
                        columns=['Pred Healthy','Pred MDD'])
        metrics['confusion_matrix'] = cm_df 

    return metrics






class MultiScaleClassifier(nn.Module):
    def __init__(self, base_model, hp, num_classes=1):
        super().__init__()
        self.backbone = base_model.AttU_Net  # 原始特征提取网络
        cfg = hp.MODEL
        # 多尺度特征适配器
        self.channel_adjust = nn.ModuleDict({
            'e4': nn.Conv3d(128, int(256 * cfg['ch_factor']), 1),  # 根据实际通道数调整
            'd4': nn.Conv3d(64, int(256 * cfg['ch_factor']), 1),
            'd3': nn.Conv3d(32, int(256 * cfg['ch_factor']), 1),
            'd2': nn.Conv3d(16, int(256 * cfg['ch_factor']), 1)
        })
        
        # 注意力融合模块
        self.fusion_attention = nn.Sequential(
            nn.Linear(int(256 * cfg['ch_factor'])*4, int(128 * cfg['hid_ratio'])),
            nn.ReLU(),
            nn.Linear(int(128 * cfg['hid_ratio']), 4),
            nn.Softmax(dim=1)
        )
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(int(256 * cfg['ch_factor']), int(128 * cfg['hid_ratio'])),
            nn.BatchNorm1d(int(128 * cfg['hid_ratio'])),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(int(128 * cfg['hid_ratio']), num_classes)
        )

    def forward(self, x):
        # 提取多尺度特征
        e4, d4, d3, d2, attM,_,_ = self.backbone(x)
        
        # 通道统一与空间压缩
        features = {
            'e4': F.adaptive_avg_pool3d(self.channel_adjust['e4'](e4), 1).squeeze(),
            'd4': F.adaptive_max_pool3d(self.channel_adjust['d4'](d4), 1).squeeze(),
            'd3': F.adaptive_avg_pool3d(self.channel_adjust['d3'](d3), 1).squeeze(),
            'd2': F.adaptive_max_pool3d(self.channel_adjust['d2'](d2), 1).squeeze()
        }
        
        # 拼接特征 [batch, 4*256]
        concat_feat = torch.cat([features[k] for k in features], dim=1)  
        
        # 动态加权融合
        weights = self.fusion_attention(concat_feat)
        weighted_feat = sum([features[k]*weights[:,i].unsqueeze(1) 
                           for i,k in enumerate(features)])
        
        # 分类预测
        return self.classifier(weighted_feat).squeeze(1)


# 补充的辅助函数示例
def compute_sample_weights(all_labels, subset_indices):
    """计算每个样本的采样权重"""
    subset_labels = [all_labels[i] for i in subset_indices]
    class_counts = np.bincount(subset_labels)
    class_weights = 1. / class_counts
    sample_weights = [class_weights[label] for label in subset_labels]
    return torch.DoubleTensor(sample_weights)





######################## 改进mainNq函数 ########################
def mainNq_with_classification(df, env, target_category='mdd'):
    """ 新的执行函数：参数增加分类目标 """
    # 数据准备阶段：过滤非目标类别
    
    hp = HyperParameters()
    # === 初始化参数配置 ===
    experiment_name = f"{target_category}_classification_{datetime.now().strftime('%Y%m%d')}"
    
    # 配置日志
    logger = setup_logging(hp.LOG_CONFIG, experiment_name)

    accelerator = Accelerator(
        gradient_accumulation_steps=hp.ACCELERATOR_CONFIG['gradient_accumulation_steps'],
        mixed_precision=hp.ACCELERATOR_CONFIG['mixed_precision'],
        log_with=hp.ACCELERATOR_CONFIG['log_with'],
        project_dir=hp.ACCELERATOR_CONFIG['project_dir']
    )
    
    # === 核心代码前打印主要参数 ===
    print(f"\n{' HYPER PARAMETERS ':=^40}")
    print(f"SEED: {hp.SEED} | BATCH: {hp.BATCH_SIZE}")
    print(f"MODEL CHANNELS: {hp.UNET_CHANNELS}")
    print(f"OPTIMIZER: {hp.OPTIMIZER}")
    print(f"SCHEDULER: {hp.SCHEDULER}\n") 
    
    # === 保存完整参数配置 ===
    os.makedirs("experiments", exist_ok=True)
    hp_path = f"experiments/params_{datetime.now().strftime('%Y%m%d_%H%M')}.json"
    hp.save(hp_path)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    df_filtered = df[
        (df['dignosis'] == target_category) | 
        (df['dignosis'] == 'hc')
    ].copy()
    data = dataGenerator(df_filtered, env,target_diagnosis=['hc', 'mdd'],classification_mode=True,use_4to1=hp.to1)
    
    # 特征提取阶段
    model = UNetWithTransformerEncoder(
        d_model=hp.UNET_CHANNELS,
        nhead=hp.TRANSFORMER_HEADS,
        num_layers=hp.TRANSFORMER_LAYERS,
        dim_feedforward=hp.EMBED_DIM,
        dropout=hp.DROPOUT
    )
    state_dict = torch.load(hp.pths)
    model.load_state_dict(state_dict)

    
    # 获取数据集大小和类别标签
    dataset_size = len(data)
    class_labels = [data.get_label(i) for i in range(dataset_size)]  # 确保DataGenerator实现标签获取方法
    
    # 执行分层随机分割
    train_indices, val_indices = train_test_split(
        range(dataset_size),
        test_size=hp.SPLIT_RATIO,
        stratify=class_labels,
        random_state=hp.SEED
    )


    train_loader = DataLoader(
        Subset(data, train_indices),
        batch_size=hp.BATCH_SIZE, 
        shuffle=True,
        num_workers=2, 
    )
    
    # 验证集配置（直接使用子集无需采样）
    val_loader = DataLoader(
        Subset(data, val_indices),
        batch_size=hp.BATCH_SIZE,
        shuffle=False,
        num_workers=2,
    )

    train_labels = [data.get_label(i) for i in train_indices]  # 用你的真实数据替换
    val_labels = [data.get_label(i) for i in val_indices]
    print_class_distribution(
        train_labels, 
        val_labels,
        class_names=['Healthy', 'MDD'],  # 用真实类别命名
        accelerator=accelerator,
        logger=logger
    )

    # _ = train_classifier_with_multiscale(model, train_loader, val_loader, device)

    _ = train_classifier_with_multiscale(
        model, train_loader, val_loader, device,
        epochs=hp.EPOCHS, 
        patience=hp.PATIENCE,
        hp=hp,
        accelerator=accelerator
    )



if __name__ == "__main__":
    set_all_seeds()
    lmdb_path = '/home/CaoJiaxiang/lmdbData'  
    env = lmdb.open(lmdb_path, readonly=True, lock=False, readahead=False,meminit=False)
    
    data = pd.read_excel('new.xlsx')
    data = data.drop(2)
    data[['age', 'dignosis']] = data[['age', 'dignosis']].applymap(lambda x: np.nan if pd.isna(x) or str(x).strip() == '' else x)
    data = data.dropna(axis=0, subset=['age','dignosis'])
    print(data.shape)
    # 确保年龄列为数值类型，并删除缺失值
    # 确保年龄列为数值类型，并删除缺失值
    data['age'] = pd.to_numeric(data['age'], errors='coerce')
    print(data.shape)
    data = data[data['age'] != 0]

    data = data.dropna(subset=['age', 'dignosis'])
    print(data.shape)
    
    mainNq_with_classification(data,env)
    


