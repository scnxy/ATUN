"""
ATUND Model Fine-tuning Script (Updated Version)
Criteria: Global MAE < 5 & Minimize Group MAE Difference
Feature: Auto-update CSV with 'T1w' predictions
"""

import torch
import logging
import os
import random
import numpy as np
import pandas as pd
import lmdb
from tqdm import tqdm
from typing import Dict, Optional
from pathlib import Path
from dataclasses import dataclass
import matplotlib.pyplot as plt
import seaborn as sns
from accelerate import Accelerator
from torch.utils.data import DataLoader
from sklearn.metrics import r2_score

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.atun import UNetWithTransformerEncoder
from models.datasets import dataGeneratorClinal

@dataclass
class TrainingConfig:
    # Data Paths
    train_path: str = "/home/CaoJiaxiang/lmdbData/LEMON/Flair/data_highres.csv"
    test_path: str = "/home/CaoJiaxiang/lmdbData/LEMON/Flair/data_lowres.csv"
    lmdb_path: str = "/home/CaoJiaxiang/lmdbData/LEMON/T1w"
    
    # Model Paths
    pretrained_weights: str = "/home/CaoJiaxiang/pths/checkpoint_T1w_fold1.pth"
    save_path: str = "/home/CaoJiaxiang/pths/temp_nouse_LEMON/best_mae_diff_model.pth"
    
    # Hyperparameters
    batch_size: int = 8
    epochs: int = 100
    learning_rate: float = 1e-3
    weight_decay: float = 1e-2
    mae_threshold: float = 5.0  # MAE 必须低于此值才考虑保存
    
    # Scheduler
    scheduler_params: Dict = None

    # Logging & Viz
    log_file: str = "training.log"
    visualization_dir: str = "/home/CaoJiaxiang/Rend/ba_for_paper/visualization"

    def __post_init__(self):
        os.makedirs(os.path.dirname(self.save_path), exist_ok=True)
        self.scheduler_params = self.scheduler_params or {
            "T_0": 30,
            "T_mult": 2,
            "eta_min": 1e-5
        }

class Trainer:
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.accelerator = Accelerator(
            log_with="tensorboard",
            project_dir="logs"
        )
        self.criterion = torch.nn.MSELoss()
        self._setup_logging()
        self._prepare_data()
        self._init_model()
        self._init_optimizer()

    def _setup_logging(self):
        logging.basicConfig(
            filename=self.config.log_file,
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s"
        )
        self.logger = logging.getLogger(__name__)

    def _init_lmdb(self) -> lmdb.Environment:
        return lmdb.open(
            self.config.lmdb_path,
            readonly=True, lock=False, readahead=False, meminit=False
        )

    def _prepare_data(self):
        train_df = pd.read_csv(self.config.train_path)
        val_df = pd.read_csv(self.config.test_path)
        
        lmdb_env = self._init_lmdb()
        self.train_dataset = dataGeneratorClinal(train_df, lmdb_env, cat="flair", train=True)
        self.val_dataset = dataGeneratorClinal(val_df, lmdb_env, cat="flair")
        
        self.train_loader = DataLoader(
            self.train_dataset, batch_size=self.config.batch_size, 
            shuffle=True, num_workers=0, pin_memory=True
        )
        self.val_loader = DataLoader(
            self.val_dataset, batch_size=self.config.batch_size, 
            num_workers=0, pin_memory=True
        )

    def _init_model(self):
        # 初始化模型架构
        self.model = UNetWithTransformerEncoder(32, 8, 6, 512, 0.1)
        
        try:
            state_dict = torch.load(self.config.pretrained_weights, map_location="cpu")
            if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
                self.model.load_state_dict(state_dict["model_state_dict"])
            else:
                self.model.load_state_dict(state_dict)
            self.logger.info(f"Loaded weights from {self.config.pretrained_weights}")
        except Exception as e:
            self.logger.error(f"Weights load failed: {e}")

    def _init_optimizer(self):
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), 
            lr=self.config.learning_rate, 
            weight_decay=self.config.weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, **self.config.scheduler_params
        )
        
        # 冻结/解冻逻辑 (根据你的原始代码保留)
        for param in self.model.parameters():
            param.requires_grad = False
        for param in self.model.AttU_Net.Conv1.parameters(): param.requires_grad = True
        for param in self.model.AttU_Net.Conv2.parameters(): param.requires_grad = True
        for _, module in self.model.named_modules():
            if isinstance(module, (torch.nn.BatchNorm3d, torch.nn.InstanceNorm3d)):
                for param in module.parameters(): param.requires_grad = True

        (self.model, self.optimizer, self.train_loader, self.val_loader) = self.accelerator.prepare(
            self.model, self.optimizer, self.train_loader, self.val_loader
        )

    @torch.no_grad()
    def validate(self, epoch) -> Dict[str, float]:
        self.model.eval()
        all_preds, all_ages, all_tags = [], [], []
        
        for batch in self.val_loader:
            images, ages, tags = batch
            pred_ages = self.model(images).squeeze()
            
            preds, ages, tags = self.accelerator.gather_for_metrics((pred_ages, ages, tags))
            all_preds.append(preds.cpu().float().numpy())
            all_ages.append(ages.cpu().float().numpy())
            all_tags.append(tags.cpu().long().numpy()) 

        preds = np.concatenate(all_preds).flatten()
        ages = np.concatenate(all_ages).flatten()
        tags = np.concatenate(all_tags).flatten()
        
        results_df = pd.DataFrame({'pred': preds, 'true': ages, 'group': tags})
        metrics = {}
        group_maes = []

        for group_name, group_data in results_df.groupby('group'):
            mae = np.mean(np.abs(group_data['pred'] - group_data['true']))
            metrics[f"{group_name}_mae"] = mae
            group_maes.append(mae)

        metrics["mae_all"] = np.mean(np.abs(preds - ages))
        metrics["mae_diff"] = max(group_maes) - min(group_maes) if len(group_maes) > 1 else 0.0
        
        if self.accelerator.is_main_process:
            self.accelerator.print(f"Epoch {epoch} | Global MAE: {metrics['mae_all']:.4f} | Diff: {metrics['mae_diff']:.4f}")
            
        return metrics

    def train(self):
        best_diff = float("inf")
        best_epoch = -1
        
        for epoch in range(self.config.epochs):
            self.model.train()
            for batch in tqdm(self.train_loader, desc=f"Epoch {epoch}", disable=not self.accelerator.is_local_main_process):
                self.optimizer.zero_grad()
                images, ages, _ = batch
                pred_ages = self.model(images).squeeze()
                loss = self.criterion(pred_ages, ages.squeeze())
                self.accelerator.backward(loss)
                self.optimizer.step()

            val_metrics = self.validate(epoch)
            self.scheduler.step()
            
            # 保存逻辑：MAE < 5 且 差异最小
            if val_metrics["mae_all"] < self.config.mae_threshold and val_metrics["mae_diff"] < best_diff:
                best_diff = val_metrics["mae_diff"]
                best_epoch = epoch
                self.save_model()
                self.logger.info(f"New Best Model! Epoch {epoch}, Diff: {best_diff:.4f}")

        if best_epoch != -1:
            self.accelerator.print(f"Training Done. Best Epoch: {best_epoch}, Best Diff: {best_diff:.4f}")
            # 只有主进程执行推理更新
            self.accelerator.wait_for_everyone()
            if self.accelerator.is_main_process:
                self.inference_and_update_csv()
        else:
            self.accelerator.print("Warning: No model met the MAE < 5 criteria. CSVs not updated.")

    def save_model(self):
        model = self.accelerator.unwrap_model(self.model)
        torch.save(model.state_dict(), self.config.save_path)

    @torch.no_grad()
    def inference_and_update_csv(self):
        """加载最佳模型并更新/替换原始 CSV 的 T1w 列"""
        self.logger.info("Starting inference to update CSV files...")
        model = self.accelerator.unwrap_model(self.model)
        model.load_state_dict(torch.load(self.config.save_path))
        model.eval()

        targets = [
            ("Train", self.config.train_path),
            ("Test", self.config.test_path)
        ]

        lmdb_env = self._init_lmdb()

        for label, path in targets:
            df = pd.read_csv(path)
            # train=False 确保数据按顺序读取且无增强
            ds = dataGeneratorClinal(df, lmdb_env, cat="flair", train=False)
            loader = DataLoader(ds, batch_size=self.config.batch_size, shuffle=False)
            
            all_preds = []
            for batch in tqdm(loader, desc=f"Final Inference {label}"):
                imgs, _, _ = batch
                p = model(imgs.to(self.accelerator.device)).squeeze()
                if p.dim() == 0:
                    all_preds.append(p.item())
                else:
                    all_preds.extend(p.cpu().numpy().tolist())

            if len(all_preds) == len(df):
                # 直接赋值，如果 'T1w' 已存在则会被新值替换
                df['T1w'] = all_preds
                df.to_csv(path, index=False)
                self.logger.info(f"Updated 'T1w' in {path}")
            else:
                self.logger.error(f"Length mismatch in {label}! CSV: {len(df)}, Preds: {len(all_preds)}")

if __name__ == "__main__":
    config = TrainingConfig(
        batch_size=4,
        epochs=100,
        learning_rate=1e-3
    )
    
    trainer = Trainer(config)
    trainer.train()