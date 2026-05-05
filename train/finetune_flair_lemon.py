"""
ATUND Model Fine-tuning Script
Version: 2.2 (Integrated CSV T1w Column)
"""

import torch
import logging
import os
import numpy as np
import pandas as pd
import lmdb
from typing import Dict
from pathlib import Path
from dataclasses import dataclass
from tqdm import tqdm
from scipy import stats
from accelerate import Accelerator
from torch.utils.data import DataLoader
from scipy.stats import pearsonr, ttest_rel

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.atun import UNetWithTransformerEncoder
from models.datasets import dataGeneratorClinalHighTrainDistill

@dataclass
class TrainingConfig:
    train_path: str = "/home/CaoJiaxiang/lmdbData/LEMON/Flair/data_highres.csv"
    test_path: str = "/home/CaoJiaxiang/lmdbData/LEMON/Flair/data_lowres.csv"
    lmdb_path: str = "/home/CaoJiaxiang/lmdbData/LEMON/Flair"
    
    pretrained_weights: str = "/home/CaoJiaxiang/pths/checkpoint_T1w_4to1_axial_fold1.pth"
    save_path: str = "/home/CaoJiaxiang/pths/temp_nouse_LEMON/checkpoint_T1w_4to1_fold1.pth"
    
    batch_size: int = 4
    epochs: int = 100
    learning_rate: float = 1e-3
    weight_decay: float = 1e-2
    scheduler_params: Dict = None
    
    log_file: str = "LEMON.log"
    visualization_dir: str = "/home/CaoJiaxiang/Rend/ba_for_paper/visualization"
    save_predictions: bool = True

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
            project_dir="logs",
            split_batches=True
        )
        
        self._setup_logging()
        self._prepare_data()
        self._init_model()
        self._init_optimizer()
        self._prepare_visualization()
        self.criterion = torch.nn.MSELoss()

    def _setup_logging(self):
        logging.basicConfig(
            filename=self.config.log_file,
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        self.logger = logging.getLogger(__name__)

    def _init_lmdb(self) -> lmdb.Environment:
        return lmdb.open(self.config.lmdb_path, readonly=True, lock=False, readahead=False, meminit=False)

    def _prepare_data(self):
        train_df = pd.read_csv(self.config.train_path)
        val_df = pd.read_csv(self.config.test_path)
        
        lmdb_env = self._init_lmdb()
        # 注意：请确保你的 dataGeneratorClinalHighTrainDistill 的 __getitem__ 
        # 返回的是 (image, age, tag, t1w_value)
        self.train_dataset = dataGeneratorClinalHighTrainDistill(train_df, lmdb_env, cat="flair", train=True)
        self.val_dataset = dataGeneratorClinalHighTrainDistill(val_df, lmdb_env, cat="flair")
        
        self.train_loader = DataLoader(self.train_dataset, batch_size=self.config.batch_size, shuffle=True, num_workers=0, pin_memory=True)
        self.val_loader = DataLoader(self.val_dataset, batch_size=self.config.batch_size, num_workers=0, pin_memory=True)

    def _init_model(self):
        self.model = UNetWithTransformerEncoder(32, 8, 6, 512, 0.1)
        try:
            state_dict = torch.load(self.config.pretrained_weights, map_location="cpu")
            self.model.load_state_dict(state_dict["model_state_dict"] if "model_state_dict" in state_dict else state_dict)
            self.logger.info("Successfully loaded pretrained weights")
        except Exception as e:
            self.logger.error(f"Error loading weights: {str(e)}")
            raise

    def _init_optimizer(self):
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.config.learning_rate, weight_decay=self.config.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(self.optimizer, **self.config.scheduler_params)
        
        # 冻结逻辑
        for param in self.model.parameters(): param.requires_grad = False
        for param in self.model.AttU_Net.Conv1.parameters(): param.requires_grad = True
        for param in self.model.AttU_Net.Conv2.parameters(): param.requires_grad = True

        self.model, self.optimizer, self.train_loader, self.val_loader = self.accelerator.prepare(
            self.model, self.optimizer, self.train_loader, self.val_loader
        )

    def _prepare_visualization(self):
        if self.accelerator.is_main_process:
            Path(self.config.visualization_dir).mkdir(exist_ok=True, parents=True)

    def train(self):
        best_mae = float("inf")
        best_t1w_r = -1.0 
        
        for epoch in range(self.config.epochs):
            self.model.train()
            for batch in self.train_loader:
                self.optimizer.zero_grad()
                # 即使训练集有 t1w，训练阶段通常不需要，直接取前两个
                images, ages = batch[0], batch[-1]
                pred_ages = self.model(images).squeeze()
                loss = self.criterion(pred_ages, ages.squeeze())
                self.accelerator.backward(loss)
                self.optimizer.step()

            val_metrics = self.validate(epoch)
            self.scheduler.step()
            
            if val_metrics["mae_all"] < best_mae:
                best_mae = val_metrics["mae_all"]
                self.save_model()
            
            if val_metrics["r_all_t1w"] > best_t1w_r:
                best_t1w_r = val_metrics["r_all_t1w"]
                self.accelerator.print(f"[*] New highest T1w Correlation: {best_t1w_r:.4f} at Epoch {epoch+1}")

    @torch.no_grad()
    def validate(self, epoch) -> Dict[str, float]:
        self.model.eval()
        all_preds, all_ages, all_tags, all_t1w = [], [], [], []
        
        for batch in self.val_loader:
            images, ages, tags, t1w_vals = batch # 直接从 batch 获取 t1w
            pred_ages = self.model(images).squeeze()
            
            # 收集所有数据以计算相关性
            preds, ages, tags, t1w_vals = self.accelerator.gather_for_metrics((pred_ages, ages, tags, t1w_vals))
            
            all_preds.append(preds.cpu().float().numpy())
            all_ages.append(ages.cpu().float().numpy())
            all_tags.append(tags.cpu().long().numpy()) 
            all_t1w.append(t1w_vals.cpu().float().numpy())

        preds = np.concatenate(all_preds).flatten()
        ages = np.concatenate(all_ages).flatten()
        tags = np.concatenate(all_tags).flatten()
        t1ws = np.concatenate(all_t1w).flatten()


        results_df = pd.DataFrame({
            'pred': preds,
            'true': ages,
            'group': tags,
            't1w_ref': t1ws
        })
        
        metrics = {"mae_all": np.mean(np.abs(preds - ages))}
        metrics["r_all_t1w"] = np.corrcoef(preds, t1ws)[0, 1] if len(preds) > 1 else 0.0

        if self.accelerator.is_main_process:
            self.accelerator.print(f"\n--- Epoch {epoch+1} Evaluation Summary ---")
            
            for group_name, group_data in results_df.groupby('group'):
                p, t, t1 = group_data['pred'].values, group_data['true'].values, group_data['t1w_ref'].values
                _, p_val = ttest_rel(p, t1)
                # --- 新增：打印每组具体的预测结果，方便复制粘贴 ---
                print(f"\n# Data for Group: {group_name}")
                print(f"y_pred_{group_name} = {p.tolist()}")
                print(f"y_true_{group_name} = {t.tolist()}")
                print(f"y_t1w_{group_name} = {t1.tolist()}")
                # ----------------------------------------------

                mae = np.mean(np.abs(p - t1))
                metrics[f"{group_name}_mae"] = mae
                
                if len(p) > 1:
                    r_t1w, p_t1w = stats.pearsonr(p, t1)
                    metrics[f"{group_name}_r_t1w"] = r_t1w
                    self.accelerator.print(f"  Group {group_name} | MAE: {mae:.4f} | T1w-Corr: {r_t1w:.4f},ttest_rel_p: {p_val}")
                
            # 保存预测结果 CSV
            if self.config.save_predictions:
                results_df.to_csv(Path(self.config.visualization_dir) / f"preds_epoch{epoch+1}.csv", index=False)

        return metrics

    def save_model(self):
        model = self.accelerator.unwrap_model(self.model)
        torch.save(model.state_dict(), self.config.save_path)

if __name__ == "__main__":
    configs = [{"lr": 1.1e-2, "bs": 4}]
    # configs = [{"lr": 1e-2, "bs": 4}] 取了old

    for i, c in enumerate(configs):
        cfg = TrainingConfig(
            batch_size=c["bs"],
            learning_rate=c["lr"],
            save_path=f"/home/CaoJiaxiang/pths/exp_{i}_lr{c['lr']}.pth",
            log_file=f"exp_{i}.log"
        )
        Trainer(cfg).train()