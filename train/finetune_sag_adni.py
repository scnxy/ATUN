"""
ATUND Model Fine-tuning Script
Version: 2.0
Author: DeepSeek
"""

# core.py
import torch
import logging
from typing import Tuple, Dict, Optional
from pathlib import Path
from dataclasses import dataclass
import matplotlib.pyplot as plt
from torch import nn
from tqdm import tqdm
import pandas as pd
import random
import seaborn as sns
from audtorch.metrics.functional import pearsonr
from accelerate import Accelerator
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd
import lmdb
import nibabel as nib
from torch.utils.data import DataLoader,Dataset
import pickle
from monai import transforms
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.atun import UNetWithTransformerEncoder
from models.datasets import dataGeneratorADNI
from sklearn.metrics import r2_score
# from fineTuneRBA import dataGenerator  # Assume moved dataset to separate module

# Configuration

def correlation_loss(pred, target):
    pred = pred.view(-1)
    target = target.view(-1)

    vx = pred - torch.mean(pred)
    vy = target - torch.mean(target)

    # Pearson相关系数
    corr = torch.sum(vx * vy) / (torch.sqrt(torch.sum(vx ** 2)) * torch.sqrt(torch.sum(vy ** 2)) + 1e-8)
    
    # 转换成loss（最大化corr -> 最小化 1-corr）
    return 1 - corr

@dataclass
class TrainingConfig:
    # Data
    test_path: str = "/home/CaoJiaxiang/BIDS/ADNI_T1_Flair_align/test_split_nc_5.csv"
    train_path: str = "/home/CaoJiaxiang/BIDS/ADNI_T1_Flair_align/train_split_nc_5.csv"
    # data_path: str = "/home/CaoJiaxiang/lmdbData/LEMON/T1w/metadata.csv"
    lmdb_path: str = "/home/CaoJiaxiang/lmdbData/ADNI_T1_Flair_align/T1"
    target_diagnosis: str = "hc"
    test_size: float = 0.8
    min_age: int = 1
    max_age: int = 30
    
    # Model
    pretrained_weights: str = "/home/CaoJiaxiang/pths/checkpoint_T1w_fold1.pth"
    
    
    save_path: str = "/home/CaoJiaxiang/pths/temp_nouse/checkpoint_T1w_fold1_try.pth"

    # pretrained_weights: str = "/home/CaoJiaxiang/pths/checkpoint_T1w_4to1_axial_fold1.pth"
    # save_path: str = "/home/CaoJiaxiang/pths/temp_nouse/checkpoint_T1w_4to1_fold1.pth"
    
    # Training
    batch_size: int = 1
    epochs: int = 200
    learning_rate: float = 1e-4
    weight_decay: float = 1e-2
    scheduler_params: Dict = None
    
    # Logging
    log_file: str = "training.log"

    visualization_dir: str = "/home/CaoJiaxiang/Rend/ba_for_paper/visualization"
    save_predictions: bool = True

    
    def __post_init__(self):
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

    def _setup_logging(self):
        """Configure logging system"""
        logging.basicConfig(
            filename=self.config.log_file,
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        self.logger = logging.getLogger(__name__)

    def _save_predictions(self, preds: np.ndarray, ages: np.ndarray, epoch: int):
        """保存预测结果到CSV"""
        if self.config.save_predictions and self.accelerator.is_main_process:
            df = pd.DataFrame({
                "Predicted_Age": preds,
                "Actual_Age": ages,
                "Absolute_Error": np.abs(preds - ages)
            })
            filename = Path(self.config.visualization_dir) / f"predictions_epoch{epoch+1}.csv"
            df.to_csv(filename, index=False)
            self.logger.info(f"Saved predictions to {filename}")

    def _visualize_results(self, preds: np.ndarray, ages: np.ndarray, epoch: int):
        """生成可视化图表"""
        if not self.accelerator.is_main_process:
            return

        plt.figure(figsize=(18, 6))
        
        # 散点图
        plt.subplot(1, 3, 1)
        sns.scatterplot(x=ages, y=preds, alpha=0.6)
        plt.plot([ages.min(), ages.max()], [ages.min(), ages.max()], 'r--')
        plt.title(f"Prediction vs Actual (Epoch {epoch+1})")
        plt.xlabel("Actual Age")
        plt.ylabel("Predicted Age")
        
        # 残差图
        plt.subplot(1, 3, 2)
        residuals = preds - ages
        sns.histplot(residuals, kde=True)
        plt.title(f"Residual Distribution (Epoch {epoch+1})")
        plt.xlabel("Prediction Error")
        
        # 误差分布图
        plt.subplot(1, 3, 3)
        sns.boxplot(x=residuals)
        plt.title("Error Distribution")
        plt.xlabel("Prediction Error")
        
        # 保存图片
        plt.tight_layout()
        filename = Path(self.config.visualization_dir) / f"epoch{epoch+1}_visualization.png"
        plt.savefig(filename, dpi=300)
        plt.close()
        self.logger.info(f"Saved visualization to {filename}")

    def _prepare_visualization(self):
        """创建可视化目录"""
        if self.accelerator.is_main_process:
            Path(self.config.visualization_dir).mkdir(exist_ok=True)
        self.accelerator.wait_for_everyone()

    def _prepare_data(self):
        """Prepare data loaders"""
        # Load and filter data
        train_df = pd.read_csv(self.config.train_path)
        val_df = pd.read_csv(self.config.test_path)
        # df = df.drop([0,1,7,8])
        # df = self._clean_data(df)

        # print(val_df)
        # Create datasets and loaders
        self.train_dataset = dataGeneratorADNI(train_df, self._init_lmdb(),cat="sag",train=True)
        
        self.val_dataset = dataGeneratorADNI(val_df, self._init_lmdb(),cat="sag")
        
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=True,
        )
        
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=self.config.batch_size,
            num_workers=0,
            pin_memory=True,
        )

    def _clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and filter raw data"""
        return (
            df.drop(2)
            .dropna(subset=["age", "dignosis"])
            .pipe(lambda d: d[d["dignosis"] == self.config.target_diagnosis])
            .assign(age=lambda d: pd.to_numeric(d["age"], errors="coerce"))
            .query(f"{self.config.min_age} <= age <= {self.config.max_age}")
            .pipe(lambda d: d[d["age"].isin(d["age"].value_counts()[d["age"].value_counts() > 1].index)])
        )

    def _init_lmdb(self) -> lmdb.Environment:
        """Initialize LMDB environment"""
        return lmdb.open(
            self.config.lmdb_path,
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False
        )

    def _init_model(self):
        """Initialize model with pretrained weights"""
        self.model = UNetWithTransformerEncoder(32, 8, 6, 512, 0.1)
        
        try:
            state_dict = torch.load(self.config.pretrained_weights)
            if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
                # checkpoint 格式
                self.model.load_state_dict(state_dict["model_state_dict"])
            else:
                # 直接是 model 的 state_dict
                self.model.load_state_dict(state_dict)
            self.logger.info("Successfully loaded pretrained weights")
            #for param in self.model.AttU_Net.Conv2.parameters():
            #    param.requires_grad = True
        except Exception as e:
            self.logger.error(f"Error loading pretrained weights: {str(e)}")
            raise

        # Freeze specific layers if needed
        # for param in model.encoder.parameters():
        #     param.requires_grad = False

    def _init_optimizer(self):
        """Initialize optimizer and scheduler"""
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay
        )
        
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer,
            **self.config.scheduler_params
        )

        for param in self.model.parameters():
            param.requires_grad = False
        for param in self.model.AttU_Net.Conv1.parameters():
            param.requires_grad = True
        for param in self.model.AttU_Net.Conv2.parameters():
            param.requires_grad = True
        # for param in self.model.regressor.parameters():
        #     param.requires_grad = True
        # for name, module in self.model.named_modules():
        #     if isinstance(module, (torch.nn.BatchNorm3d, torch.nn.InstanceNorm3d)):
        #         for param in module.parameters():
        #             param.requires_grad = True
        
        # Prepare for distributed training
        (
            self.model,
            self.optimizer,
            self.train_loader,
            self.val_loader
        ) = self.accelerator.prepare(
            self.model,
            self.optimizer,
            self.train_loader,
            self.val_loader
        )

    def train(self):
        """Main training loop"""
        best_mae = float("inf")
        best_epoch = 0
        criterion = torch.nn.MSELoss()
        
        for epoch in range(self.config.epochs):
            # Training phase
            t = []
            self.model.train()
            for batch in self.train_loader:
                self.optimizer.zero_grad()
                images, ages = batch
                pred_ages = self.model(images).squeeze()
                ages = ages.squeeze()
                loss = criterion(pred_ages, ages)
                # loss_corr = correlation_loss(pred_ages, ages)
                # loss = loss_mse + 0.2 * loss_corr   
                self.accelerator.backward(loss)
                self.optimizer.step()
                t.append((
                    ages.detach().cpu().numpy().reshape(-1).tolist(),
                    pred_ages.detach().cpu().numpy().reshape(-1).tolist()
                ))

            # Validation phase
            val_metrics = self.validate(criterion,epoch)
            
            # Scheduler step
            self.scheduler.step()
            
            # Save best model
            if val_metrics["mae"] < best_mae:
                best_mae = val_metrics["mae"]
                best_epoch = epoch
                self.save_model()
                
            # Log metrics
            self.log_metrics(epoch, val_metrics,loss)
        self.accelerator.print(best_epoch,best_mae)
        self.logger.info(best_epoch,best_mae)

    @torch.no_grad()
    def validate(self, criterion, epoch) -> Dict[str, float]:
        """Validation step"""
        self.model.eval()
        all_preds, all_ages = [], []
        
        for batch in self.val_loader:
            images, ages = batch
            pred_ages = self.model(images).squeeze()
            
            # Gather across devices
            preds, ages = self.accelerator.gather_for_metrics((pred_ages, ages))
            ages = ages.squeeze()
            all_preds.append(preds.cpu().float().numpy())
            all_ages.append(ages.cpu().float().numpy())

        # Calculate metrics

        preds = np.concatenate(all_preds)
        ages = np.concatenate(all_ages)
        if self.accelerator.is_main_process:
            print("y_pred = np.array(", preds.flatten().tolist(), ")")
            print("y_true = np.array(", ages.flatten().tolist(), ")")
        # if self.accelerator.is_main_process:
        #     self._save_predictions(preds, ages, epoch)
        #     self._visualize_results(preds, ages, epoch)
        return {
            "mae": np.mean(np.abs(preds - ages)),
            "mse": np.mean((preds - ages)**2),
            "r": np.corrcoef(preds, ages)[0, 1],
            "r2": r2_score(ages,preds)
        }

    def save_model(self):
        """Save model checkpoint"""
        model = self.accelerator.unwrap_model(self.model)
        torch.save(model.state_dict(), self.config.save_path)
        self.logger.info(f"Saved best model to {self.config.save_path}")

    def log_metrics(self, epoch: int, metrics: Dict,loss):
        """Log training metrics"""
        log_msg = (
            f"Epoch {epoch+1}/{self.config.epochs} | "
            f"train_Loss: {loss.item():.3f} | "
            f"MAE: {metrics['mae']:.3f} | "
            f"MSE: {metrics['mse']:.3f} | "
            f"R: {metrics['r']:.3f} | "
            f"R²: {metrics['r2']:.3f} | "
            f"LR: {self.optimizer.param_groups[0]['lr']:.2e}"
        )
        
        if self.accelerator.is_main_process:
            self.logger.info(log_msg)
            self.accelerator.print(log_msg)

if __name__ == "__main__":
    # config = TrainingConfig(
    #     batch_size=16,
    #     epochs=100,
    #     learning_rate=1e-2
    # )
    # config = TrainingConfig(
    #     batch_size=8,
    #     epochs=200,
    #     learning_rate=1e-4
    # )
    
    # trainer = Trainer(config)
    # trainer.train()

    configs = [
        # {"lr": 1e-3, "bs": 16},
        # {"lr": 1e-4, "bs": 16},
        # {"lr": 2e-4, "bs": 16},
        # {"lr": 1e-5, "bs": 16},
        # {"lr": 1e-2, "bs": 16},
        # {"lr": 1e-4, "bs": 8},
        # {"lr": 2e-4, "bs": 8},
        {"lr": 1e-2, "bs": 16},
        # {"lr": 1e-3, "bs": 8},
    ]

    for i, c in enumerate(configs):

        cfg = TrainingConfig(
            batch_size=c["bs"],
            learning_rate=c["lr"],
        )

        print(f"\n🚀 Experiment {i}: lr={c['lr']} bs={c['bs']}")

        trainer = Trainer(cfg)
        trainer.train()
