import os
import logging
import pandas as pd
import torch
import lmdb
import numpy as np
from torch import nn
from tqdm import tqdm
from torch.utils.data import DataLoader
from accelerate import Accelerator
from models.datasets import MyDataseT1w, MyDataseT1w_4to1
from models.atun import UNetWithTransformerEncoder
from scipy import stats

def set_seed(seed=42):
    import random
    import numpy as np
    import torch
    
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

class BrainAgeTrainer:
    def __init__(self, hyperparameters, env, fold_num,accelerator):
        self.hp = hyperparameters
        self.env = env
        self.fold_num = fold_num
        self.accelerator = accelerator
        self.start_epoch = 0
        
        # 扩展最佳指标记录
        self.best_metrics = {
            'mae': float('200000'),
            'mse': float('inf'),
            'r': 0,          # 皮尔逊相关系数
            'r2': 0,         # 决定系数
            'epoch': 0,
            'all_preds': None,  # 保存最佳预测结果
            'all_ages': None    # 保存对应的真实年龄
        }
    
        # 更新实验名称以包含折数信息
        self.hp['experiment_name'] = f"{self.hp['base_experiment_name']}_fold{fold_num}"
        
        if self.hp.get('resume_from_checkpoint'):
            self._load_checkpoint(self.hp['resume_from_checkpoint'])

        self._setup_logging()
        self._print_hyperparameters()
        
        self.model = self._build_model()
        self.criterion = nn.MSELoss()
        self.L1 = nn.L1Loss()
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), 
            lr=self.hp['learning_rate'],
            weight_decay=self.hp['weight_decay']
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.95, patience=5, 
            verbose=False, threshold=0.01, threshold_mode='rel', 
            cooldown=0, min_lr=1e-7, eps=1e-9
        )
        
        self.warmup_epochs = 5
        self.train_loader, self.val_loader = self._prepare_data()
        
        (self.model, self.optimizer, self.train_loader, 
         self.val_loader, self.scheduler) = self.accelerator.prepare(
            self.model, self.optimizer, self.train_loader, 
            self.val_loader, self.scheduler
        )

    def _setup_logging(self):
        log_dir = self.hp['log_dir']
        os.makedirs(log_dir, exist_ok=True)
        log_file = os.path.join(log_dir, f"training_{self.hp['experiment_name']}.log")
        
        logging.basicConfig(
            filename=log_file,
            level=logging.INFO,
            format='%(asctime)s %(levelname)s %(message)s',
            force=True
        )
        self.accelerator.print(f"Logging to {log_file}")

    def _print_hyperparameters(self):
        hp_str = "\nHyperparameters:\n" + "\n".join(
            [f"{k:20}: {v}" for k, v in self.hp.items()]
        )
        self.accelerator.print(hp_str)
        logging.info(hp_str)

    def _build_model(self):
        return UNetWithTransformerEncoder(
            d_model=self.hp['embed_dim'],
            nhead=self.hp['num_heads'],
            num_layers=self.hp['num_layers'],
            dim_feedforward=self.hp['hidden_dim'],
            dropout=self.hp['dropout']
        )

    def _save_checkpoint(self, epoch):
        if self.accelerator.is_main_process:
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': self.accelerator.get_state_dict(self.model),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'scheduler_state_dict': self.scheduler.state_dict(),
                'best_metrics': self.best_metrics,
                'hp': self.hp
            }
            checkpoint_path = os.path.join(
                self.hp['log_dir'], 
                f"checkpoint_{self.hp['experiment_name']}.pth"
            )
            torch.save(checkpoint, checkpoint_path)
            logging.info(f"Checkpoint saved at epoch {epoch}")

    def _load_checkpoint(self, checkpoint_path):
        if self.accelerator.is_main_process:
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
        else:
            checkpoint = None

        checkpoint = self.accelerator.broadcast(checkpoint, from_process=0)
        self.accelerator.unwrap_model(self.model).load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.start_epoch = checkpoint['epoch'] + 1
        self.best_metrics = checkpoint['best_metrics']

        if self.accelerator.is_main_process:
            logging.info(f"Resuming training from epoch {self.start_epoch}")

    def _prepare_data(self):
        
        def _create_loader(df_path, batch_size, aug=False, shuffle=True, drop_last=True):
            dataset = MyDataseT1w_4to1(df_path, self.env, train=aug, shape=self.hp['reshape'])
            return DataLoader(
                dataset,
                batch_size=batch_size,
                num_workers=self.hp['num_workers'],
                pin_memory=True,
                drop_last=drop_last,
                shuffle=shuffle,
            )

        train_loader = _create_loader(
            f"/home/cjx/cjx/5-fold/train_{self.fold_num}.csv", 
            self.hp['batch_size'],
            self.hp['augmentation']
        )
        val_loader = _create_loader(
            f"/home/cjx/cjx/5-fold/val_{self.fold_num}.csv", 
            self.hp['batch_size'],
            shuffle=False,
            drop_last=False,
        )
        return train_loader, val_loader

    def _calculate_r2(self, preds, labels):
        ss_res = torch.sum((preds - labels) ** 2)
        ss_tot = torch.sum((labels - labels.mean()) ** 2)
        return 1 - ss_res / ss_tot

    def _train_epoch(self, optimizer):
        self.model.train()
        total_loss = 0
        
        for (imgs, age) in tqdm(self.train_loader, 
                            disable=not self.accelerator.is_local_main_process):
            optimizer.zero_grad()
            imgs = imgs.float()
            age = age.float().squeeze()
            
            preds = self.model(imgs).float().squeeze()
            loss = self.criterion(preds, age)
            
            self.accelerator.backward(loss)
            optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(self.train_loader)

    def _validate(self):
        self.model.eval()
        metrics = {
            'loss': 0,
            'mae': 0,
            'r2': 0
        }
        all_preds = []
        all_ages = []
        
        with torch.no_grad():
            for (imgs, age) in self.val_loader:
                imgs = imgs.float()
                age = age.float().squeeze()
                
                preds = self.model(imgs).float().squeeze()
                gathered_preds, gathered_ages = self.accelerator.gather_for_metrics((preds, age))
                
                # 收集所有预测和真实值
                all_preds.append(gathered_preds.cpu().numpy())
                all_ages.append(gathered_ages.cpu().numpy())
                
                metrics['loss'] += self.criterion(gathered_preds, gathered_ages).item()
                metrics['mae'] += self.L1(gathered_preds, gathered_ages).item()
                metrics['r2'] += self._calculate_r2(gathered_preds, gathered_ages).item()
        
        # 合并所有批次的预测结果
        all_preds = np.concatenate(all_preds)
        all_ages = np.concatenate(all_ages)
        
        # 计算皮尔逊相关系数
        r_value, _ = stats.pearsonr(all_preds, all_ages)
        
        return {
            'mse': metrics['loss'] / len(self.val_loader),
            'mae': metrics['mae'] / len(self.val_loader),
            'r2': metrics['r2'] / len(self.val_loader),
            'r': r_value,
            'all_preds': all_preds,
            'all_ages': all_ages
        }

    def train(self):
        for epoch in range(self.start_epoch, self.hp['epochs']):
            lr = 0
            if epoch < self.warmup_epochs:
                lr = self.hp['learning_rate'] * (epoch + 1) / self.warmup_epochs
                self.optimizer.param_groups[0]['lr'] = lr
                train_loss = self._train_epoch(self.optimizer)
                val_metrics = self._validate()               
            else:
                if epoch == 190:
                    self.optimizer.param_groups[0]['lr'] = 1e-4
                    self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    self.optimizer,
                    mode='min',
                    factor=0.95,
                    patience=4,
                    threshold=0.01,
                    threshold_mode='rel',
                    cooldown=0,
                    min_lr=1e-7,
                    eps=1e-9)
                train_loss = self._train_epoch(self.optimizer)
                val_metrics = self._validate()
                self.scheduler.step(val_metrics['mse'])
                lr = self.optimizer.param_groups[0]['lr']
            
            if self.accelerator.is_main_process:
                log_msg = (
                    f"Epoch {epoch+1}/{self.hp['epochs']} | "
                    f"LR: {lr:.2e} | "
                    f"Train Loss: {train_loss:.4f} | "
                    f"Val MSE: {val_metrics['mse']:.4f} | "
                    f"MAE: {val_metrics['mae']:.2f} | "
                    f"R: {val_metrics['r']:.4f} | "
                    f"R²: {val_metrics['r2']:.4f}"
                )
                self.accelerator.print(log_msg)
                logging.info(log_msg)

                # 保存最佳模型 (基于MAE)
                if val_metrics['mae'] < self.best_metrics['mae']:
                    self.best_metrics = {
                        'epoch': epoch + 1,
                        'mae': val_metrics['mae'],
                        'mse': val_metrics['mse'],
                        'r': val_metrics['r'],
                        'r2': val_metrics['r2'],
                        'all_preds': val_metrics['all_preds'],
                        'all_ages': val_metrics['all_ages']
                    }
                    self._save_checkpoint(epoch)

        final_log = (
            f"\nBest Model Results (Epoch {self.best_metrics['epoch']}):\n"
            f"MAE: {self.best_metrics['mae']:.2f} | "
            f"MSE: {self.best_metrics['mse']:.4f} | "
            f"R: {self.best_metrics['r']:.4f} | "
            f"R²: {self.best_metrics['r2']:.4f}"
        )
        self.accelerator.print(final_log)
        logging.info(final_log)
        self.accelerator.print(self.best_metrics)

        # 返回最佳指标（包括预测结果）
        return self.best_metrics

# 超参数配置
HYPERPARAMETERS = {
    'batch_size': 128,
    'num_workers': 0,
    'embed_dim': 32,
    'num_heads': 8,
    'num_layers': 6,
    'hidden_dim': 512,
    'dropout': 0.1,
    'epochs': 200,
    'learning_rate': 7e-4,
    'weight_decay': 1e-2,
    'scheduler_T0': 250,
    'scheduler_eta_min': 1e-5,
    'log_dir': './training_logs',
    'base_experiment_name': 'T1w_4to1',  # 基础实验名称
    'augmentation': False,
    'reshape': (91,109,91),
    'resume_from_checkpoint': None,
}

if __name__ == '__main__':
    set_seed(3407)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    
    # 初始化LMDB环境
    lmdb_env = lmdb.open(
        "/data/cjxMRIData/HC",
        readonly=True,
        lock=False,
        readahead=False,
        meminit=False
    )
    accelerator = Accelerator(split_batches=True)
    # 5折交叉验证循环
    all_fold_metrics = []
    all_fold_results = []  # 存储每折的详细结果
    
    for fold in range(1, 6):
        print(f"\n{'='*50}")
        print(f"Starting training for fold {fold}/5")
        print(f"{'='*50}\n")
        
        # 创建当前折的训练器
        trainer = BrainAgeTrainer(HYPERPARAMETERS, lmdb_env, fold_num=fold,accelerator=accelerator)
        fold_metrics = trainer.train()
        all_fold_metrics.append(fold_metrics)
        
        # 保存每折的详细预测结果
        
        if accelerator.is_main_process:
        # 打印当前折结果
            print(f"\nFold {fold} completed. Best Metrics:")
            print(f"  MAE: {fold_metrics['mae']:.2f}")
            print(f"  MSE: {fold_metrics['mse']:.4f}")
            print(f"  R: {fold_metrics['r']:.4f}")
            print(f"  R²: {fold_metrics['r2']:.4f}")
            fold_results = pd.DataFrame({
                'true_age': fold_metrics['all_ages'],
                'pred_age': fold_metrics['all_preds'],
                'fold': [fold] * len(fold_metrics['all_ages'])
            })
            all_fold_results.append(fold_results)
    if accelerator.is_main_process:
        # 合并所有折的结果
        all_results = pd.concat(all_fold_results, ignore_index=True)
        results_file = os.path.join(HYPERPARAMETERS['log_dir'], "all_predictions.csv")
        all_results.to_csv(results_file, index=False)
        
        # ========== 计算平均指标 ==========
        avg_mae = np.mean([m['mae'] for m in all_fold_metrics])
        avg_mse = np.mean([m['mse'] for m in all_fold_metrics])
        avg_r = np.mean([m['r'] for m in all_fold_metrics])
        avg_r2 = np.mean([m['r2'] for m in all_fold_metrics])
        
        # 计算整体指标（基于所有样本）
        overall_mae = np.mean(np.abs(all_results['true_age'] - all_results['pred_age']))
        overall_mse = np.mean((all_results['true_age'] - all_results['pred_age'])**2)
        overall_r, _ = stats.pearsonr(all_results['true_age'], all_results['pred_age'])
        ss_res = np.sum((all_results['true_age'] - all_results['pred_age'])**2)
        ss_tot = np.sum((all_results['true_age'] - np.mean(all_results['true_age']))**2)
        overall_r2 = 1 - ss_res / ss_tot
        
        # 格式化输出
        summary = (
            "\n\n" + "="*50 + "\n"
            "5-Fold Cross Validation Results Summary:\n\n"
            "Per-fold results:\n"
        )
        
        for i, metrics in enumerate(all_fold_metrics, 1):
            summary += (
                f"Fold {i}: "
                f"MAE={metrics['mae']:.2f}, "
                f"MSE={metrics['mse']:.4f}, "
                f"R={metrics['r']:.4f}, "
                f"R²={metrics['r2']:.4f}\n"
            )
        
        summary += (
            "\nAverage per-fold metrics:\n"
            f"MAE: {avg_mae:.2f} ± {np.std([m['mae'] for m in all_fold_metrics]):.2f}\n"
            f"MSE: {avg_mse:.4f} ± {np.std([m['mse'] for m in all_fold_metrics]):.4f}\n"
            f"R: {avg_r:.4f} ± {np.std([m['r'] for m in all_fold_metrics]):.4f}\n"
            f"R²: {avg_r2:.4f} ± {np.std([m['r2'] for m in all_fold_metrics]):.4f}\n\n"
            
            "Overall metrics (on all samples):\n"
            f"MAE: {overall_mae:.2f}\n"
            f"MSE: {overall_mse:.4f}\n"
            f"R: {overall_r:.4f}\n"
            f"R²: {overall_r2:.4f}\n"
            "="*50
        )
        
        print(summary)
        
        # 保存结果到文件
        with open(os.path.join(HYPERPARAMETERS['log_dir'], "cv_summary.log"), 'w') as f:
            f.write(summary)
        
        # 保存详细预测结果
        all_results.to_csv(os.path.join(HYPERPARAMETERS['log_dir'], "all_predictions.csv"), index=False)