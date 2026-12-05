"""Stage-1 5-fold participant-level pretraining on the healthy corpus (n=10,748).

Matches Section 2.6 of the manuscript:
- Standardized 91 x 109 x 91 (2 mm isotropic ICBM 2009c) volumes
- ATUN-O: native 1 mm T1w; ATUN-S: 4:1 axial slice-averaged T1w
- d_model=32, nhead=8, num_layers=6, dim_feedforward=512, dropout=0.1
- Optimizer: AdamW (lr=7e-4, weight_decay=1e-2), batch_size=16, epochs=150, MSE loss
- Supports all Table 2 & Table 3 variants via --variant.
"""

import argparse
import logging
import os
import random
import sys
from typing import Dict

import lmdb
import numpy as np
import pandas as pd
import torch
from accelerate import Accelerator
from scipy import stats
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from models import (
    ATUNConfigurable,
    ATUN_APBOnly,
    ATUN_NoAPB,
    BaselineUNet,
    MaxViT3DTiny,
    MyDataseT1w,
    MyDataseT1w_4to1,
    UNetWithTransformerEncoder,
)


def set_seed(seed: int = 3407) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def build_model_variant(variant: str, hp: Dict) -> nn.Module:
    """Instantiate ATUN-O/S, Table 3 ablation variants, or 3D-MaxViT-Tiny."""
    if variant in ("atun_o", "atun_s"):
        return UNetWithTransformerEncoder(
            d_model=hp["embed_dim"],
            nhead=hp["num_heads"],
            num_layers=hp["num_layers"],
            dim_feedforward=hp["hidden_dim"],
            dropout=hp["dropout"],
        )
    if variant == "baseline":
        return BaselineUNet(dropout=hp["dropout"])
    if variant == "ag_only":
        return ATUN_NoAPB(dropout=hp["dropout"])
    if variant == "apb_only":
        return ATUN_APBOnly(
            d_model=hp["embed_dim"],
            nhead=hp["num_heads"],
            num_layers=hp["num_layers"],
            dim_feedforward=hp["hidden_dim"],
            dropout=hp["dropout"],
        )
    if variant == "depth3":
        return ATUNConfigurable(
            depth=3,
            use_ag=True,
            use_apb=True,
            d_model=hp["embed_dim"],
            nhead=hp["num_heads"],
            num_layers=hp["num_layers"],
            dim_feedforward=hp["hidden_dim"],
            dropout=hp["dropout"],
        )
    if variant == "depth4":
        return ATUNConfigurable(
            depth=4,
            use_ag=True,
            use_apb=True,
            d_model=hp["embed_dim"],
            nhead=hp["num_heads"],
            num_layers=hp["num_layers"],
            dim_feedforward=hp["hidden_dim"],
            dropout=hp["dropout"],
        )
    if variant == "maxvit3d":
        return MaxViT3DTiny(dropout=hp["dropout"])
    raise ValueError(f"Unknown variant: {variant}")


class BrainAgeTrainer:
    def __init__(self, hyperparameters: Dict, env: lmdb.Environment, fold_num: int, accelerator: Accelerator):
        self.hp = dict(hyperparameters)
        self.env = env
        self.fold_num = fold_num
        self.accelerator = accelerator
        self.start_epoch = 0
        self.best_metrics = {
            "mae": float("inf"),
            "mse": float("inf"),
            "r": 0.0,
            "r2": 0.0,
            "epoch": 0,
            "all_preds": None,
            "all_ages": None,
        }
        self.hp["experiment_name"] = f"{self.hp['base_experiment_name']}_fold{fold_num}"
        self._setup_logging()

        self.model = build_model_variant(self.hp["variant"], self.hp)
        self.criterion = nn.MSELoss()
        self.l1_loss = nn.L1Loss()
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.hp["learning_rate"],
            weight_decay=self.hp["weight_decay"],
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=0.95,
            patience=5,
            threshold=0.01,
            threshold_mode="rel",
            min_lr=1e-7,
        )
        self.warmup_epochs = 5
        self.train_loader, self.val_loader = self._prepare_data()

        if self.hp.get("resume_from_checkpoint"):
            self._load_checkpoint(self.hp["resume_from_checkpoint"])

        (
            self.model,
            self.optimizer,
            self.train_loader,
            self.val_loader,
            self.scheduler,
        ) = self.accelerator.prepare(
            self.model, self.optimizer, self.train_loader, self.val_loader, self.scheduler
        )

    def _setup_logging(self) -> None:
        os.makedirs(self.hp["log_dir"], exist_ok=True)
        log_file = os.path.join(self.hp["log_dir"], f"training_{self.hp['experiment_name']}.log")
        logging.basicConfig(
            filename=log_file,
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(message)s",
            force=True,
        )

    def _save_checkpoint(self, epoch: int) -> None:
        if self.accelerator.is_main_process:
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": self.accelerator.get_state_dict(self.model),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict(),
                "best_metrics": self.best_metrics,
                "hp": self.hp,
            }
            path = os.path.join(self.hp["log_dir"], f"checkpoint_{self.hp['experiment_name']}.pth")
            torch.save(checkpoint, path)
            logging.info("Saved checkpoint at epoch %d to %s", epoch + 1, path)

    def _load_checkpoint(self, checkpoint_path: str) -> None:
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        self.start_epoch = ckpt["epoch"] + 1
        self.best_metrics = ckpt["best_metrics"]

    def _prepare_data(self):
        ds_cls = MyDataseT1w_4to1 if self.hp["variant"] == "atun_s" else MyDataseT1w

        def _make_loader(csv_path: str, aug: bool, shuffle: bool, drop_last: bool):
            ds = ds_cls(csv_path, self.env, train=aug, shape=self.hp["reshape"])
            return DataLoader(
                ds,
                batch_size=self.hp["batch_size"],
                num_workers=self.hp["num_workers"],
                pin_memory=True,
                drop_last=drop_last,
                shuffle=shuffle,
            )

        train_csv = os.path.join(self.hp["split_dir"], f"train_{self.fold_num}.csv")
        val_csv = os.path.join(self.hp["split_dir"], f"val_{self.fold_num}.csv")
        return (
            _make_loader(train_csv, self.hp["augmentation"], shuffle=True, drop_last=True),
            _make_loader(val_csv, False, shuffle=False, drop_last=False),
        )

    def _train_epoch(self) -> float:
        self.model.train()
        total_loss = 0.0
        for imgs, age in tqdm(self.train_loader, disable=not self.accelerator.is_local_main_process):
            self.optimizer.zero_grad()
            imgs = imgs.float()
            age = age.float().view(-1)
            preds = self.model(imgs).float().view(-1)
            loss = self.criterion(preds, age)
            self.accelerator.backward(loss)
            self.optimizer.step()
            total_loss += loss.item()
        return total_loss / max(len(self.train_loader), 1)

    @torch.no_grad()
    def _validate(self) -> Dict:
        self.model.eval()
        all_preds, all_ages = [], []
        for imgs, age in self.val_loader:
            imgs = imgs.float()
            age = age.float().view(-1)
            preds = self.model(imgs).float().view(-1)
            g_preds, g_ages = self.accelerator.gather_for_metrics((preds, age))
            all_preds.append(g_preds.cpu().numpy())
            all_ages.append(g_ages.cpu().numpy())

        all_preds = np.concatenate(all_preds).reshape(-1)
        all_ages = np.concatenate(all_ages).reshape(-1)
        mse = float(np.mean((all_preds - all_ages) ** 2))
        mae = float(np.mean(np.abs(all_preds - all_ages)))
        ss_tot = float(np.sum((all_ages - np.mean(all_ages)) ** 2))
        r2 = float(1.0 - np.sum((all_ages - all_preds) ** 2) / ss_tot) if ss_tot > 0 else 0.0
        r_val = float(stats.pearsonr(all_preds, all_ages)[0]) if len(all_preds) > 1 else 0.0
        return {
            "mse": mse,
            "mae": mae,
            "r2": r2,
            "r": r_val,
            "all_preds": all_preds,
            "all_ages": all_ages,
        }

    def train(self) -> Dict:
        for epoch in range(self.start_epoch, self.hp["epochs"]):
            if epoch < self.warmup_epochs:
                lr = self.hp["learning_rate"] * (epoch + 1) / self.warmup_epochs
                self.optimizer.param_groups[0]["lr"] = lr
                train_loss = self._train_epoch()
                val_metrics = self._validate()
            else:
                train_loss = self._train_epoch()
                val_metrics = self._validate()
                self.scheduler.step(val_metrics["mse"])
                lr = self.optimizer.param_groups[0]["lr"]

            if self.accelerator.is_main_process:
                msg = (
                    f"Fold {self.fold_num} Epoch {epoch + 1}/{self.hp['epochs']} | "
                    f"LR: {lr:.2e} | Train MSE: {train_loss:.4f} | "
                    f"Val MSE: {val_metrics['mse']:.4f} | MAE: {val_metrics['mae']:.3f} | "
                    f"r: {val_metrics['r']:.4f} | R2: {val_metrics['r2']:.4f}"
                )
                self.accelerator.print(msg)
                logging.info(msg)

                if val_metrics["mae"] < self.best_metrics["mae"]:
                    self.best_metrics = {
                        "epoch": epoch + 1,
                        "mae": val_metrics["mae"],
                        "mse": val_metrics["mse"],
                        "r": val_metrics["r"],
                        "r2": val_metrics["r2"],
                        "all_preds": val_metrics["all_preds"],
                        "all_ages": val_metrics["all_ages"],
                    }
                    self._save_checkpoint(epoch)

        return self.best_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage-1 5-fold brain-age pretraining (Section 2.6)")
    parser.add_argument(
        "--variant",
        type=str,
        default="atun_s",
        choices=["atun_o", "atun_s", "baseline", "ag_only", "apb_only", "depth3", "depth4", "maxvit3d"],
    )
    parser.add_argument("--lmdb-path", type=str, required=True, help="Path to Stage-1 healthy corpus LMDB")
    parser.add_argument("--split-dir", type=str, required=True, help="Directory with train_{1..5}.csv and val_{1..5}.csv")
    parser.add_argument("--log-dir", type=str, default="./training_logs")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--lr", type=float, default=7e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--augmentation", action="store_true")
    parser.add_argument("--seed", type=int, default=3407)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    hp = {
        "variant": args.variant,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "embed_dim": 32,
        "num_heads": 8,
        "num_layers": 6,
        "hidden_dim": 512,
        "dropout": args.dropout,
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "log_dir": args.log_dir,
        "split_dir": args.split_dir,
        "base_experiment_name": args.variant,
        "augmentation": args.augmentation,
        "reshape": (91, 109, 91),
        "resume_from_checkpoint": None,
    }

    lmdb_env = lmdb.open(args.lmdb_path, readonly=True, lock=False, readahead=False, meminit=False)
    accelerator = Accelerator(split_batches=True)

    fold_metrics = []
    for fold in range(1, 6):
        accelerator.print(f"\n=== Stage-1 {args.variant} Fold {fold}/5 ===")
        trainer = BrainAgeTrainer(hp, lmdb_env, fold_num=fold, accelerator=accelerator)
        fold_metrics.append(trainer.train())

    if accelerator.is_main_process:
        for key in ("mae", "mse", "r", "r2"):
            vals = [m[key] for m in fold_metrics]
            accelerator.print(f"{key.upper()}: {np.mean(vals):.4f} ± {np.std(vals, ddof=1):.4f}")


if __name__ == "__main__":
    main()
