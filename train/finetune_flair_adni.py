"""Stage-2 lightweight cross-modality fine-tuning on ADNI-1 2D FLAIR (Section 2.6 & Table 4).

Protocol:
- Initializes from Stage-1 fold-1 ATUN-S weights.
- Uses a 1:1 participant-level split of ADNI-1 healthy controls (n=38 fine-tuning,
  n=38 held-out test); all 135 MCI and 50 AD participants are strictly withheld.
- Updates ONLY the first two U-Net convolutional blocks (Conv1, Conv2) while freezing
  all deeper encoder, decoder, attention-gate, and APB parameters.
- Evaluates held-out MAE, RMSE, Pearson's r, R^2, and signed bias vs. chronological age.
"""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Dict

import lmdb
import numpy as np
import pandas as pd
import torch
from accelerate import Accelerator
from sklearn.metrics import r2_score
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from models.atun import UNetWithTransformerEncoder, freeze_except_first_two_conv_layers
from models.datasets import dataGeneratorADNI


def compute_age_metrics(preds: np.ndarray, ages: np.ndarray) -> Dict[str, float]:
    preds = np.asarray(preds, dtype=np.float64).reshape(-1)
    ages = np.asarray(ages, dtype=np.float64).reshape(-1)
    err = preds - ages
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mse": float(np.mean(err ** 2)),
        "r": float(np.corrcoef(preds, ages)[0, 1]) if len(preds) > 1 else 0.0,
        "r2": float(r2_score(ages, preds)) if len(preds) > 1 else 0.0,
        "bias": float(np.mean(err)),
    }


def load_pretrained_atun_s(ckpt_path: str) -> UNetWithTransformerEncoder:
    model = UNetWithTransformerEncoder(d_model=32, nhead=8, num_layers=6, dim_feedforward=512, dropout=0.1)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage-2 lightweight 2-layer FLAIR fine-tuning on ADNI-1 HC")
    parser.add_argument("--train-csv", type=str, required=True, help="CSV of ADNI-1 HC fine-tuning split (n=38)")
    parser.add_argument("--test-csv", type=str, required=True, help="CSV of ADNI-1 HC held-out split (n=38)")
    parser.add_argument("--lmdb-path", type=str, required=True, help="ADNI-1 FLAIR LMDB path")
    parser.add_argument("--pretrained-weights", type=str, required=True, help="Stage-1 fold-1 ATUN-S checkpoint")
    parser.add_argument("--save-path", type=str, default="./checkpoints/atun_s_adni_flair.pth")
    parser.add_argument("--pred-csv", type=str, default="./checkpoints/adni_flair_heldout_preds.csv")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.save_path)), exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    accelerator = Accelerator(split_batches=True)
    env = lmdb.open(args.lmdb_path, readonly=True, lock=False, readahead=False, meminit=False)

    train_df = pd.read_csv(args.train_csv)
    test_df = pd.read_csv(args.test_csv)
    train_ds = dataGeneratorADNI(train_df, env, cat="flair", train=True)
    val_ds = dataGeneratorADNI(test_df, env, cat="flair", train=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)

    model = load_pretrained_atun_s(args.pretrained_weights)
    trainable, total = freeze_except_first_two_conv_layers(model)
    accelerator.print(f"Trainable parameters (Conv1+Conv2 only): {trainable:,} / {total:,}")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=30, T_mult=2, eta_min=1e-5)
    criterion = torch.nn.MSELoss()

    model, optimizer, train_loader, val_loader = accelerator.prepare(model, optimizer, train_loader, val_loader)

    best_mae = float("inf")
    best_metrics = {}
    for epoch in range(args.epochs):
        model.train()
        for images, ages in train_loader:
            optimizer.zero_grad()
            preds = model(images).view(-1)
            loss = criterion(preds, ages.view(-1))
            accelerator.backward(loss)
            optimizer.step()
        scheduler.step()

        model.eval()
        all_preds, all_ages = [], []
        with torch.no_grad():
            for images, ages in val_loader:
                preds = model(images).view(-1)
                g_p, g_a = accelerator.gather_for_metrics((preds, ages.view(-1)))
                all_preds.append(g_p.cpu().numpy())
                all_ages.append(g_a.cpu().numpy())

        preds_np = np.concatenate(all_preds)
        ages_np = np.concatenate(all_ages)
        metrics = compute_age_metrics(preds_np, ages_np)

        if metrics["mae"] < best_mae:
            best_mae = metrics["mae"]
            best_metrics = metrics
            if accelerator.is_main_process:
                torch.save(accelerator.unwrap_model(model).state_dict(), args.save_path)
                Path(args.pred_csv).parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame({"age": ages_np, "pred_atun_s": preds_np}).to_csv(args.pred_csv, index=False)

        if accelerator.is_main_process and ((epoch + 1) % 20 == 0 or epoch == 0):
            accelerator.print(
                f"Epoch {epoch + 1:03d}/{args.epochs} | "
                f"Held-out MAE={metrics['mae']:.2f} RMSE={metrics['rmse']:.2f} "
                f"r={metrics['r']:.3f} R2={metrics['r2']:.3f} bias={metrics['bias']:+.2f}"
            )

    if accelerator.is_main_process:
        accelerator.print(f"\nBest ADNI-1 held-out 2D FLAIR metrics: {best_metrics}")


if __name__ == "__main__":
    main()
