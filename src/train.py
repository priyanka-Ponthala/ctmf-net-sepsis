"""Generic trainer for sequence models (GRU-D now, CTMF-Net later).

    python -m src.train --model gru_d --scenario main            # full run (Colab GPU)
    python -m src.train --model gru_d --scenario main --quick    # 500 patients, 2 epochs

Every model receives a padded batch dict (see dataset.py) and returns one
logit per hour. Protocol, identical for all models:
  train (focal or weighted BCE loss, optional EMA of weights) -> early stop on
  validation AUPRC -> reload best
  checkpoint -> threshold on VAL (Utility) -> score TEST once -> save_run().
"""
import argparse
import copy
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader

from src.dataset import PatientDataset, collate, patient_sampler
from src.evaluate import ROOT, choose_threshold, save_run
from src.models.ctmf_net import CTMFNet
from src.models.gru_d import GRUD

MODELS = {"gru_d": GRUD, "ctmf_net": CTMFNet}
ABLATION_ARGS = ("branch", "fusion", "no_mask", "no_gap", "window")   # CTMF-Net only


def build_model(args):
    if args.model == "ctmf_net":
        return CTMFNet(branch=args.branch, fusion=args.fusion, use_mask=not args.no_mask,
                       use_gap=not args.no_gap, window=args.window)
    return MODELS[args.model]()


def run_name(args) -> str:
    """Unique name per variant, so checkpoints / predictions never overwrite each other,
    e.g. ctmf_net, ctmf_net_clinical, ctmf_net_concat_w12, gru_d_lr5e-4_quick."""
    parts = [args.model]
    if args.model == "ctmf_net":
        parts += [args.branch] if args.branch != "both" else []
        parts += ["concat"] if args.fusion == "concat" else []
        parts += ["nomask"] if args.no_mask else []
        parts += ["nogap"] if args.no_gap else []
        parts += [f"w{args.window}"] if args.window else []
    parts += [args.tag] if args.tag else []
    parts += ["quick"] if args.quick else []
    return "_".join(parts)


CKPT_DIR = ROOT / "checkpoints"


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def focal_loss(logits, labels, valid, alpha: float = 0.25, gamma: float = 2.0):
    """Focal loss per hour, averaged over REAL hours only (valid = pad_mask).
    (1 - p_t)^gamma shrinks the loss of easy, confident hours so training
    focuses on the hard ones; alpha balances positives vs negatives."""
    bce = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    p = torch.sigmoid(logits)
    p_t = p * labels + (1 - p) * (1 - labels)            # probability of the TRUE class
    a_t = alpha * labels + (1 - alpha) * (1 - labels)
    loss = a_t * (1 - p_t) ** gamma * bce
    return (loss * valid).sum() / valid.sum()


def bce_loss(logits, labels, valid, pos_weight: float):
    """Weighted BCE per hour, averaged over REAL hours only. pos_weight = how much
    more a septic hour counts than a non-septic one (like class_weight in LR)."""
    pw = torch.tensor(pos_weight, device=logits.device)
    loss = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pw, reduction="none")
    return (loss * valid).sum() / valid.sum()


def sampled_pos_weight(ds, sampler) -> float:
    """negative hours / positive hours, as the patient sampler will draw them
    (expected value from the sampling weights, so no random numbers are used)."""
    w = sampler.weights.numpy()
    pos = np.array([ds.arrays["labels"][s:e].sum() for s, e in ds.slices])
    return float((w * (ds.lengths - pos)).sum() / (w * pos).sum())


class EMA:
    """Exponential moving average of the weights: after every step
        shadow = decay * shadow + (1 - decay) * weights.
    The shadow copy averages out step-to-step noise (decay 0.999 ~ last 1000 steps);
    we validate and checkpoint the shadow copy, not the raw weights."""

    def __init__(self, model, decay: float):
        self.decay = decay
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for shadow, p in zip(self.model.parameters(), model.parameters()):
            shadow.lerp_(p, 1 - self.decay)          # shadow + (1-decay) * (p - shadow)
        for shadow, b in zip(self.model.buffers(), model.buffers()):
            shadow.copy_(b)


def to_device(batch: dict, device) -> dict:
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def train_epoch(model, loader, optimizer, device, loss_fn, ema=None) -> float:
    model.train()
    total = 0.0
    for batch in loader:
        batch = to_device(batch, device)
        loss = loss_fn(model(batch), batch["labels"], batch["pad_mask"])
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # avoid exploding RNN gradients
        optimizer.step()
        if ema:
            ema.update(model)
        total += loss.item()
    return total / len(loader)


@torch.no_grad()
def predict(model, loader, device) -> pd.DataFrame:
    """Hour-level prediction table (real hours only) in evaluate.py's format."""
    model.eval()
    rows = []
    for batch in loader:
        prob = torch.sigmoid(model(to_device(batch, device))).cpu().numpy()
        valid = batch["pad_mask"].numpy().astype(bool)
        lengths = valid.sum(1)
        rows.append(pd.DataFrame({
            "patient_id": np.repeat(batch["patient_id"], lengths),
            "hour": batch["hour"].numpy()[valid],
            "label": batch["labels"].numpy()[valid].astype(int),
            "prob": prob[valid]}))
    return pd.concat(rows, ignore_index=True)


def eval_loader(ds, batch_size):
    # Sorting patients by stay length keeps padding (wasted compute) small.
    return DataLoader(ds, batch_size=batch_size, sampler=np.argsort(ds.lengths).tolist(), collate_fn=collate)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--scenario", default="main", choices=["main", "cross_hospital"])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patients_per_epoch", type=int, default=8000)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="", help="suffix for the run name, e.g. lr5e-4 (keeps files apart)")
    ap.add_argument("--quick", action="store_true", help="500 patients per part, 2 epochs (smoke test)")
    ap.add_argument("--loss", default="focal", choices=["focal", "bce"])
    ap.add_argument("--ema", type=float, default=None, help="EMA decay of the weights, e.g. 0.999")
    # CTMF-Net ablation switches (E2)
    ap.add_argument("--branch", default="both", choices=["both", "clinical", "missing"])
    ap.add_argument("--fusion", default="gate", choices=["gate", "concat"])
    ap.add_argument("--no_mask", action="store_true", help="hide masks from the pattern branch")
    ap.add_argument("--no_gap", action="store_true", help="hide time gaps from the pattern branch")
    ap.add_argument("--window", type=int, default=None, help="only the last N hours of history")
    args = ap.parse_args()
    if args.quick:
        args.epochs, args.patients_per_epoch, args.n_boot = 2, 500, 50

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(os.cpu_count())           # use every CPU thread (default is fewer)
    name = run_name(args)
    limit = 500 if args.quick else None

    t0 = time.time()
    train_ds, val_ds, test_ds = (PatientDataset(args.scenario, p, limit, args.seed) for p in ("train", "val", "test"))
    print(f"device={device} (threads={torch.get_num_threads()}) | patients train/val/test = {len(train_ds)}/{len(val_ds)}/{len(test_ds)} "
          f"| data loaded in {time.time() - t0:.0f}s")

    sampler = patient_sampler(train_ds, args.patients_per_epoch, seed=args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, collate_fn=collate, sampler=sampler)
    val_loader, test_loader = eval_loader(val_ds, args.batch_size), eval_loader(test_ds, args.batch_size)

    model = build_model(args).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model={name} | parameters={n_params:,}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if args.loss == "bce":
        pos_weight = sampled_pos_weight(train_ds, sampler)
        loss_fn = lambda logits, y, valid: bce_loss(logits, y, valid, pos_weight)
        print(f"loss=bce | pos_weight={pos_weight:.1f} (negative/positive hours as sampled)")
    else:
        pos_weight, loss_fn = None, focal_loss
    ema = EMA(model, args.ema) if args.ema else None

    CKPT_DIR.mkdir(exist_ok=True)
    ckpt = CKPT_DIR / f"{name}_{args.scenario}.pt"
    best_auprc, best_epoch, waited = -1.0, 0, 0
    for epoch in range(1, args.epochs + 1):
        t = time.time()
        loss = train_epoch(model, train_loader, optimizer, device, loss_fn, ema)
        eval_model = ema.model if ema else model         # with --ema, judge and save the averaged weights
        val = predict(eval_model, val_loader, device)
        auprc = average_precision_score(val["label"], val["prob"])
        improved = auprc > best_auprc
        if improved:
            best_auprc, best_epoch, waited = auprc, epoch, 0
            torch.save({"model": eval_model.state_dict(), "epoch": epoch, "val_auprc": auprc, "args": vars(args)}, ckpt)
        else:
            waited += 1
        print(f"epoch {epoch:3d} | loss {loss:.5f} | val AUPRC {auprc:.4f}{' *' if improved else ''} "
              f"| {time.time() - t:.0f}s")
        if waited >= args.patience:
            print(f"early stopping: no improvement for {args.patience} epochs")
            break

    # Reload the best epoch, then the same evaluation protocol as every other model.
    model.load_state_dict(torch.load(ckpt, map_location=device)["model"])
    val_pred, test_pred = predict(model, val_loader, device), predict(model, test_loader, device)
    threshold, val_utility = choose_threshold(val_pred)
    skip = ("model", "scenario", "n_boot") + (ABLATION_ARGS if args.model != "ctmf_net" else ())
    settings = {k: v for k, v in vars(args).items() if k not in skip}
    settings.update(pos_weight=round(pos_weight, 2) if pos_weight else None, best_epoch=best_epoch, best_val_auprc=round(best_auprc, 4), parameters=n_params)
    runs_csv = ROOT / "results" / ("runs_quick.csv" if args.quick else "runs.csv")
    m = save_run(name, args.scenario, settings, threshold, test_pred, val_pred, args.n_boot, runs_csv)

    print(f"\nbest epoch {best_epoch} (val AUPRC {best_auprc:.4f}) | threshold {threshold:.2f} "
          f"(val Utility {val_utility:.4f})")
    print("TEST: " + " | ".join(f"{k} {m[k]:.4f}" for k in ("auroc", "auprc", "utility", "precision", "recall", "f1")))
    print("95% CI: " + json.dumps({k: [round(v, 4) for v in m[k]] for k in ("auroc_ci", "auprc_ci", "utility_ci")}))
    print(f"total time {time.time() - t0:.0f}s | checkpoint {ckpt.relative_to(ROOT)} | row -> {runs_csv.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
