"""Train synchronized fivefold models and evaluate held-out predictions."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold

import config as cfg
from sklearn.metrics import confusion_matrix, roc_auc_score
import models

METRICS = ["train_loss", "val_loss", "train_acc", "val_acc"]


def tensors(x, y, tr, va):
    scaler = StandardScaler().fit(x[tr])
    return (torch.tensor(scaler.transform(x[tr]), dtype=torch.float32), y[tr],
            torch.tensor(scaler.transform(x[va]), dtype=torch.float32), y[va])


def trajectory(name, seed, fold, data, limit, params=None):
    xt, yt, xv, yv = data
    torch.manual_seed(seed)
    params = params or cfg.CURVE_MODELS[name]
    model = nn.Sequential(nn.Dropout(params["input_dropout"]),
                          getattr(models, name)(xt.shape[1], params))
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.CURVE_LR,
                                 weight_decay=cfg.CURVE_WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.CURVE_EPOCHS, eta_min=cfg.CURVE_LR / 10)
    ce = nn.CrossEntropyLoss()
    torch.manual_seed(1000 + fold)
    batches = torch.Generator().manual_seed(2000 + fold)
    # Keep this run's dropout stream independent when multiple runs advance
    # one epoch at a time. The learning rate stays at its floor after T_max.
    rng_state = torch.get_rng_state()
    for epoch in range(1, limit + 1):
        torch.set_rng_state(rng_state)
        model.train()
        for idx in torch.randperm(len(xt), generator=batches).split(cfg.DL_BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            xb = xt[idx]
            ce(model(xb), yt[idx]).backward()
            optimizer.step()
        if epoch <= cfg.CURVE_EPOCHS:
            schedule.step()
        rng_state = torch.get_rng_state()
        model.eval()
        with torch.no_grad():
            v = model(xv)
            val_loss = ce(v, yv).item()
            t = model(xt)
            prob = v.softmax(1)[:, 1].numpy()
            row = (epoch, ce(t, yt).item(), val_loss, (t.argmax(1) == yt).float().mean().item(),
                   (v.argmax(1) == yv).float().mean().item())
        yield row, prob, v.argmax(1).numpy()


def stable(losses):
    w = cfg.PLATEAU_WINDOW
    if len(losses) < max(2*w, cfg.PLATEAU_MIN_EPOCHS):
        return False
    change = np.mean(losses[-w:]) - np.mean(losses[-2*w:-w])
    return abs(change) <= cfg.PLATEAU_TOLERANCE


def run_model(job):
    name, x, labels, params = job
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    y = torch.tensor(labels, dtype=torch.long)
    splits = StratifiedKFold(cfg.DL_K_FOLDS, shuffle=True, random_state=42)
    runs = []
    held_out = {}
    for fold, (tr, va) in enumerate(splits.split(x, labels), 1):
        held_out[fold] = va
        data = tensors(x, y, tr, va)
        for seed in cfg.CURVE_SEEDS:
            runs.append((fold, seed, trajectory(name, seed, fold, data, cfg.PLATEAU_MAX_EPOCHS, params)))
    train, val, rows = [], [], []
    streak = 0
    for epoch in range(1, cfg.PLATEAU_MAX_EPOCHS + 1):
        batch, scores, classes = [], {}, {}
        for fold, seed, run in runs:
            row, scores[fold, seed], classes[fold, seed] = next(run)
            batch.append((name, fold, seed, *row))
        rows.extend(batch)
        train.append(np.mean([r[4] for r in batch]))
        val.append(np.mean([r[5] for r in batch]))
        if not np.isfinite([train[-1], val[-1]]).all():
            raise ValueError("Non-finite loss")
        # Only the decision uses window means. Keep the raw loss at every epoch.
        streak = streak + 1 if stable(val) and stable(train) else 0
        if streak >= cfg.PLATEAU_PATIENCE:
            break
    reason = "plateau" if streak >= cfg.PLATEAU_PATIENCE else "epoch limit"
    print(name, epoch, reason, train[-1], val[-1], flush=True)
    # Each sample contributes once per seed, from its own validation fold.
    stats, matrices = [], []
    for seed in cfg.CURVE_SEEDS:
        prob = np.full(len(labels), np.nan)
        pred = np.full(len(labels), -1, dtype=int)
        for fold, idx in held_out.items():
            prob[idx] = scores[fold, seed]
            pred[idx] = classes[fold, seed]
        if (pred < 0).any() or not np.isfinite(prob).all():
            raise ValueError("Incomplete out-of-fold predictions")
        counts = confusion_matrix(labels, pred, labels=[0, 1])
        matrices.append((name, seed, epoch, *counts.ravel()))
        stats.append((name, seed, epoch, reason, roc_auc_score(labels, prob)))
    return rows, stats, matrices


def evaluate(path=cfg.DATA_PATH, output=cfg.RESULTS):
    path = Path(path)
    frame = pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_excel(path)
    labels = frame.pop(cfg.LABEL_COL).to_numpy()
    x = frame.to_numpy(dtype=float)
    if not np.isfinite(x).all() or set(labels) != {0, 1}:
        raise ValueError("Expected finite expression values and binary labels")
    if x.shape != (88, 43) or int(labels.sum()) != 51:
        raise ValueError("Expected the 88-sample, 43-gene PMF cohort with 51 positive samples")
    jobs = [(name, x, labels, params) for name, params in cfg.CURVE_MODELS.items()]
    with ProcessPoolExecutor(max_workers=3) as pool:
        groups = list(pool.map(run_model, jobs))
    rows = [row for paths, _, _ in groups for row in paths]
    stats = [row for _, entries, _ in groups for row in entries]
    matrices = pd.DataFrame([row for _, _, cms in groups for row in cms],
                            columns=["model","seed","epoch","TN","FP","FN","TP"])
    history = pd.DataFrame(rows, columns=["model", "fold", "seed", "epoch", *METRICS])
    report = pd.DataFrame(stats, columns=["model", "seed", "epoch", "reason", "auc"])
    metrics = history.groupby(["model", "seed", "epoch"])[METRICS].mean().reset_index()
    report = report.merge(metrics, on=["model", "seed", "epoch"], validate="one_to_one")
    if len(report) != len(cfg.CURVE_MODELS) * len(cfg.CURVE_SEEDS):
        raise ValueError("Missing stopping-epoch records")
    out = Path(output) / "data"
    out.mkdir(exist_ok=True, parents=True)
    history.to_csv(out / "history.csv", index=False)
    report.to_csv(out / "seed_metrics.csv", index=False)
    matrices.to_csv(out / "confusion_matrices.csv", index=False)
    pd.DataFrame({"position":range(1, x.shape[1]+1), "gene":frame.columns}).to_csv(
        out / "gene_order.csv", index=False)
    print(report.groupby("model")[["auc", "val_acc"]].agg(["mean","std","min","max"]).T)
    return history


if __name__ == "__main__":
    evaluate()
