"""Run stratified cross-validation and export training metrics and confusion counts.

Example: python run.py --data path/to/cohort.xlsx --output results
Input: one binary label column (see config.py) and 43 numeric gene columns.
"""
import argparse
from pathlib import Path
import pandas as pd

import config as cfg


def check_results(output):
    data = Path(output) / "data"
    runs = pd.read_csv(data / "history.csv")
    scores = pd.read_csv(data / "seed_metrics.csv")
    matrices = pd.read_csv(data / "confusion_matrices.csv")
    if not matrices[["model","seed","epoch"]].equals(scores[["model","seed","epoch"]]):
        raise ValueError("Confusion counts and scores do not match")
    if not ((matrices.TN + matrices.FP == 37) & (matrices.FN + matrices.TP == 51)).all():
        raise ValueError("Expected 37 controls and 51 PMF samples per seed")
    for name in cfg.CURVE_MODELS:
        group = scores[scores.model == name]
        if sorted(group.seed) != list(cfg.CURVE_SEEDS):
            raise ValueError(f"Unexpected seed set for {name}")
        paths = runs[runs.model == name]
        if not group.epoch.eq(paths.epoch.max()).all():
            raise ValueError(f"Stopping epoch mismatch for {name}")
        final = paths[paths.epoch == paths.epoch.max()].groupby("seed")
        # StratifiedKFold assigns the extra samples to the first folds.
        size, extra = divmod(88, cfg.DL_K_FOLDS)
        cm = matrices[matrices.model == name].set_index("seed")
        for seed, rows in final:
            sizes = size + (rows.fold <= extra).astype(int)
            correct = (rows.val_acc * sizes).round().sum()
            if correct != cm.loc[seed,"TN"] + cm.loc[seed,"TP"]:
                raise ValueError(f"Inconsistent predictions for {name}, seed {seed}")
        for field in ["train_loss","val_loss","train_acc","val_acc"]:
            if (final[field].mean() - group.set_index("seed")[field]).abs().max() > 1e-7:
                raise ValueError(f"Mismatch for {name} {field}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=cfg.DATA_PATH)
    parser.add_argument("--output", type=Path, default=cfg.RESULTS)
    parser.add_argument("--check-only", action="store_true", help="Check saved predictions without training")
    args = parser.parse_args()
    if not args.check_only:
        from train import evaluate
        evaluate(args.data, args.output)
    check_results(args.output)
    print("Verified model results in", args.output / "data")
