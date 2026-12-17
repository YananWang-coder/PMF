import os
import warnings
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from upsetplot import from_contents, plot as upset_plot

import config as cfg

warnings.filterwarnings("ignore")


def load_data(path):
    frame = pd.read_csv(path) if str(path).endswith(".csv") else pd.read_excel(path)
    y = frame.iloc[:, 0]
    x_raw = frame.iloc[:, 1:]
    return y, x_raw


def disease_promoted_genes(y, x_raw):
    mean_disease = x_raw[y == 1].mean()
    mean_healthy = x_raw[y == 0].mean()
    return x_raw.columns[mean_disease > mean_healthy].tolist()


def build_models():
    """Instantiate the eight feature selectors with fixed hyperparameters."""
    rs = cfg.RANDOM_STATE
    return {
        "LASSO": LogisticRegression(
            penalty="l1", C=5.0, solver="liblinear", random_state=rs, max_iter=2000
        ),
        "ElasticNet": LogisticRegression(
            penalty="elasticnet", l1_ratio=0.5, C=5.0, solver="saga",
            random_state=rs, max_iter=5000,
        ),
        "LinearSVC": LinearSVC(
            penalty="l1", dual=False, C=5.0, random_state=rs, max_iter=2000
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=100, random_state=rs
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=100, random_state=rs
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=100, random_state=rs
        ),
        "AdaBoost": AdaBoostClassifier(
            n_estimators=50, random_state=rs
        ),
        "RFE": RFE(
            estimator=LogisticRegression(C=5.0, max_iter=2000, random_state=rs),
            n_features_to_select=cfg.TOP_K_PER_MODEL,
        ),
    }


def model_importance(name, model):
    if name in ("LASSO", "ElasticNet", "LinearSVC"):
        return model.coef_[0].copy()
    if name == "RFE":
        importance = model.support_.astype(float)
        importance[model.support_] = np.abs(model.estimator_.coef_[0])
        return importance
    return model.feature_importances_


def rank_genes(x_scaled, y, gene_names, models):
    sets, tables = {}, {}
    sns.set_theme(style="whitegrid")
    for name, enabled in cfg.ENABLE_MODELS.items():
        if not enabled:
            continue
        print(f"Running model: {name}")
        model = models[name]
        model.fit(x_scaled, y)
        result = pd.DataFrame({"Gene": gene_names, "Importance": model_importance(name, model)})
        result["Abs_Importance"] = result["Importance"].abs()
        result = result[result["Abs_Importance"] > 0]
        result = result.sort_values("Abs_Importance", ascending=False).head(cfg.TOP_K_PER_MODEL)
        sets[name] = result["Gene"].tolist()
        tables[name] = result
        print(f"  {name}: selected {len(sets[name])} genes")
    return sets, tables


def save_barplots(tables, output_dir):
    for name, result in tables.items():
        if result.empty:
            continue
        plt.figure(figsize=(8, 5))
        sns.barplot(
            data=result, x="Abs_Importance", y="Gene", hue="Gene",
            palette="Reds_r", legend=False,
        )
        plt.title(f"{name} - Top Disease-Specific Genes", fontweight="bold")
        plt.xlabel("Absolute Feature Importance / Weight")
        plt.ylabel("")
        plt.tight_layout()
        plt.savefig(Path(output_dir) / f"{name}_barplot.png", dpi=300)
        plt.close()


def save_consensus(model_gene_sets, output_dir):
    columns = {name: list(genes) for name, genes in model_gene_sets.items()}
    votes = Counter(gene for genes in model_gene_sets.values() for gene in genes)
    columns["Consensus (by vote)"] = [
        f"{gene} (votes:{count})" for gene, count in votes.most_common()
    ]
    max_len = max(len(values) for values in columns.values())
    for key in columns:
        columns[key] += [np.nan] * (max_len - len(columns[key]))
    path = Path(output_dir) / "Disease_Genes_Consensus_Summary.xlsx"
    pd.DataFrame(columns).to_excel(path, index=False)
    print(f"Consensus table saved: {path}")
    return path


def save_upset(model_gene_sets, output_dir):
    if len(model_gene_sets) <= 1:
        return
    plt.figure(figsize=(12, 8))
    upset_plot(from_contents(model_gene_sets), show_counts=True, sort_by="cardinality")
    plt.title(
        "Intersection of Top Selected Disease Genes\n(Across Enabled ML Models)",
        pad=20, fontweight="bold", fontsize=14,
    )
    path = Path(output_dir) / "Models_Intersection_UpSetPlot.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"UpSet plot saved: {path}")


def run_analysis(data_path=cfg.DATA_PATH, output_dir=cfg.RESULTS):
    os.makedirs(output_dir, exist_ok=True)
    y, x_raw = load_data(data_path)
    promoted = disease_promoted_genes(y, x_raw)
    print(f"Total genes: {len(x_raw.columns)}; disease-promoted genes retained: {len(promoted)}")

    x = x_raw[promoted]
    x_scaled = StandardScaler().fit_transform(x)
    model_sets, tables = rank_genes(x_scaled, y, x.columns, build_models())
    save_barplots(tables, output_dir)
    save_consensus(model_sets, output_dir)
    save_upset(model_sets, output_dir)
    print("Gene-selection analysis complete.")


if __name__ == "__main__":
    run_analysis()
