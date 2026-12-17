from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "cohort_43genes.xlsx"
RESULTS = ROOT / "results"

RANDOM_STATE = 42
TOP_K_PER_MODEL = 15

# Enable or disable individual selectors without editing the pipeline.
ENABLE_MODELS = {
    "LASSO": True,
    "ElasticNet": True,
    "LinearSVC": True,
    "RandomForest": True,
    "GradientBoosting": True,
    "ExtraTrees": True,
    "AdaBoost": True,
    "RFE": True,
}

TARGET_GENES = ["ACTR3", "CHST2", "CX3CR1", "MTSS1", "SPN"]

GROUP_COLORS = {"Healthy (0)": "#2878b5", "Disease (1)": "#c82423"}
