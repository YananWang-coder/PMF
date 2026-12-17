"""Settings for the PMF classification analysis.

Paths resolve relative to the project root (the parent of ``src/``), so the
scripts work from any current working directory.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DATA_PATH = ROOT / "data" / "cohort_43genes.xlsx"

# Label header is the Chinese string used in the input workbook. It is data,
# not a comment, and must match the file exactly.
LABEL_COL = "0健康/1疾病"
DL_K_FOLDS = 5
DL_BATCH_SIZE = 16

CURVE_MODELS = {
    "TabResNet": {"hidden_dim": 16, "layer_norm": True, "dropout": 0.35, "input_dropout": 0.5},
    "DNN": {"hidden": [24, 12], "layer_norm": True, "dropout": 0.30, "input_dropout": 0.5},
    "CNN1D": {"out_channels": 12, "kernel_size": 3, "dropout": 0.30, "input_dropout": 0.0},
}
CURVE_EPOCHS = 60
CURVE_WEIGHT_DECAY = 0.001
CURVE_LR = 0.003
CURVE_SEEDS = tuple(range(10))

PLATEAU_WINDOW = 5
PLATEAU_TOLERANCE = 0.005
PLATEAU_PATIENCE = 3
PLATEAU_MIN_EPOCHS = 20
PLATEAU_MAX_EPOCHS = 100

