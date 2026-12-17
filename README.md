# PMF gene-expression analysis

Reproducible code for a two-stage study of primary myelofibrosis (PMF):
select a compact gene signature, then classify PMF vs. healthy controls with
deep learning. The two stages are independent, self-contained projects that
share the same 88-sample cohort and the same 43 genes.

```
PMF/
├── gene_selection/   Stage 1 — multi-model gene selection + validation plots
└── prediction/       Stage 2 — DNN / CNN1D / TabResNet classification
```

## How the stages connect

| | Stage 1: `gene_selection` | Stage 2: `prediction` |
| --- | --- | --- |
| Goal | Pick disease-promoted genes from a wide matrix | Classify PMF vs. control from the selected genes |
| Data | `data/cohort.xlsx` | `data/cohort.xlsx` |
| Method | 8 ML selectors + consensus vote + Mann-Whitney validation | 5-fold CV × 10 seeds, 3 networks, early stopping |
| Entry point | `src/select_genes.py`, `src/plot_validation.py` | `src/run.py` |
| Docs | [README](gene_selection/README.md) | [README](prediction/README.md) |

## Quick start

Each project has its own `requirements.txt` and path-independent scripts.
Install and run from within the relevant folder:

```sh
# Stage 1
cd gene_selection
python -m pip install -r requirements.txt
python src/select_genes.py
python src/plot_validation.py

# Stage 2
cd ../prediction
python -m pip install -r requirements.txt
python src/run.py --data data/cohort.xlsx --output results
```

Pre-generated results are committed under each project's `results/` directory,
so figures and tables can be inspected without retraining. See each project's
README for inputs, hyperparameters, outputs and the full training protocol.

## Code conventions

- All source is Python 3 and documented in English.
- Chinese strings that remain in `prediction/doc/` are bilingual report content
  (reviewer responses and figure legends), not code comments.
- Paths are resolved relative to each project root, so scripts run from any
  working directory.
- Computation logic is preserved verbatim from the original analysis scripts to
  keep published results reproducible; changes are limited to structure,
  naming, documentation and path handling.
