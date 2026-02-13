# Lung Disease Classification (Intro to AI Practical Skills Assessment)

This repository contains a reproducible machine learning pipeline for multi-class lung disease classification using the `lung_disease_v1.csv` dataset.

## What’s inside
- **Notebook**: `notebooks/lung_disease_assignment.ipynb` (step-by-step EDA → preprocessing → 5+ models → evaluation → tuning → interpretation)
- **Script**: `src/train_and_evaluate.py` (command-line runnable pipeline)
- **Outputs**: saved to `outputs/` (plots + metrics tables)

## Quick start

### 1) Create a virtual environment (recommended)
```bash
python -m venv .venv
# macOS / Linux:
source .venv/bin/activate
# Windows:
# .venv\Scripts\activate
```

### 2) Install dependencies
```bash
pip install -r requirements.txt
```

### 3) Put the dataset in `data/`
- Save `lung_disease_v1.csv` into the `data/` folder.

Then run:
```bash
python src/train_and_evaluate.py --data_path data/lung_disease_v1.csv
```

Outputs (plots + metrics) will appear in `outputs/`.

## Notes
- The pipeline uses **ColumnTransformer + Pipeline** to avoid data leakage.
- Evaluation includes **Accuracy, Precision/Recall/F1 (macro)**, confusion matrix and ROC (one-vs-rest).
- Interpretation uses **Permutation Feature Importance** for the best-performing model.
