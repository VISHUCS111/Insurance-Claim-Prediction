# PRCP-1010 – Insurance Claim Prediction

## Project overview
This project develops and evaluates machine-learning models for binary insurance-claim prediction using the Porto Seguro dataset.

**Important dataset clarification:** The assignment wording refers to predicting insurance product purchases, while the supplied Porto Seguro dataset is structured for insurance claim prediction. The modelling in this notebook therefore predicts the `target` claim label, not product purchase.

## Objective
- Inspect and prepare the insurance dataset.
- Investigate the imbalanced target distribution.
- Compare classification models and imbalance-handling approaches.
- Select a decision threshold using validation data.
- Evaluate shortlisted models on an untouched test split.

## Dataset
The training CSV contains 595,212 rows and 59 columns:
- `id`: record identifier; excluded from model features.
- `target`: binary target (0 = no claim, 1 = claim, as interpreted for this project).
- 57 input features, grouped by the anonymised prefixes `ps_ind`, `ps_reg`, `ps_car`, and `ps_calc`.

The dataset contains anonymised feature names. Their exact business definitions are not provided.

The dataset is not included in this documentation bundle. Place the authorised `train.csv` file in the project's `Data/` folder. Follow the dataset provider's terms and your course's submission rules before redistributing it.

## Target imbalance
- Class 0: 573,518 records (96.36%)
- Class 1: 21,694 records (3.64%)

Because of this imbalance, accuracy alone is not sufficient. Precision, recall, F1-score, ROC-AUC, PR-AUC and confusion matrices were considered.

## Work completed
1. Loaded and inspected the dataset.
2. Checked missing values, duplicates, identifier uniqueness and `-1` sentinel values.
3. Identified numerical, categorical and binary feature groups.
4. Created stratified 80% training, 10% validation and 10% test splits.
5. Built preprocessing with median imputation for numerical sentinel values, scaling, one-hot encoding and binary passthrough.
6. Compared Logistic Regression, Random Forest variants, XGBoost, LightGBM and CatBoost.
7. Experimented with class weighting, Random Oversampling, SMOTE and SMOTENC.
8. Tuned classification thresholds using validation data.
9. Evaluated CatBoost and LightGBM on the held-out test split.

## Main test results

| Metric | CatBoost | LightGBM |
|---|---:|---:|
| Accuracy | 0.8841 | 0.8806 |
| Precision | 0.0826 | 0.0814 |
| Recall | 0.2157 | 0.2212 |
| F1-score | 0.1195 | 0.1190 |
| ROC-AUC | 0.6437 | 0.6382 |
| PR-AUC | 0.0690 | 0.0684 |

CatBoost was selected as the preferred candidate based on its slightly higher test F1-score, ROC-AUC and PR-AUC. LightGBM had slightly higher recall.

**Selected CatBoost threshold:** approximately `0.617402` (selected using the validation set).

## Important limitations
- Predictive performance is modest; this model should not be described as production-ready.
- The selected threshold reflects the validation data and may need reassessment when operating conditions change.
- Sampling was applied only to training data; validation and test data retained the original class distribution.
- SMOTE was tested after one-hot encoding, which can create fractional categorical indicator values. SMOTENC was also tested as a categorical-aware alternative.
- CatBoost was trained on one-hot encoded features; its native categorical-feature handling was not evaluated.
- The assignment wording and dataset prediction target do not fully match; this is disclosed above.

## Project structure (recommended)
```text
PRCP-1010-InsClaimPred/
├── Data/
│   └── train.csv
├── Models/
│   └── insurance_claim_catboost.pkl
├── IC_01.ipynb
├── README.md
├── requirements.txt
└── Insurance_Claim_Prediction_Report.docx
```

The model file is optional if the course submission instructions do not require a saved model. Do not include private credentials, temporary files, or datasets you are not permitted to redistribute.

## Setup
Use Python with the packages listed in `requirements.txt`.

```bash
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Open the notebook in VS Code or Jupyter and run the cells in order. Update the dataset path in the notebook if your folder location differs.

## Reproducibility
The project used `random_state=42` for the main split and model experiments. The notebook is the primary record of the complete workflow, code, and outputs.
