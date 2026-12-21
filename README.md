# Breast Cancer Diagnosis using K-Nearest Neighbors (KNN)

A K-Nearest Neighbors classifier that predicts whether a breast tumor is **malignant** or **benign** from 30 cell-nucleus measurements, built with Python and scikit-learn. The notebook also tests whether SMOTE oversampling helps with the class imbalance.

> **Disclaimer:** This is a learning project. It is not a medical tool and must not be used for diagnosis.

## Overview

The notebook covers the full workflow: cleaning the data, handling skewed features with a Yeo-Johnson power transform, scaling, choosing K from the error rate, evaluating the model, and comparing results with and without SMOTE.

## Dataset

- **File:** `Cancer_Data.csv` (569 rows, 33 columns in the raw file)
- **Source:** Breast Cancer Wisconsin (Diagnostic) dataset (UCI repository, also on Kaggle). Download it and place it in the `data/` folder (see [data/README.md](data/README.md)).

| Column | Description |
|---|---|
| id | Patient identifier (dropped before modelling) |
| diagnosis | **Target**: M = malignant, B = benign |
| 30 feature columns | Mean, standard error (`_se`) and worst value of 10 nucleus measurements: radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension |
| Unnamed: 32 | Empty column in the raw CSV (dropped) |

Class balance: 357 benign (63%) and 212 malignant (37%).

## Workflow

1. **Load and inspect** the data; no missing values after dropping the empty `Unnamed: 32` column.
2. **Encode** the target: malignant → 0, benign → 1.
3. **Check skewness:** many `_se` and `_worst` features are strongly right-skewed (for example `area_se` has skewness 5.4).
4. **Fix skewness** with a Yeo-Johnson `PowerTransformer`; the highest remaining skewness is about 0.23.
5. **Scale** the features with `StandardScaler`.
6. **Split:** 80/20 train/test split (`random_state=42`), giving 455 training and 114 test rows.
7. **Choose K:** plot the error rate for K = 1 to 10 and pick K = 4 (lowest error, 3.5%).
8. **Evaluate** with accuracy, precision, recall and F1.
9. **SMOTE:** oversample the malignant class in the training set (169 → 286 samples) and retrain.

## Results

Both models use K = 4 and are evaluated on the same 114 test samples.

| Model | Accuracy | Malignant recall | Benign recall | Misclassified |
|---|---|---|---|---|
| KNN (baseline) | 0.9649 | 1.00 | 0.94 | 4 |
| KNN + SMOTE | 0.9561 | 1.00 | 0.93 | 5 |

Per-class precision is 0.91 (malignant) and 1.00 (benign) for the baseline, and 0.90 and 1.00 with SMOTE.

Key takeaways:
- Both models catch **every malignant case** in the test set (recall 1.00). All errors are benign tumors predicted as malignant, which is the safer kind of error.
- SMOTE did **not** improve results here. The imbalance (63/37) is mild, so the baseline was already good.

## Tech Stack

Python 3 · pandas · NumPy · Matplotlib · seaborn · scikit-learn · imbalanced-learn · Jupyter / Google Colab

## Getting Started

```bash
# 1. Clone the repository
git clone https://github.com/yashraj195/knn-breast-cancer-classification.git
cd knn-breast-cancer-classification

# 2. (Optional) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add the dataset to data/Cancer_Data.csv

# 5. Launch the notebook
jupyter notebook notebooks/KNN_ass.ipynb
```

> **Note:** The notebook was written in Google Colab and reads the CSV from a Google Drive path
> (`/content/drive/MyDrive/KNN clustering/`). To run it locally, change that path to
> `../data/Cancer_Data.csv` and remove the `%cd` cell.

## Project Structure

```
knn-breast-cancer-classification/
├── notebooks/
│   └── KNN_ass.ipynb
├── data/
│   └── README.md          # where to get Cancer_Data.csv
├── requirements.txt
├── .gitignore
└── README.md
```

## Possible Improvements

- Fit the power transformer and scaler on the training set only (for example inside a `Pipeline`), to avoid data leakage into the test set.
- Search K with cross-validation and a wider range (the square root of 455 is about 21) instead of one train/test split; prefer an odd K to avoid ties.
- Use `stratify=y` in the split, and add a confusion matrix and ROC/AUC to the evaluation.
- Replace the deprecated `sns.distplot` with `sns.histplot`.

## Author

**Yash Raj**: [GitHub](https://github.com/yashraj195)
