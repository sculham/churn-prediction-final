# Customer Churn Prediction

Final project for MAT 311 (Intro to Data Science). The goal is to predict whether a customer will churn (`Churn` = 1) using the Kaggle competition [customer-churn-prediction5](https://www.kaggle.com/competitions/customer-churn-prediction5). Models are compared on validation ROC AUC, the same metric Kaggle uses.

## Models

1. **Rule-based baseline**: scores each customer by the fraction of 3 rules they break (5+ support calls, 21+ day payment delay, 16+ days since last interaction). Predicts churn if any rule is broken.
2. **k-NN**: scaled features, k tuned over several values (best k = 75).
3. **Decision tree**: entropy criterion, depth tuned from 1 to 15 (best depth = 8).

## Results (30% validation set)

| Model | Accuracy | Precision | Recall | Specificity | F1 | AUC |
|---|---|---|---|---|---|---|
| Rule-based | 0.707 | 0.506 | 0.811 | 0.663 | 0.624 | 0.786 |
| k-NN (k=75) | 0.852 | 0.769 | 0.723 | 0.908 | 0.746 | 0.930 |
| Decision tree (depth=8) | 0.894 | 0.752 | 0.962 | 0.865 | 0.844 | 0.945 |

Best Kaggle public score: **0.94436**
Best Kaggle private score: **0.94583**

## Data cleaning notes

- `Customer Status` is dropped. In the training data every inactive customer churned, and every test customer is active, so it would leak the answer.
- `Support Calls`: the text `none` becomes 0 and missing values become -1.
- `Payment Delay` is rebuilt from `Last Due Date` and `Last Payment Date` (days between them), which removes the missing values.
- `Tenure` and `Last Interaction`: missing values become -1.
- Train and test go through the same cleaning and feature functions so their columns always match.

## Project layout

```
.
├── main.py                  # runs the whole pipeline
├── requirements.txt
├── data/
│   ├── raw/                 # train.csv, test.csv, sample_submission.csv
│   └── processed/           # cleaned data
├── notebooks/
│   └── starting_nb.ipynb    # prototype work
├── tests/
└── src/
    ├── data/                # load_data.py, preprocess.py, split_data.py
    ├── features/            # build_features.py
    ├── models/              # rule_model.py, knn_model.py, tree_model.py, model_train.py
    ├── utils/               # helper_functions.py
    └── visualization/       # performance.py
```

## How to run

```bash
conda create -n churn python=3.11
conda activate churn
pip install -r requirements.txt
python main.py
```

`main.py` prints each step, shows the results table, then opens the confusion matrices and the ROC plot (close each window to continue). Tuning for k and tree depth is turned off by default to save time. Set `RUN_TUNING = True` in `main.py` to re-run it.
## Note
# README.md was mostly written by Claude, but completely read through and checked for accurate information/conclusions.
