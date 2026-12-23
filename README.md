# Aquaculture Water Quality Classification

This project compares SVM, Random Forest, Gradient Boosting, and KNN classifiers
on Kaggle's **IoT Monitoring of Water Quality and Tilapia** dataset. It uses
temperature, dissolved oxygen, pH, and turbidity to classify the dataset's
`Health Status` label.

## Dataset

The Kaggle workbook is included in `data/raw/`:

- [Dataset page](https://www.kaggle.com/datasets/jocelyndumlao/iot-monitoring-of-water-quality-and-tilapia)
- License listed by Kaggle: CC0: Public Domain
- The source describes six months of hourly water-quality and tilapia-health
  observations from aquaculture ponds in Montería, Colombia.

The dataset includes rule-derived alert and health-status labels. Because
`Health Status` is defined from water-quality risk alerts, these results measure
how well a model reproduces that label from sensor readings; they should not be
interpreted as independent clinical prediction of fish health.

## Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train.py
```

By default, the script reads the only `.xlsx` file under `data/raw/`. To use
another workbook:

```powershell
python train.py --data path\to\dataset.xlsx
```

Rows are ordered by timestamp and the last 20% are held out for evaluation.
The script writes feature summaries, feature correlations, model metrics,
holdout predictions, and the best model (selected by macro F1, then accuracy)
to `artifacts/`. Precision and recall are macro-averaged across classes.
