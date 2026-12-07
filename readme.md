# Credit Card Fraud Detection — Imbalanced Classification & SHAP Explainability

End-to-end anomaly detection pipeline built to identify fraudulent credit card transactions under severe class imbalance (**0.172% positive class**), comparing a Logistic Regression baseline against a class-weighted **XGBoost** classifier with decision threshold tuning and **SHAP** feature attribution.

## Dataset & Problem Framing
- **Source:** European Cardholders Dataset (`creditcard.csv`, 284,807 transactions, 492 frauds).
- **Challenge:** Standard accuracy is misleading (a dummy classifier predicting zero fraud achieves 99.83% accuracy). Evaluation prioritizes **PR-AUC (Average Precision)**, **Precision**, **Recall**, and **F1-Score**.
- **Leakage Prevention:** Stratified 70/30 train-test split (`stratify=y`) applied prior to `StandardScaler` fitting on `Amount`, complemented by log transformation (`amount_log`).

## Model Comparison & Threshold Optimization

| Model | Class Balancing Strategy | Decision Threshold | ROC-AUC | PR-AUC | Precision (Fraud) | Recall (Fraud) | F1-Score (Fraud) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | Baseline (Unweighted) | `0.50` | `0.934` | — | — | — | — |
| **XGBoost Classifier** | `scale_pos_weight` (ratio) | `0.50` | `0.975` | `0.840` | `0.87` | `0.80` | `0.84` |
| **XGBoost Classifier** | `scale_pos_weight` (ratio) | `0.70` | `0.975` | `0.840` | **`0.89`** | **`0.79`** | **`0.84`** |

### Key Engineering Takeaways
1. **Depth Regularization:** Hyperparameter tuning (`GridSearchCV` with 3-fold `StratifiedKFold`) showed `max_depth=6` reached `0.860` PR-AUC on cross-validation folds but overfit slightly on unseen test data compared to `max_depth=4`. Constraining tree depth preserved out-of-sample generalization.
2. **Threshold Trade-off (`0.50` → `0.70`):** Raising the classification threshold to `0.70` increased fraud precision from **87% to 89%** (cutting false-positive customer blocks by ~22%) while keeping recall at **79%** (`F1 = 0.84`).
3. **Explainability (`SHAP`):** `TreeExplainer` confirmed anonymized PCA components **`V14`** and **`V4`** as the primary drivers pushing transaction risk scores upward.

## Project Structure
```text
├── anomaly_detection_ipynb/
│   └── anomaly_detection.ipynb          # Interactive notebook with embedded plots
├── anomaly_detection_py/
│   └── anomaly_detection.py             # Standalone deterministic script (exports 300 DPI PNGs)
├── roc_curve_summary.png
├── precision_recall_curve_summary.png
├── shap_summary.png
├── requirements.txt
└── README.md
```

## How to Run
```bash
pip install -r requirements.txt
python anomaly_detection_py/anomaly_detection.py
```