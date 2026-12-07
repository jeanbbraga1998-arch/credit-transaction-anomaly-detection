import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    average_precision_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)
from xgboost import XGBClassifier

# 1. Carregamento e Análise Inicial
url = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
df = pd.read_csv(url, storage_options={"User-Agent": "Mozilla/5.0"})

print(df["Class"].value_counts(normalize=True))

# 2. Engenharia de Features e Split Estratificado
df["amount_log"] = np.log1p(df["Amount"])

x = df.drop("Class", axis=1)
y = df["Class"]
x_train, x_test, y_train, y_test = train_test_split(
    x, y, stratify=y, test_size=0.3, random_state=42
)

scaler = StandardScaler()
x_train["amount_scaled"] = scaler.fit_transform(x_train[["Amount"]])
x_test["amount_scaled"] = scaler.transform(x_test[["Amount"]])

# 3. Baseline: Regressão Logística
model = LogisticRegression(max_iter=1000)
model.fit(x_train, y_train)
y_pred_proba = model.predict_proba(x_test)[:, 1]

print("\n--- Baseline: Logistic Regression ---")
print("ROC-AUC Score:", roc_auc_score(y_test, y_pred_proba))
print("PR-AUC Score:", average_precision_score(y_test, y_pred_proba))

fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
plt.figure()
plt.plot(fpr, tpr)
plt.title("ROC Curve - Logistic Regression")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.savefig("roc_curve_summary.png", dpi=300, bbox_inches="tight")
plt.close()

precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
plt.figure()
plt.plot(recall, precision)
plt.title("Precision-Recall Curve - Logistic Regression")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.savefig("precision_recall_curve_summary.png", dpi=300, bbox_inches="tight")
plt.close()

# 4. Modelo Otimizado: XGBoost com Peso Balanceado
ratio = (y_train == 0).sum() / (y_train == 1).sum()

"""
# Otimização via GridSearchCV (executado previamente - PR-AUC CV: 0.860)
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
param_grid = {
    "max_depth":,
    "learning_rate": [0.05, 0.1, 0.2],
    "n_estimators":,
    "scale_pos_weight": [ratio * 0.5, ratio]
}
grid_xgb = GridSearchCV(
    estimator=XGBClassifier(
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="aucpr",
        random_state=42,
        n_jobs=-1
    ),
    param_grid=param_grid,
    scoring="average_precision",
    cv=cv,
    verbose=1,
    n_jobs=1
)
grid_xgb.fit(x_train, y_train)
"""

best_xgb = XGBClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.1,
    scale_pos_weight=ratio,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="aucpr",
    random_state=42,
    n_jobs=12
)

best_xgb.fit(x_train, y_train)
y_proba_best = best_xgb.predict_proba(x_test)[:, 1]

print("\n--- Tuned Model: XGBoost (Threshold = 0.7) ---")
print("Best XGBoost PR-AUC (Teste):", average_precision_score(y_test, y_proba_best))
print("Best XGBoost ROC-AUC (Teste):", roc_auc_score(y_test, y_proba_best))
print(classification_report(y_test, (y_proba_best >= 0.7).astype(int)))

# 5. Explicabilidade com SHAP
explainer = shap.TreeExplainer(best_xgb)
x_test_sample = x_test.sample(1000, random_state=42)
shap_values = explainer.shap_values(x_test_sample)

plt.figure()
shap.summary_plot(shap_values, x_test_sample, show=False)
plt.tight_layout()
plt.savefig("shap_summary.png", dpi=300, bbox_inches="tight")
plt.close()
