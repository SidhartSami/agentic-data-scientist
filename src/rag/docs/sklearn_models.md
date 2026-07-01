# sklearn model selection quick-reference

This is the decision tree for picking a classifier or regressor when you have a tabular dataset and want a strong baseline fast.

## Binary classification, tabular, mixed numeric+categorical, ~1k-100k rows

The pragmatic order:

1. **GradientBoostingClassifier** (`sklearn.ensemble.GradientBoostingClassifier`) — usually best out-of-the-box for moderate datasets; handles mixed dtypes; robust to outliers; gives feature importances.
2. **RandomForestClassifier** (`sklearn.ensemble.RandomForestClassifier`) — slightly less accurate, much faster to train, very robust, great baseline.
3. **LogisticRegression** (`sklearn.linear_model.LogisticRegression`) — fast, interpretable, but needs scaling + one-hot encoding of categoricals.

**For Telco specifically**: Gradient Boosting typically hits ROC-AUC 0.83-0.87; Random Forest 0.81-0.85. Both beat Logistic Regression (~0.80).

## Multi-class classification

Same models work, target column needs no special encoding beyond label-encoding. Use `predict_proba` and macro-F1 for evaluation.

## Regression

- **RandomForestRegressor** or **GradientBoostingRegressor** — safe defaults.
- Check `R²` and `RMSE`. For skewed targets, log-transform first.

## Critical fit pattern: sklearn Pipeline + ColumnTransformer

NEVER do manual encoding inside a single `fit()` call. Wrap everything:

```python
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import GradientBoostingClassifier

num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
cat_cols = ["Contract", "PaymentMethod", "InternetService", ...]

pre = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])

pipe = Pipeline([
    ("pre", pre),
    ("clf", GradientBoostingClassifier(n_estimators=200, max_depth=3, random_state=42)),
])

pipe.fit(X_train, y_train)
p = pipe.predict_proba(X_test)[:, 1]
```

Using a Pipeline guarantees the test set never sees fit-time statistics (no leakage).

## Train/test split for classification

Always stratify:

```python
from sklearn.model_selection import train_test_split
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
```

`random_state=42` for reproducibility.

## Evaluation metrics

For binary classification:

| Metric | When to use |
|---|---|
| **ROC-AUC** | Best single metric. Threshold-independent. Compare two models with this. |
| **F1** | If class is imbalanced and you care about positive class. |
| **Accuracy** | Only when classes are balanced — misleading otherwise. |
| **Precision / Recall** | When false positives / false negatives have asymmetric cost. |

Always print all four plus a confusion matrix.

## Confusion matrix

```python
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

cm = confusion_matrix(yte, (p > 0.5).astype(int))
sns.heatmap(cm, annot=True, fmt="d", xticklabels=["No", "Yes"], yticklabels=["No", "Yes"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.savefig(path("C:/.../outputs/confusion_matrix.png"), dpi=120, bbox_inches="tight")
```

## ROC curve

```python
from sklearn.metrics import roc_curve
fpr, tpr, _ = roc_curve(yte, p)
plt.plot(fpr, tpr, label=f"ROC AUC = {roc_auc_score(yte, p):.3f}")
plt.plot([0,1],[0,1],"--", color="gray")
plt.xlabel("False positive rate")
plt.ylabel("True positive rate")
plt.title("ROC Curve")
plt.legend()
plt.savefig(path("C:/.../outputs/roc_curve.png"), dpi=120, bbox_inches="tight")
```

## Feature importance

For tree models:

```python
imp = pd.Series(clf.feature_importances_, index=feature_names).sort_values(ascending=False)
imp.head(15).plot(kind="barh")
```

## Common mistakes to avoid

- **Fitting preprocessing on the full dataset** before splitting → leakage.
- **Not stratifying** when class is imbalanced → bad test set.
- **Using accuracy on imbalanced data** → 93% accuracy by predicting "No" always.
- **Not setting `random_state`** → results vary run-to-run.
- **Forgetting `drop_first=True` in `pd.get_dummies`** → collinearity kills Logistic Regression.