# Chart selection guide

Choose the right chart for the question being asked. This document maps common data questions to chart types and gives pre-canned matplotlib/seaborn code snippets.

## Decision tree

| Question | Chart type | seaborn / matplotlib |
|---|---|---|
| How many in each category? (1 var) | Count plot / bar | `sns.countplot` |
| Distribution of 1 numeric | Histogram, KDE, box | `sns.histplot`, `sns.boxplot` |
| Numeric vs numeric | Scatter | `sns.scatterplot` or `plt.scatter` |
| Categorical vs numeric | Box plot, violin | `sns.boxplot` |
| Categorical vs categorical | Heatmap of crosstab | `sns.heatmap(pd.crosstab(...))` |
| Correlation matrix | Heatmap with annotations | `sns.heatmap(corr, annot=True)` |
| Time series | Line | `plt.plot` or `sns.lineplot` |
| Composition (parts of whole) | Stacked bar | `df.unstack().plot(kind="bar", stacked=True)` |

## Plotting helper — single-chart idiom

Every chart saves a PNG. Always use `path()` to escape Windows paths.

```python
fig, ax = plt.subplots(figsize=(8, 5))
sns.countplot(data=df, x="Contract", hue="Churn", ax=ax)
ax.set_title("Churn by contract type")
plt.tight_layout()
plt.savefig(path("C:/Coding/AI/data-scientist-fte/outputs/04_churn_by_contract.png"), dpi=120)
plt.close()
```

The kernel ships matplotlib's `Agg` backend already configured. Calling `plt.show()` is not needed and would block.

## Counts (univariate categorical)

```python
sns.countplot(data=df, x="Churn")
plt.title("Churn distribution")
plt.savefig(path(".../01_churn_distribution.png"), dpi=120)
plt.close()
```

For multi-class target with very imbalanced classes, **prefer count plot over histogram** — it tells the same story with discrete x-ticks.

## Distributions (univariate numeric)

```python
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(data=df, x="tenure", bins=30, ax=axes[0])
axes[0].set_title("Tenure distribution (months)")
sns.boxplot(data=df, x="Churn", y="tenure", ax=axes[1])
axes[1].set_title("Tenure by churn status")
plt.tight_layout()
plt.savefig(path(".../02_tenure_distribution.png"), dpi=120)
plt.close()
```

Boxplots paired with the target column make skew obvious.

## Categorical vs categorical (heatmap)

```python
ct = pd.crosstab(df["Contract"], df["Churn"], normalize="index")
sns.heatmap(ct, annot=True, fmt=".2%", cmap="YlOrRd")
plt.title("Churn rate by contract type")
plt.savefig(path(".../04_churn_by_contract.png"), dpi=120)
plt.close()
```

`normalize="index"` makes each row sum to 100% — that's a rate, not a count.

## Correlation heatmap

```python
num_df = df.select_dtypes(include="number")
corr = num_df.corr()
plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True)
plt.title("Feature correlation matrix")
plt.tight_layout()
plt.savefig(path(".../05_correlation_heatmap.png"), dpi=120)
plt.close()
```

`cmap="coolwarm", center=0` makes positive vs negative correlations visually distinct.

## Segmentation chart

A segmentation chart is one variable broken down by another variable, often with the target variable overlaid.

```python
churn_by_segment = df.groupby(["Contract", "PaymentMethod"]).agg(
    churn_rate=("Churn", lambda s: (s == "Yes").mean()),
    n=("Churn", "size")
).reset_index()
churn_by_segment = churn_by_segment[churn_by_segment["n"] >= 30]  # filter tiny segments

sns.barplot(data=churn_by_segment, x="Contract", y="churn_rate", hue="PaymentMethod")
plt.title("Churn rate by contract x payment method (n≥30)")
plt.ylabel("Churn rate")
plt.savefig(path(".../06_churn_by_payment.png"), dpi=120, bbox_inches="tight")
plt.close()
```

## Aesthetic rules

- **Title** every plot. No naked axes.
- **`plt.tight_layout()`** before savefig to avoid label clipping.
- **`dpi=120`** for crisp PNGs that look good in PPTX.
- **`bbox_inches="tight"`** for plots where the x-tick labels are long.
- Use a **consistent color palette** across charts when comparing the same variable.
- Prefer **`sns.set_style("whitegrid")`** for clean backgrounds.

## When NOT to chart

- Pure ranking with no magnitude differences — use a table.
- Very low variance in data — the chart lies; show stddev instead.
- More than ~8 categorical levels — top-5 plus "Other" bucket before charting.