# pandas quick-reference for data analysis

When working with tabular data in pandas, the agent already has `pd` imported in the execute_python kernel. Use this guide for the most common operations.

## Loading data

```python
df = pd.read_csv("path/to/file.csv")
df = pd.read_csv(path, parse_dates=["col"])  # parse dates inline
df = pd.read_csv(path, na_values=["", "NA", "?"])  # explicit null markers
```

The kernel ships `path()` helper to convert any string safely. Always use `path(r"C:\...")` or `path("C:/...")` — never raw backslashes (Windows interprets `\t` as TAB).

## First-look profiling

```python
df.shape           # (rows, cols)
df.dtypes          # per-column dtype
df.isna().sum()    # nulls per column
df.describe()      # numeric summary (count/mean/std/min/quartiles/max)
df.describe(include="object")  # categorical summary
df.nunique()       # unique values per column
df.head(3)         # first N rows
```

After profiling, ALWAYS coerce known-numeric columns that came in as `object`:

```python
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
```

Errors="coerce" turns unparseable values into NaN rather than raising. Common Telco gotcha.

## Filtering

```python
churned = df[df["Churn"] == "Yes"]                  # boolean mask
churned = df[df["Churn"].astype(str).str.strip() == "Yes"]
top_decile = df.nlargest(int(len(df) * 0.1), "MonthlyCharges")
fiber = df[df["InternetService"] == "Fiber optic"]
```

## Group-by aggregations

```python
df.groupby("Contract")["Churn"].apply(lambda s: (s == "Yes").mean())
# Contract
# Month-to-month    0.427
# One year          0.113
# Two year          0.028
df.groupby(["Contract", "PaymentMethod"]).size().unstack(fill_value=0)
```

## Pivot / crosstab

```python
pd.crosstab(df["Contract"], df["Churn"], normalize="index")
```

Returns a 2xN matrix where each row sums to 1 — perfect for "churn rate per X".

## Encoding categoricals for ML

Two paths:

1. **One-hot**: `pd.get_dummies(df, columns=["cat_col"], drop_first=True)` — adds k-1 dummies per k-level category.
2. **Label encoding**: `df["col"].astype("category").cat.codes` — single column of ints, fine for tree models.

For sklearn Pipelines, prefer `ColumnTransformer` with `OneHotEncoder(handle_unknown="ignore")`.

## Writing back

```python
df.to_csv("out.csv", index=False)
df.to_csv(path("C:/.../outputs/cleaned_data.csv"), index=False)
```

## Common gotchas

- `df["col"]` selects a Series; `df[["col"]]` selects a DataFrame — don't confuse them in sklearn.
- After `dropna()`, index is reset only if you pass `ignore_index=True`.
- `groupby` returns a Series, not a DataFrame, when aggregating one column. Wrap in `agg()` or use `.to_frame()` to get a DataFrame.
- `value_counts()` includes NaN by default. Use `dropna=True` if you want to exclude them.