# MCP tools reference

The agent has these tools available. Each one is a real, working capability — not a mock. Use them as the building blocks of an analysis.

## execute_python

Run Python in a persistent namespace. The kernel starts with these already imported (don't re-import):

- `pd` (pandas)
- `np` (numpy)
- `plt` (matplotlib.pyplot, Agg backend)
- `sns` (seaborn)
- `sklearn` (top-level package)
- `Path` (pathlib)
- `json` (stdlib)
- `path()` (helper that converts any string to a Path; fixes Windows `\t` → TAB bug)

Variables, imports, and definitions persist between calls. Use `print()` to make output visible.

**Example:**

```python
df = pd.read_csv(path("C:/Coding/AI/data-scientist-fte/data/sample/telco_churn.csv"))
print("shape:", df.shape)
print("dtypes:", df.dtypes.value_counts().to_dict())
```

## reset_python

Wipe the kernel namespace. Useful if state from a previous run is leaking into the new one. The agent rarely needs this.

## make_chart

Generate a chart PNG. Input schema:

```json
{
  "csv_path": "C:/path/to/data.csv",   // required
  "chart_type": "count",                 // count | bar | line | scatter | heatmap | hist | box
  "x": "Contract",                       // for categorical/numeric x-axis
  "y": "MonthlyCharges",                 // optional y
  "hue": "Churn",                        // optional group-by
  "title": "Churn by contract",          // optional
  "output_path": "C:/.../outputs/04_churn.png"  // required
}
```

Returns `{file_path, status}`. This tool is a convenience wrapper; for anything custom, prefer `execute_python` with the snippets in `chart_selection.md`.

## train_model

Train a quick classifier. Input schema:

```json
{
  "csv_path": "C:/path/to/cleaned_data.csv",   // required
  "target_column": "Churn",                    // required
  "output_dir": "C:/.../outputs",              // where to write model.pkl + metrics.json + confusion_matrix.png + roc_curve.png
  "model_type": "random_forest"                // random_forest (default) | gradient_boosting | logistic
}
```

Output:

```json
{
  "metrics": { "accuracy": 0.81, "f1": 0.62, "roc_auc": 0.85, "n_train": 5625, "n_test": 1407 },
  "feature_importances": "outputs/feature_importances.csv",
  "model_path": "outputs/model.pkl",
  "confusion_matrix_png": "outputs/confusion_matrix.png",
  "roc_curve_png": "outputs/roc_curve.png"
}
```

The model itself uses a `Pipeline(StandardScaler + OneHotEncoder → classifier)`. Don't worry about preprocessing.

## evaluate_model

Get full classification report for an existing model. Input: model_path + csv_path. Useful when iterating on a model.

## make_pptx

Build a deck. Input:

```json
{
  "title": "Telco Churn Analysis",            // title slide text
  "slides": [
    { "title": "Overview", "bullets": ["7,032 customers", "26.5% churn"] },
    { "title": "Charts", "bullets": ["Top churn drivers"], "chart_path": "C:/.../04_churn_by_contract.png" }
  ],
  "output_path": "C:/.../outputs/report.pptx"
}
```

Slides with `chart_path` embed the PNG at full slide width.

## write_dashboard

Generate a Streamlit dashboard .py. Input:

```json
{
  "csv_path": "C:/.../outputs/cleaned_data.csv",   // dashboard data source
  "chart_paths": [".../*.png"],                     // gallery of charts
  "kpis": [{"label": "Rows", "value": "7,032"}, ...],
  "insights": ["Contract type is the biggest lever", ...],
  "title": "Telco Churn Dashboard",
  "output_path": "C:/.../outputs/dashboard.py",
  "port": 8502
}
```

This writes a self-contained Streamlit app (filters + KPI cards + charts gallery + insights expander). The main app auto-launches it on port 8502 after the agent finishes.

## search_kb (RAG tool)

Query the agent's knowledge base. Use this before non-trivial decisions:

```json
{ "query": "best classifier for tabular churn data", "top_k": 3 }
```

Returns a list of relevant chunks with source attribution:

```json
{
  "results": [
    {"content": "For binary classification on tabular data with mixed numeric and categorical features...", "source": "sklearn_models.md", "score": 0.83}
  ]
}
```

If you're about to make a decision (which chart type to use, which model to train, how to interpret a result), call `search_kb` first. Don't estimate — consult.