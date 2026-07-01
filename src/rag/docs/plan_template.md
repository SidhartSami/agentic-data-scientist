# Plan template for one-shot data analysis

Use this template to write a structured `outputs/plan.md` for every run. Adapt phases to the task, but keep the structure.

## Why plan first

A written plan gives the user visibility into what the agent will do *before* it does it, and gives the agent itself a checklist to tick off. It's also a recruiter-visible artifact.

## Template skeleton

```markdown
# Analysis Plan — {task name}

**Goal:** {one-sentence restatement of the task in the user's words}
**Dataset:** {path to CSV, row count, column count}
**Approach:** {one-paragraph summary of the 5-7 phases below}

## Phase 1: Profile
- [ ] Load dataset
- [ ] Print shape, dtypes, nulls
- [ ] Identify target column (`{col}`)
- Acceptance: row count confirmed; target column labeled in plan; null handling strategy decided

## Phase 2: Clean
- [ ] Coerce known-numeric columns that came in as object
- [ ] Decide on null-drop vs null-impute strategy
- [ ] Write `outputs/cleaned_data.csv`
- Acceptance: cleaned CSV is row-aligned with the source; new column count ≤ old; null count is documented

## Phase 3: EDA
- [ ] Target distribution (count)
- [ ] Numeric distributions (histograms / boxplots)
- [ ] Categorical × target crosstabs
- Acceptance: target variable's class balance reported; 2+ numeric features explored; 2+ categorical features explored

## Phase 4: Visualize
- [ ] 4-6 charts saved to outputs/
  - [ ] Chart 1: target distribution
  - [ ] Chart 2: numeric distribution (by target)
  - [ ] Chart 3: categorical × target (heatmap)
  - [ ] Chart 4: correlation heatmap
  - [ ] Chart 5: segmentation
- Acceptance: each chart has a title; PNG files exist on disk

## Phase 5: Model
- [ ] Call `search_kb("best classifier for {task}")` before picking model
- [ ] Train a quick classifier (RandomForest or GradientBoosting)
- [ ] Report ROC-AUC, F1, accuracy
- [ ] Save confusion matrix PNG + ROC curve PNG
- Acceptance: ROC-AUC > 0.70 on Telco churn task; metrics.json saved

## Phase 6: Flag
- [ ] Score all customers with churn probability
- [ ] Write top-N high-risk customers to `outputs/high_risk_customers.csv`
- Acceptance: file contains customer_id + churn_probability + key factors

## Phase 7: Ship
- [ ] Build PPTX deck (6-8 slides) with charts embedded
- [ ] Generate Streamlit dashboard .py
- Acceptance: chart_count_in_pptx == chart_count_in_outputs_dir; dashboard.py parses

## Reflections
(updated during the run)
- {timestamp}: {what was learned}

## Final outputs
- outputs/plan.md (this file)
- outputs/cleaned_data.csv
- outputs/{N}_*.png (N=4-6 charts)
- outputs/telco_churn_analysis.pptx
- outputs/dashboard.py
- outputs/dashboard_info.json
- outputs/model.pkl
- outputs/metrics.json
- outputs/confusion_matrix.png
- outputs/roc_curve.png
- outputs/high_risk_customers.csv (if Phase 6 ran)
- outputs/insights.md (optional, recommended)
```

## Tips

- **Be specific**: "Train RandomForest n_estimators=200" not "train a model".
- **Be honest about acceptance criteria**: don't write `[x]` until the work is actually done.
- **Reflect after each phase**: drop a one-line note on surprises in the "Reflections" section.

## When to consult the KB

Before each non-trivial decision in the plan:

| Decision | KB query |
|---|---|
| Which classifier to use | `best classifier for tabular churn data` |
| Which chart for X question | `best chart for {distribution / correlation / segmentation}` |
| How to encode categoricals | `encoding categorical features sklearn pipeline` |
| How to evaluate an imbalanced classifier | `evaluating imbalanced binary classifier sklearn` |
| How to structure the deck | `one-shot analysis deck structure` |

Call `search_kb(query, top_k=3)` and read the top hit before deciding.