# Data science best practices for one-shot analyses

This guide covers the *process* questions: how to think before coding, what to ship, and how to know when you're done.

## Plan first, code second

Before any tool calls, write a plan to `outputs/plan.md` with explicit phases and acceptance criteria. Sketch:

```
## Phase 1: Profile
- [ ] Load dataset
- [ ] Confirm row count, columns, dtypes, nulls
- Acceptance: shape, dtypes, nulls printed; no surprises

## Phase 2: Clean
- [ ] Coerce known numerics
- [ ] Drop rows with critical nulls
- Acceptance: cleaned_data.csv written
```

Then execute the phases in order, ticking boxes as you go. Update the plan between phases — commit-style.

## The 6-step workflow (always)

1. **PROFILE** — shape, dtypes, nulls. Surface anything weird (string-typed numerics, unexpected null counts).
2. **CLEAN** — coerce dtypes, drop or impute, write `cleaned_data.csv`.
3. **EDA** — target distribution; numeric distributions; categorical × target crosstabs.
4. **VISUALIZE** — 4-6 charts covering: target distribution, one numeric, one categorical-vs-target, one correlation, one segmentation.
5. **MODEL** — train a quick classifier/regressor. Report ROC-AUC + F1 + accuracy + confusion matrix + ROC curve.
6. **SHIP** — PPTX deck with embedded charts; live Streamlit dashboard.

Skipping a step is the most common failure mode for AI-agent data work.

## Storytelling principles

The user is hiring you to **answer a question**, not to dump output. Every chart, every bullet, every insight should answer: *"so what?"*

**Bad:** "There are 7,043 customers in this dataset."

**Good:** "7,043 customers, of whom 1,869 (26.5%) churned in the past month. Month-to-month contracts are the biggest lever: 42.7% churn rate vs 2.8% for two-year contracts — a 15× gap."

A good analysis has 3-5 insights that drive a decision.

## What "done" looks like

Minimum acceptable deliverable for a one-shot telco-style task:

- 4-6 charts that answer the user's question
- One trained model with metrics reported (not "I'll skip modeling for speed")
- A PPTX deck (title + 5-7 content slides) with charts embedded
- A live Streamlit dashboard

Bonus credit:

- A `plan.md` showing the agent's reasoning
- A `high_risk_customers.csv` flagging individual accounts to action
- An `insights.md` with prioritized recommendations

## When to stop iterating

Each LLM call costs time and money. Set a budget: **8-15 tool calls for a normal task, ~25 for complex ones**. When you've covered all 6 workflow steps, STOP. Write the final message and emit `DELIVERABLES READY`.

Common failure: the LLM produces a model, makes a chart, then spends 5 more calls iterating on chart styling. The user wants the substance, not the polish. Stop when done.

## Reproducibility

Always set `random_state=42` in your model. Always save the trained model and the cleaned data — not just the metrics. The user should be able to re-run, inspect, and reuse.

## Number hygiene

- Round to 3-4 decimal places in tables (ROC-AUC = 0.847, not 0.846789134).
- Use comma thousand separators in narrative ("1,869 customers" not "1869 customers").
- Percentages with 1 decimal place ("26.5% churn" not "26.530000000001%").
- In code, print `round(value, 3)` rather than the raw float.

## Numerical-method discipline

- Don't interpolate when you can compute. Run code to read the actual median, don't estimate.
- When you say "twice as many X as Y," you've actually checked: `count_X / count_Y ≈ 2.0`.
- When comparing rates, calculate them both, don't eyeball.

## When the data fights back

- Missing values: report, then coerce or impute.
- Class imbalance: stratify your train/test split; never use accuracy alone.
- High cardinality categoricals (>50 levels): drop or bucket before one-hot encoding.
- Strange dtypes (object for what should be a number): coerce with `errors="coerce"`, then check nulls.