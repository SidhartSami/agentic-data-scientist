# Loom Demo Script — Junior Data Scientist FTE

**Target length:** 60 seconds.
**Outcome:** viewer walks away knowing it ships real artifacts, not just text.

---

## The set-up (5s, on-screen text only)

> **On-screen:** *"I'm hiring a junior data scientist for one task. Here's what they ship."*
>
> Show: terminal with `streamlit run src/app.py` opening on port 8501.

What to say:
> "Drop a CSV in. Type a task. Hit run. Watch what happens."

---

## The kickoff (10s)

> Show: Streamlit UI, sidebar already filled in, task text area highlighted.

Click `🚀 Run Agent`.

What to say:
> "Task: find why customers churn and flag high-risk accounts. Dataset: the bundled Telco churn file, seven thousand rows. Hit run."

---

## The agent at work (25s — centerpiece)

> Show: the live log streaming tool calls. Don't read every line — call out 3 highlights.

| ~ | What's on screen | What to say |
|---|---|---|
| 7s | `execute_python` call: `pd.read_csv(...)`, `print('rows', len(df))`, `print('churn_rate', …)` | "Notice it's *running* pandas — not guessing." |
| 14s | Chart being created, then `train_model` shown | "Charts first, then a Random Forest classifier." |
| 22s | Confusion matrix + ROC PNG landed, then `make_pptx` and `write_dashboard` | "Confusion matrix, ROC curve, deck, dashboard — all in one run." |

> **Important:** don't pre-empt the artificial rollout. Just let the log stream and call out one or two things as they pass.

---

## The deliverables (15s)

> Show: tabbed artifact panel — flip tabs.

- **📊 Dashboard** tab → click the live link. Show that it loads, KPI cards render, filter changes update charts in real time.
- **🖼 Charts** tab → flip through the grid of PNGs that landed.
- **💻 Model** tab → show the metrics JSON.
- **📑 PPTX** tab → click download, briefly open in PowerPoint viewer (or show file size in explorer).

What to say:
> "PPTX with charts baked in. A live dashboard with filters. Trained model, metrics, all the plots. Took thirty seconds."

---

## The closer (5s, on-screen text only)

> **On-screen:** *"Not a chatbot. A teammate."*
>
> Bottom-right corner: `github.com/...` (your repo link).

What to say:
> "That's not a chatbot. That's a teammate."

---

## Pre-recording checklist

- [ ] `outputs/` is empty (hit `🧹 Clear outputs`).
- [ ] No other Streamlit instance running on :8501 or :8502.
- [ ] `.env` has a working API key (test with `python -c "from src.config import get_api_key; print(get_api_key()[:8])"`).
- [ ] Screen recording is at native resolution (1080p+).
- [ ] Mic level checked; quiet room.
- [ ] Browser Zoom at 100% (Streamlit UI breaks at >100%).

## Post-recording

- [ ] Trim dead air at start.
- [ ] Add captions if Loom supports auto-captions.
- [ ] Title: *"Junior Data Scientist FTE — LangChain + MCP"*
- [ ] Description: link to the GitHub repo + setup steps.