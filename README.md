# Junior Data Scientist FTE

An autonomous agent that takes a CSV and a task, then runs the full data-science workflow end-to-end: profiles the data, executes real Python, trains a classifier, and ships a PPTX deck plus a live Streamlit dashboard.

---

## Quickstart

```bash
pip install -r requirements.txt
cp .env.example .env  # then edit .env to add your API key
streamlit run src/app.py
```

App opens on `http://localhost:8501`. Pick the bundled Telco Churn sample, type a task, hit **Run Agent**.

---

## What it produces

Every run writes to `outputs/`:

| File | What it is |
|---|---|
| `plan.md` | The agent's 4–6 step plan, ticked off as it goes |
| `report.md` | Written findings + recommendations |
| `*.png` | 4–6 charts (distributions, correlations, confusion matrix, ROC curve) |
| `model.pkl` | Trained sklearn Pipeline |
| `metrics.json` | accuracy, F1, ROC-AUC |
| `high_risk_customers.csv` | Top-decile flagged rows |
| `<task>.pptx` | 6–8 slide deck with charts embedded |
| `dashboard.py` | Standalone Streamlit dashboard (auto-launched on `:8502`) |

---

## Architecture

```
Streamlit UI  (src/app.py, port 8501)
    │
    ▼
LangChain agent  (src/agent.py)
    │   create_agent(model, tools, system_prompt)
    │   streams tool events → RunLog → live UI log
    ▼
MCP tool layer  (6 stdio subprocess servers)
    │
    ├─ code_server        → execute_python, reset_python   (pre-warmed kernel)
    ├─ chart_server       → make_chart
    ├─ ml_server          → train_model, evaluate_model     (sklearn Pipeline)
    ├─ presentation_server → make_pptx                      (python-pptx)
    ├─ dashboard_server   → write_dashboard                (Streamlit .py)
    └─ rag_server         → search_kb                      (ChromaDB + sentence-transformers)
    │
    ▼
outputs/                                            ← shipped deliverables
```

The agent is built on LangChain 1.3's `create_agent` (LangGraph under the hood). MCP gives each tool its own subprocess and a JSON-RPC surface, so the same tools are usable from Claude Desktop or any other MCP client without code changes.

---

## Workflow

1. **Plan** — writes `plan.md` before any tool calls.
2. **Profile** — loads the CSV, dumps shape / dtypes / nulls / describe via `execute_python`.
3. **EDA** — pandas / seaborn for distributions, correlations, target crosstabs.
4. **Visualize** — 4–6 charts via `make_chart`.
5. **Model** — sklearn Pipeline + RandomForest (or `auto`/`logistic`/`gradient_boosting`). Saves `model.pkl` + `metrics.json` + confusion matrix + ROC curve.
6. **Ship** — PPTX deck (`make_pptx`) and Streamlit dashboard (`write_dashboard`).
7. **Done** — final message ends with `DELIVERABLES READY` and the artifact paths.

---

## Configuration

`.env` keys:

| Variable | Default | Purpose |
|---|---|---|
| `API_KEY` | — | OpenAI-compatible API key |
| `API_BASE_URL` | `https://api.openai.com/v1` | OpenAI-compatible endpoint |
| `MODEL_NAME` | `gpt-4o-mini` | Model name |
| `ANTHROPIC_AUTH_TOKEN` | — | Switches to Anthropic provider if set |
| `ANTHROPIC_BASE_URL` | — | Anthropic-compatible endpoint |
| `ANTHROPIC_MODEL` | — | Anthropic model name |
| `LLM_PROVIDER` | auto | `openai` or `anthropic` |
| `MAX_AGENT_ITERATIONS` | `20` | LangGraph `recursion_limit` |
| `DASHBOARD_PORT` | `8502` | Port for the auto-launched dashboard |

---

## Tests

```bash
python tests/test_smoke.py             # agent end-to-end with FakeLLM (no API costs)
python tests/test_backend_integration.py  # boots all MCP servers, runs every tool on every sample CSV
```

`test_backend_integration.py` exercises `execute_python`, `make_chart`, `train_model`, `make_pptx`, `write_dashboard`, and `search_kb` against every CSV in `data/sample/` — no LLM in the loop.

---

## Project layout

```
data-scientist-fte/
├── src/
│   ├── app.py                     # Streamlit UI
│   ├── agent.py                   # LangChain agent + MCP wiring
│   ├── config.py                  # env + LLM factory
│   ├── run_log.py                 # thread-safe log queue
│   ├── mcp_servers/
│   │   ├── code_server.py         # execute_python, reset_python
│   │   ├── chart_server.py        # make_chart
│   │   ├── ml_server.py           # train_model, evaluate_model
│   │   ├── presentation_server.py # make_pptx
│   │   ├── dashboard_server.py    # write_dashboard
│   │   └── rag_server.py          # search_kb
│   └── rag/
│       ├── knowledge_base.py      # ChromaDB + sentence-transformers
│       └── docs/                  # curated markdown KB
├── prompts/system.md              # agent system prompt
├── data/sample/                   # bundled demo CSVs
├── outputs/                       # agent deliverables (gitignored)
├── tests/                         # smoke + integration
└── requirements.txt
```

---

## Limitations

- `execute_python` runs in-process, not sandboxed. Safe on your own machine; do not expose to untrusted users.
- Time-outs on `execute_python` don't kill running CPython code; the next call waits until the worker finishes.
- The dashboard subprocess dies when the main Streamlit app exits.