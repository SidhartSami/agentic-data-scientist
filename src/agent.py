"""Wires the LLM, MCP tools, and the tool-calling loop.

The agent runs autonomously against the dataset the user picks, calling tools
in a loop until the LLM emits a final answer (or hits ``max_iterations``).

Each tool call is streamed to a ``RunLog`` so the Streamlit UI can show
progress in real time.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient

from .config import (
    OUTPUTS_DIR,
    ROOT_DIR,
    get_llm,
    get_max_iterations,
    load_system_prompt,
)
from .run_log import RunLog


def _server_configs() -> dict[str, dict[str, Any]]:
    py = sys.executable
    return {
        "code": {
            "command": py,
            "args": ["-m", "src.mcp_servers.code_server"],
            "transport": "stdio",
        },
        "chart": {
            "command": py,
            "args": ["-m", "src.mcp_servers.chart_server"],
            "transport": "stdio",
        },
        "ml": {"command": py, "args": ["-m", "src.mcp_servers.ml_server"], "transport": "stdio"},
        "presentation": {
            "command": py,
            "args": ["-m", "src.mcp_servers.presentation_server"],
            "transport": "stdio",
        },
        "dashboard": {
            "command": py,
            "args": ["-m", "src.mcp_servers.dashboard_server"],
            "transport": "stdio",
        },
        "rag": {"command": py, "args": ["-m", "src.mcp_servers.rag_server"], "transport": "stdio"},
    }


# ---------------------------------------------------------------------------
# User message template (the agent's per-run brief)
# ---------------------------------------------------------------------------


def _build_user_message(task: str, dataset_path: str) -> str:
    return (
        f"## Task\n{task}\n\n"
        f"## Dataset\nCSV path: `{dataset_path}`\n\n"
        f"## Output directory\nSave ALL artifacts (charts, .pptx, dashboard, model, "
        f"cleaned CSV) to: `{OUTPUTS_DIR}`\n\n"
        "## Required workflow\n"
        "1. **Plan first.** Before any other tool call, write `outputs/plan.md` "
        "with 5–7 phases, each with acceptance criteria, using `execute_python`. "
        "Tick phases `[x]` as you complete them. The plan must include a "
        "`Final outputs` block listing every artifact path.\n"
        "2. **Profile & clean.** Load the CSV, report shape / dtypes / nulls, "
        "coerce known numerics (e.g. `TotalCharges`), and write "
        f"`{OUTPUTS_DIR / 'cleaned_data.csv'}`.\n"
        "3. **EDA → Visualize.** Produce 4–6 charts covering target "
        "distribution, feature distributions, categorical-vs-target, correlation "
        "heatmap, one segmentation chart.\n"
        "4. **Model.** Train a quick classifier (GradientBoosting or "
        "RandomForest). Report ROC-AUC + F1 + accuracy; save confusion matrix "
        "and ROC curve PNGs.\n"
        "5. **Flag high-risk.** Score all rows, write "
        f"`{OUTPUTS_DIR / 'high_risk_customers.csv'}` with the top decile.\n"
        "6. **Ship.** Build the PPTX deck (6–8 slides, charts embedded) and the "
        "Streamlit dashboard.\n"
        "7. **Reflect & stop.** Add a `Reflections` section to plan.md with 1 "
        "line per phase noting surprises. Then send a plain-text final summary "
        "with `DELIVERABLES READY` and a bulleted artifact list.\n\n"
        "## Available tools\n"
        "- `execute_python` — persistent Python kernel (pd/np/plt/sns/sklearn/Path/path imported)\n"
        "- `search_kb` — consult the knowledge base BEFORE non-trivial decisions\n"
        "  (model choice, chart type, evaluation). Don't estimate — consult.\n"
        "- `make_chart`, `train_model`, `evaluate_model`, `make_pptx`, `write_dashboard`\n\n"
        "## Reminders\n"
        "- All paths in execute_python: use `path('C:/...')` not raw backslashes.\n"
        "- Charts: dpi=120, `plt.tight_layout()`, save under outputs/.\n"
        "- The agent's knowledge base has docs on pandas, sklearn, chart selection, "
        "plan template, MCP tools, and best practices — search before you commit."
    )


async def _build_agent(dataset_path: str):
    """Spin up MCP servers, load tools, return the compiled agent graph."""
    client = MultiServerMCPClient(_server_configs())
    tools = await client.get_tools()
    llm = get_llm()

    system_prompt = load_system_prompt() + (
        "\n\n## Session context\n"
        f"- Dataset path: `{dataset_path}`\n"
        f"- Output directory: `{OUTPUTS_DIR}`\n"
        "- Always use absolute paths when calling tools."
    )

    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=system_prompt,
        debug=False,
    )
    return agent, tools


async def run_agent_async(
    task: str,
    dataset_path: str,
    log: RunLog,
) -> dict[str, Any]:
    """Run the agent end-to-end. Streams events to ``log`` as it goes."""
    log.info("🤖 Agent starting")
    log.info(f"📂 Dataset: {dataset_path}")
    log.info(f"📝 Task: {task}")

    try:
        agent, tools = await _build_agent(dataset_path)
    except Exception as e:
        log.error(f"Failed to start MCP servers: {e}")
        log.finish(error=str(e))
        return {"status": "error", "error": str(e)}

    log.step(
        f"🔧 Loaded {len(tools)} tools: {', '.join(sorted(t.name for t in tools))}",
        tools=[t.name for t in tools],
    )

    user_msg = _build_user_message(task, dataset_path)
    inputs = {"messages": [{"role": "user", "content": user_msg}]}

    # Each LLM call + tool roundtrip is one graph step. The LangGraph default
    # of 25 is too tight for the full EDA → ML → PPTX → dashboard flow.
    run_config: dict[str, Any] = {"recursion_limit": get_max_iterations()}

    final_output: Any = None
    try:
        async for event in agent.astream_events(inputs, version="v2", config=run_config):
            kind = event.get("event", "")
            name = event.get("name", "")
            data = event.get("data", {}) or {}

            if kind == "on_chat_model_start":
                log.step("💭 Thinking…")

            elif kind == "on_tool_start":
                tool_input = data.get("input", {})
                preview = _preview_tool_input(name, tool_input)
                log.tool_call(name, preview)

            elif kind == "on_tool_end":
                output = data.get("output", "")
                preview = _preview_tool_output(output)
                log.tool_result(name, preview)

            elif kind == "on_chain_end" and name in ("LangGraph", "agent", "Agent"):
                output = data.get("output", {})
                if isinstance(output, dict) and "messages" in output:
                    msgs = output["messages"]
                    if msgs and hasattr(msgs[-1], "content"):
                        final_output = msgs[-1].content

    except Exception as e:
        # Unwrap anyio TaskGroup / ExceptionGroup so the sub-error reaches the UI.
        msg = str(e)
        sub = getattr(e, "exceptions", None)
        if sub:
            parts = [f"{type(ex).__name__}: {ex}" for ex in sub]
            msg = (
                f"{type(e).__name__} ({len(sub)} sub-error{'s' if len(sub) != 1 else ''}): "
                + " | ".join(parts)
            )
        # Backup traceback to disk so the cause survives even if the UI log misses it.
        try:
            import traceback as _tb

            (OUTPUTS_DIR / "_last_agent_error.log").write_text(
                _tb.format_exc() + f"\nFinal message: {msg}\n",
                encoding="utf-8",
            )
        except Exception:
            pass
        log.error(f"Agent execution failed: {msg}")
        log.finish(error=msg)
        return {"status": "error", "error": msg}

    log.info(f"✅ Final answer (first 400 chars): {str(final_output)[:400]}")
    log.finish()
    return {"status": "ok", "output": final_output}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Keys to surface in the live log preview; the most informative first.
_PREVIEW_KEYS = (
    "code",
    "csv_path",
    "chart_type",
    "model_type",
    "target_column",
    "title",
    "output_path",
    "command",
)


def _preview_tool_input(tool_name: str, tool_input: Any) -> str:
    if isinstance(tool_input, dict):
        for k in _PREVIEW_KEYS:
            if k in tool_input and tool_input[k]:
                v = str(tool_input[k])
                return v[:200] + ("…" if len(v) > 200 else "")
        return json.dumps(tool_input, default=str)[:200]
    return str(tool_input)[:200]


def _preview_tool_output(output: Any) -> str:
    if isinstance(output, str):
        return output[:300] + ("…" if len(output) > 300 else "")
    if isinstance(output, dict):
        return json.dumps(output, default=str)[:300]
    return str(output)[:300]


def run_agent(task: str, dataset_path: str, log: RunLog) -> dict[str, Any]:
    """Streamlit runs synchronously, the agent is async — bridge the two."""
    return asyncio.run(run_agent_async(task, dataset_path, log))
