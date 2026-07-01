"""End-to-end smoke test using a fake LLM — exercises the agent wiring without API costs.

Run with: ``python tests/test_smoke.py``
"""

from __future__ import annotations

import asyncio
import shutil
import sys
import time
from pathlib import Path

# Repo root on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.run_log import RunLog


class FakeLLM:
    """Deterministic stand-in for the chat model. Pre-scripts a fixed tool-call
    sequence so the smoke test exercises each MCP server exactly once."""

    def __init__(self) -> None:
        self.call_count = 0
        self._tools: list = []

    # LangChain's create_agent() calls model.bind_tools(tools) and uses the
    # returned object; we just return self.
    def bind_tools(self, tools, **_kwargs):  # noqa: ANN001, ARG002
        self._tools = tools
        return self

    async def ainvoke(self, messages, **kwargs):  # noqa: ANN001, ARG002
        return self.invoke(messages)

    def invoke(self, messages, **kwargs):  # noqa: ANN001, ARG002
        from langchain_core.messages import AIMessage

        self.call_count += 1
        dataset = "C:/Coding/AI/data-scientist-fte/data/sample/telco_churn.csv"
        out_dir = "C:/Coding/AI/data-scientist-fte/outputs"

        if self.call_count == 1:
            return AIMessage(
                content="I'll profile, chart, model, deck, dashboard.",
                tool_calls=[
                    {
                        "id": "call_1",
                        "name": "execute_python",
                        "args": {
                            "code": (
                                f"df = pd.read_csv(path({dataset!r}))\n"
                                "df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')\n"
                                "print('rows', len(df))\n"
                                "print('cols', len(df.columns))\n"
                                "print('churn_rate', (df.Churn == 'Yes').mean())\n"
                                f"df.to_csv(path({out_dir + '/cleaned_data.csv'!r}), index=False)\n"
                            )
                        },
                    }
                ],
            )
        if self.call_count == 2:
            return AIMessage(
                content="Chart.",
                tool_calls=[
                    {
                        "id": "call_2",
                        "name": "make_chart",
                        "args": {
                            "csv_path": dataset,
                            "chart_type": "count",
                            "x": "Churn",
                            "title": "Churn distribution",
                            "output_path": out_dir + "/chart_churn.png",
                        },
                    }
                ],
            )
        if self.call_count == 3:
            return AIMessage(
                content="Model.",
                tool_calls=[
                    {
                        "id": "call_3",
                        "name": "train_model",
                        "args": {
                            "csv_path": out_dir + "/cleaned_data.csv",
                            "target_column": "Churn",
                            "output_dir": out_dir,
                            "model_type": "random_forest",
                        },
                    }
                ],
            )
        if self.call_count == 4:
            return AIMessage(
                content="Deck.",
                tool_calls=[
                    {
                        "id": "call_4",
                        "name": "make_pptx",
                        "args": {
                            "title": "Telco Churn Analysis",
                            "slides": [
                                {
                                    "title": "Overview",
                                    "bullets": ["7043 customers", "26.5% churn"],
                                    "chart_path": out_dir + "/chart_churn.png",
                                },
                                {
                                    "title": "Model",
                                    "bullets": ["Random Forest", "ROC-AUC in metrics.json"],
                                },
                            ],
                            "output_path": out_dir + "/smoke_test.pptx",
                        },
                    }
                ],
            )
        if self.call_count == 5:
            return AIMessage(
                content="Dashboard.",
                tool_calls=[
                    {
                        "id": "call_5",
                        "name": "write_dashboard",
                        "args": {
                            "csv_path": dataset,
                            "chart_paths": [out_dir + "/chart_churn.png"],
                            "kpis": [{"label": "Rows", "value": "7,043"}],
                            "insights": ["Smoke test insight"],
                            "title": "Smoke Test Dashboard",
                            "output_path": out_dir + "/dashboard.py",
                            "port": 8590,
                        },
                    }
                ],
            )
        return AIMessage(
            content="DELIVERABLES READY\n- outputs/chart_churn.png\n- outputs/smoke_test.pptx\n- outputs/dashboard.py"
        )


def _wipe_outputs() -> None:
    outputs = Path("outputs")
    outputs.mkdir(exist_ok=True)
    for f in outputs.iterdir():
        if f.name == ".gitkeep":
            continue
        if f.is_dir():
            shutil.rmtree(f, ignore_errors=True)
        else:
            try:
                f.unlink()
            except OSError:
                pass


def _format_size(n: int) -> str:
    if n > 1024 * 1024:
        return f"{n / 1024 / 1024:.1f} MB"
    if n > 1024:
        return f"{n / 1024:.1f} KB"
    return f"{n} B"


async def main() -> int:
    """Run the agent end-to-end with the fake LLM."""
    import src.agent as agent_mod
    from langchain.agents import create_agent
    from langchain_mcp_adapters.client import MultiServerMCPClient

    _wipe_outputs()

    # Monkey-patch the LLM factory so we don't need a real key.
    agent_mod.get_llm = lambda temperature=0.2: FakeLLM()

    cfg = agent_mod._server_configs()
    client = MultiServerMCPClient(cfg)
    tools = await client.get_tools()
    print(f"Loaded {len(tools)} MCP tools: {[t.name for t in tools]}")

    fake_llm = FakeLLM()
    agent = create_agent(
        model=fake_llm,
        tools=tools,
        system_prompt=agent_mod.load_system_prompt(),
        debug=False,
    )

    log = RunLog()
    log.info("🤖 Smoke test agent starting")
    dataset_path = str(Path("data/sample/telco_churn.csv").resolve())
    log.info(f"📂 Dataset: {dataset_path}")

    user_msg = agent_mod._build_user_message("Run the smoke test plan", dataset_path)
    inputs = {"messages": [{"role": "user", "content": user_msg}]}

    final_output = None
    t0 = time.time()
    try:
        async for event in agent.astream_events(inputs, version="v2"):
            kind = event.get("event", "")
            name = event.get("name", "")
            data = event.get("data", {}) or {}
            if kind == "on_tool_start":
                log.tool_call(name, str(data.get("input", {}))[:120])
            elif kind == "on_tool_end":
                log.tool_result(name, str(data.get("output", ""))[:120])
            elif kind == "on_chain_end" and name in ("LangGraph", "agent"):
                out = data.get("output", {})
                if isinstance(out, dict) and "messages" in out:
                    msgs = out["messages"]
                    if msgs and hasattr(msgs[-1], "content"):
                        final_output = msgs[-1].content
    except Exception as e:
        log.error(f"Agent failed: {e}")
        return 1

    elapsed = time.time() - t0
    log.finish()
    print()
    print(f"=== Done in {elapsed:.1f}s ===")
    print(f"Final: {str(final_output)[:300]}")
    print()
    print("Captured events:")
    for ev in log.snapshot():
        ts = time.strftime("%H:%M:%S", time.localtime(ev.timestamp))
        msg = ev.message if len(ev.message) < 90 else ev.message[:90] + "…"
        print(f"  [{ts}] [{ev.event_type}] {msg}")

    print()
    print("=== Produced artifacts ===")
    outputs = Path("outputs")
    for p in sorted(outputs.iterdir()):
        if p.name == ".gitkeep":
            continue
        kind = "📁" if p.is_dir() else "📄"
        print(f"  {kind} {p.name} ({_format_size(p.stat().st_size)})")

    expected = {
        "chart_churn.png",
        "smoke_test.pptx",
        "cleaned_data.csv",
        "dashboard.py",
        "dashboard_info.json",
        "model.pkl",
        "metrics.json",
        "confusion_matrix.png",
    }
    missing = expected - {p.name for p in outputs.iterdir() if p.is_file()}
    if missing:
        print(f"\n❌ Missing: {missing}")
        return 1
    print("\n✅ All expected artifacts present.")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
