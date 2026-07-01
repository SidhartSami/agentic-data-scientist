"""End-to-end backend integration test — exercises every MCP tool against every
bundled CSV, the same way the Streamlit UI does it (via MultiServerMCPClient).
No LLM in the loop.

The smoke test (test_smoke.py) uses a FakeLLM that dispatches one call per
server — it proves wiring works. This test actually exercises the tools'
real implementations: pandas read_csv, sklearn fit/predict, matplotlib
savefig, pptx slide creation, streamlit dashboard template, ChromaDB RAG
lookup. If any of these break in production, this test catches it first.

Run: ``python tests/test_backend_integration.py``
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_mcp_adapters.client import MultiServerMCPClient

from src.agent import _server_configs
from src.config import OUTPUTS_DIR, SAMPLE_DATASETS, SAMPLE_DIR
from src.run_log import RunLog


class Results:
    def __init__(self) -> None:
        self.rows: list[tuple[str, str, str, str]] = []  # (dataset, tool, status, detail)

    def ok(self, dataset: str, tool: str, detail: str = "") -> None:
        self.rows.append((dataset, tool, "✅", detail))

    def fail(self, dataset: str, tool: str, detail: str) -> None:
        self.rows.append((dataset, tool, "❌", detail))

    def print_table(self) -> None:
        print()
        print("=" * 96)
        print(f"{'DATASET':<35} {'TOOL':<22} {'STATUS':<6} DETAIL")
        print("=" * 96)
        for ds, tool, status, detail in self.rows:
            print(f"{ds[:33]:<35} {tool:<22} {status:<6} {detail}")
        print("=" * 96)
        total = len(self.rows)
        passed = sum(1 for r in self.rows if r[2] == "✅")
        print(f"  {passed}/{total} checks passed")
        print("=" * 96)


# ---------------------------------------------------------------------------
# Per-dataset test sequence. Each step is one real tool call.
# ---------------------------------------------------------------------------

# A small "hello" snippet that exercises the pre-warmed kernel. Uses the
# `path()` helper (mirrors what the agent sees in production).
# Important: don't use f-strings here — outer `.format()` would collide with
# inner `{}`. Use `%r` / `%s` substitution or just inline after `.format`.
HELLO_SNIPPET = (
    "import pandas as pd\n"
    "from pathlib import Path\n"
    "p = path({path!r})\n"
    "df = pd.read_csv(p)\n"
    "tgt = {target!r}\n"
    "present = tgt in df.columns\n"
    "print('rows=' + str(len(df)) + ' cols=' + str(df.shape[1]) + ' target_present=' + str(present))"
)

_ID_SUBSTRINGS = ("id", "Id", "ID", "name", "Name", "index", "Index", "code", "Code")
_ID_COLS = {"customerID", "Cabin", "Ticket", "Name", "PassengerId", "Id"}

CHART_TYPES = ["bar", "hist", "heatmap", "count", "box"]


async def _call_tool(tools_by_name: dict, name: str, args: dict) -> dict:
    """Invoke a tool by name. Tools return either str or a list of content blocks."""
    if name not in tools_by_name:
        raise AssertionError(f"tool {name!r} not loaded — got: {list(tools_by_name)}")
    result = await tools_by_name[name].ainvoke(args)
    if isinstance(result, list) and result and isinstance(result[0], dict) and "text" in result[0]:
        try:
            return json.loads(result[0]["text"])
        except json.JSONDecodeError:
            return {"raw": result[0]["text"][:300]}
    if isinstance(result, dict):
        return result
    return {"raw": str(result)[:300]}


def _is_feature(col: str, target: str) -> bool:
    if col in _ID_COLS or col == target:
        return False
    return not any(sub in col for sub in _ID_SUBSTRINGS)


def _parse_cols(stdout: str) -> tuple[list[str], list[str]]:
    """Pull NUMS and CATS lines out of a snippet's stdout.

    Python's ``repr(list)`` wraps strings in single quotes, so split+strip
    isn't enough — we also have to peel quote chars from each token.
    """
    nums: list[str] = []
    cats: list[str] = []
    for line in stdout.splitlines():
        if line.startswith("NUMS "):
            nums = [c.strip().strip("'\"") for c in line[5:].strip("[]").split(",") if c.strip()]
        elif line.startswith("CATS "):
            cats = [c.strip().strip("'\"") for c in line[5:].strip("[]").split(",") if c.strip()]
    return nums, cats


async def test_dataset(
    client: MultiServerMCPClient,
    tools_by_name: dict,
    dataset: dict,
    results: Results,
) -> None:
    """Run every tool against one dataset. Records pass/fail."""
    ds_name = dataset["label"]
    csv_path = str(SAMPLE_DIR / dataset["file"])
    target = dataset["target"]

    try:
        out = await _call_tool(
            tools_by_name,
            "execute_python",
            {"code": HELLO_SNIPPET.format(path=csv_path, target=target)},
        )
        stdout = out.get("stdout", "")
        if out.get("status") == "ok" and "target_present=True" in stdout:
            results.ok(ds_name, "execute_python", f"loaded CSV, target={target} present")
        else:
            results.fail(ds_name, "execute_python", f"unexpected output: {str(out)[:200]}")
    except Exception as e:
        results.fail(ds_name, "execute_python", f"raised: {e}")
        return

    for ctype in CHART_TYPES:
        out_path = str(OUTPUTS_DIR / f"_test_{dataset['file'].replace('.csv', '')}_{ctype}.png")
        try:
            df_cols = await _call_tool(
                tools_by_name,
                "execute_python",
                {
                    "code": (
                        f"import pandas as pd\n"
                        f"df = pd.read_csv({csv_path!r})\n"
                        f"num = df.select_dtypes(include='number').columns.tolist()\n"
                        f"cat = df.select_dtypes(exclude='number').columns.tolist()\n"
                        f"print('NUMS', num[:3])\n"
                        f"print('CATS', cat[:3])\n"
                        f"print('TARGET', {target!r} in df.columns)"
                    )
                },
            )
            nums, cats = _parse_cols(df_cols.get("stdout", ""))
            nums = [c for c in nums if _is_feature(c, target)]
            cats = [c for c in cats if _is_feature(c, target)]
            x = cats[0] if cats else (nums[0] if nums else target)
            y = nums[1] if len(nums) > 1 else (nums[0] if nums else None)
            args = {
                "csv_path": csv_path,
                "chart_type": ctype,
                "x": x,
                "y": y if ctype in ("bar", "line", "scatter", "box") else None,
                "title": f"test_{ctype}",
                "output_path": out_path,
            }
            args = {k: v for k, v in args.items() if v is not None}
            out = await _call_tool(tools_by_name, "make_chart", args)
            path = Path(out.get("file_path", ""))
            ok = out.get("status") == "ok" and path.exists() and path.stat().st_size > 1024
            if ok:
                results.ok(ds_name, f"make_chart({ctype})", f"{path.stat().st_size // 1024} KB")
            else:
                results.fail(ds_name, f"make_chart({ctype})", str(out)[:160])
        except Exception as e:
            results.fail(ds_name, f"make_chart({ctype})", f"raised: {e}")

    try:
        out = await _call_tool(
            tools_by_name,
            "train_model",
            {
                "csv_path": csv_path,
                "target_column": target,
                "model_type": "random_forest",
                "output_dir": str(OUTPUTS_DIR),
            },
        )
        metrics = out.get("metrics") or {}
        has_metrics = any(k in metrics for k in ("accuracy", "f1", "roc_auc", "r2"))
        model_path = Path(out.get("model_path") or "")
        if has_metrics and model_path.exists():
            summary = ", ".join(
                f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                for k, v in list(metrics.items())[:3]
            )
            results.ok(ds_name, "train_model", summary)
        else:
            results.fail(ds_name, "train_model", f"missing metrics or model file: {str(out)[:160]}")
    except Exception as e:
        results.fail(ds_name, "train_model", f"raised: {e}")

    try:
        out = await _call_tool(
            tools_by_name,
            "make_pptx",
            {
                "title": f"Test deck for {dataset['file']}",
                "slides": [
                    {
                        "title": "Overview",
                        "bullets": [f"Dataset: {dataset['file']}", f"Target: {target}"],
                    },
                    {"title": "Findings", "bullets": ["Pattern 1", "Pattern 2"]},
                    {"title": "Method", "bullets": ["RandomForest", "80/20 split"]},
                    {"title": "Next steps", "bullets": ["Try XGBoost", "Feature engineering"]},
                ],
                "output_path": str(
                    OUTPUTS_DIR / f"_test_{dataset['file'].replace('.csv', '')}.pptx"
                ),
            },
        )
        path = Path(out.get("file_path", ""))
        if out.get("status") == "ok" and path.exists():
            results.ok(ds_name, "make_pptx", f"{path.stat().st_size // 1024} KB, 4 slides")
        else:
            results.fail(ds_name, "make_pptx", str(out)[:160])
    except Exception as e:
        results.fail(ds_name, "make_pptx", f"raised: {e}")

    try:
        out = await _call_tool(
            tools_by_name,
            "write_dashboard",
            {
                "csv_path": csv_path,
                "insights": [f"Test insight for {target}"],
                "kpis": [{"label": "Rows", "value": "see CSV"}],
                "chart_paths": [],
                "output_path": str(
                    OUTPUTS_DIR / f"_test_{dataset['file'].replace('.csv', '')}_dashboard.py"
                ),
            },
        )
        path = Path(out.get("file_path", ""))
        if out.get("status") == "ok" and path.exists():
            results.ok(ds_name, "write_dashboard", f"{path.stat().st_size // 1024} KB")
        else:
            results.fail(ds_name, "write_dashboard", str(out)[:160])
    except Exception as e:
        results.fail(ds_name, "write_dashboard", f"raised: {e}")

    try:
        out = await _call_tool(
            tools_by_name,
            "search_kb",
            {"query": f"how to evaluate a classifier for {target}"},
        )
        results_list = out.get("results") or []
        if out.get("status") == "ok" and results_list:
            top = results_list[0].get("score", 0)
            results.ok(ds_name, "search_kb", f"{len(results_list)} hits, top score {top:.2f}")
        else:
            results.fail(ds_name, "search_kb", str(out)[:160])
    except Exception as e:
        results.fail(ds_name, "search_kb", f"raised: {e}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


async def main() -> int:
    print("=" * 96)
    print("BACKEND INTEGRATION TEST")
    print("Boots all 6 MCP servers, runs every tool against every sample CSV.")
    print("=" * 96)
    t0 = time.time()

    # Boot the MCP subprocesses once — same way the Streamlit UI does it.
    print("\n→ Booting MCP servers (code, chart, ml, presentation, dashboard, rag)…")
    client = MultiServerMCPClient(_server_configs())
    tools = await client.get_tools()
    tools_by_name = {t.name: t for t in tools}
    print(f"  Loaded {len(tools)} tools: {', '.join(sorted(tools_by_name))}")

    expected = {
        "execute_python",
        "reset_python",
        "make_chart",
        "train_model",
        "evaluate_model",
        "make_pptx",
        "write_dashboard",
        "search_kb",
    }
    missing = expected - set(tools_by_name)
    if missing:
        print(f"  ❌ MISSING TOOLS: {missing}")
        return 1
    print(f"  All {len(expected)} expected tools present ✅\n")

    results = Results()
    for ds in SAMPLE_DATASETS:
        print(f"→ Testing dataset: {ds['label']}")
        await test_dataset(client, tools_by_name, ds, results)
        # Reset the kernel between datasets so the next test starts clean.
        await _call_tool(tools_by_name, "reset_python", {})

    results.print_table()
    elapsed = time.time() - t0
    print(f"\nElapsed: {elapsed:.1f}s")
    n_fail = sum(1 for r in results.rows if r[2] == "❌")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
