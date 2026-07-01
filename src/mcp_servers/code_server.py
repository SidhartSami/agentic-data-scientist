"""MCP server: sandboxed Python execution with a persistent namespace.

Variables, imports, and definitions carry over between calls — that's the
"kernel" semantics the agent expects. For the demo we use plain ``exec()``
inside this process with a hard wall-clock timeout. True sandboxing is out
of scope for an operator's own machine where the inputs come from a
prompted LLM.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import time
from typing import Any

from mcp.server import Server
from mcp.server.stdio import stdio_server
import mcp.types as types

EXEC_TIMEOUT_S = 90.0

EXEC_SCHEMA = {
    "type": "object",
    "properties": {
        "code": {
            "type": "string",
            "description": "Python source to execute. Multi-statement is fine; use print() for visible output.",
        },
    },
    "required": ["code"],
}


app = Server("code_server")

# Pre-load heavy libraries at server start. Cold imports of pandas + matplotlib
# + sklearn + seaborn inside the MCP worker thread + event loop hang for ~90s
# for reasons we couldn't pin down; doing the import once in the main thread
# is fast and the namespace then exposes them to the agent immediately.
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")  # headless backend; no DISPLAY required
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402
import sklearn  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402,F401
from sklearn.linear_model import LogisticRegression  # noqa: E402,F401
from sklearn.model_selection import train_test_split  # noqa: E402,F401
from sklearn.metrics import (  # noqa: E402,F401
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.preprocessing import LabelEncoder, StandardScaler  # noqa: E402,F401
from pathlib import Path  # noqa: E402,F401


def _safe_path(p) -> "Path":
    """Normalise any path-like to forward slashes.

    The agent often writes Windows paths as ``r"C:\\path\\with\\backslashes"``,
    but Python's ``\\t`` inside an ``open()`` call is interpreted as TAB,
    causing ``OSError: [Errno 22] Invalid argument``. Routing through forward
    slashes avoids the escape entirely.
    """
    return Path(str(p).replace("\\", "/"))


_namespace: dict[str, Any] = {
    "__name__": "__mcp_code_server__",
    "__builtins__": __builtins__,
    "pd": pd,
    "np": np,
    "plt": plt,
    "sns": sns,
    "sklearn": sklearn,
    "Path": Path,
    "path": _safe_path,
}


def _reset_namespace() -> None:
    _namespace.clear()
    _namespace["__name__"] = "__mcp_code_server__"
    _namespace["__builtins__"] = __builtins__


def _exec_sync(code: str) -> None:
    exec(compile(code, "<mcp>", "exec"), _namespace)


async def _run_with_timeout(code: str, timeout_s: float):
    """Run ``exec`` in a worker thread so the asyncio loop keeps servicing MCP."""
    loop = asyncio.get_running_loop()
    try:
        await asyncio.wait_for(loop.run_in_executor(None, _exec_sync, code), timeout=timeout_s)
        return True, None
    except asyncio.TimeoutError:
        return False, f"Execution exceeded {timeout_s:g}s timeout — future calls may hang."
    except Exception as e:
        return False, e


@app.list_tools()
async def list_tools() -> list[types.Tool]:
    return [
        types.Tool(
            name="execute_python",
            description=(
                "Execute Python code in a persistent namespace. Variables, "
                "imports, and definitions carry over between calls. Use print() "
                "to make output visible. Use this for EVERY numeric/dataframe "
                "operation — do not estimate values."
            ),
            inputSchema=EXEC_SCHEMA,
        ),
        types.Tool(
            name="reset_python",
            description="Reset the Python namespace to empty (forget all variables and imports).",
            inputSchema={"type": "object", "properties": {}},
        ),
    ]


@app.call_tool()
async def call_tool(name: str, arguments: dict[str, Any]) -> list[types.ContentBlock]:
    if name == "reset_python":
        _reset_namespace()
        return [types.TextContent(type="text", text=json.dumps({"status": "ok", "reset": True}))]
    if name == "execute_python":
        return await _execute(arguments.get("code", ""))
    return [
        types.TextContent(
            type="text", text=json.dumps({"status": "error", "error": f"unknown tool: {name}"})
        )
    ]


# 4000-char cap on returned stdout/stderr keeps long-running agents from
# burning through their LLM context on a verbose df.head().
_OUTPUT_TAIL = 4000
_ERR_TAIL = 2000


async def _execute(code: str) -> list[types.TextBlock]:
    stdout, stderr = io.StringIO(), io.StringIO()
    t0 = time.time()
    # Note: redirect_stdout inside the worker thread is best-effort because
    # the redirections live in the calling thread's context. Variable state
    # is the load-bearing signal; stdout is mostly diagnostic.
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        ok, info = await _run_with_timeout(code, EXEC_TIMEOUT_S)
    elapsed = time.time() - t0

    user_vars = {
        k: type(v).__name__
        for k, v in _namespace.items()
        if not k.startswith("_") and k != "__builtins__"
    }

    if ok:
        return [
            types.TextContent(
                type="text",
                text=json.dumps(
                    {
                        "status": "ok",
                        "stdout": stdout.getvalue()[-_OUTPUT_TAIL:],
                        "stderr": stderr.getvalue()[-_ERR_TAIL:],
                        "elapsed_seconds": round(elapsed, 3),
                        "namespace_keys": user_vars,
                    }
                ),
            )
        ]

    if isinstance(info, str):
        return [
            types.TextContent(
                type="text",
                text=json.dumps(
                    {
                        "status": "error",
                        "stdout": stdout.getvalue()[-_ERR_TAIL:],
                        "stderr": stderr.getvalue()[-_ERR_TAIL:],
                        "elapsed_seconds": round(elapsed, 3),
                        "namespace_keys": user_vars,
                        "error": info,
                    }
                ),
            )
        ]

    return [
        types.TextContent(
            type="text",
            text=json.dumps(
                {
                    "status": "error",
                    "stdout": stdout.getvalue()[-_ERR_TAIL:],
                    "stderr": stderr.getvalue()[-_ERR_TAIL:],
                    "elapsed_seconds": round(elapsed, 3),
                    "namespace_keys": user_vars,
                    "error": str(info),
                    "error_type": type(info).__name__,
                }
            ),
        )
    ]


async def main() -> None:
    async with stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
