"""MCP server: ``search_kb`` — semantic search over a ChromaDB-backed knowledge base."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from mcp.server import Server
from mcp.server.stdio import stdio_server
import mcp.types as types

# ``rag`` isn't on sys.path when launched via ``python -m``.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from rag.knowledge_base import build_index, search  # noqa: E402

_SEARCH_SCHEMA = {
    "type": "object",
    "properties": {
        "query": {
            "type": "string",
            "description": (
                "Natural-language question or phrase to look up. The retriever "
                "ranks chunks by semantic similarity to this string. Examples: "
                "'best classifier for tabular churn data', 'how to coerce "
                "TotalCharges', 'when to use bar vs heatmap'."
            ),
        },
        "top_k": {
            "type": "integer",
            "description": "Number of chunks to return (default 3, max 8).",
            "minimum": 1,
            "maximum": 8,
        },
    },
    "required": ["query"],
}


app = Server("rag_server")
_INDEX_READY = False

# The underlying sentence-transformers encode() is not always thread-safe,
# and the LLM frequently batches two search_kb calls in parallel during
# planning. Serialize all KB access through one lock.
_SEARCH_LOCK = asyncio.Lock()


async def _ensure_index() -> None:
    global _INDEX_READY
    if _INDEX_READY:
        return
    async with _SEARCH_LOCK:
        if _INDEX_READY:
            return
        await asyncio.get_running_loop().run_in_executor(None, build_index)
        _INDEX_READY = True


@app.list_tools()
async def list_tools() -> list[types.Tool]:
    return [
        types.Tool(
            name="search_kb",
            description=(
                "Semantic search over the agent's curated knowledge base "
                "(pandas, sklearn, chart selection, plan template, MCP tools, "
                "data science best practices). Call this BEFORE non-trivial "
                "decisions: which model to train, which chart type to use, "
                "how to interpret a metric. Do not estimate — consult the KB."
            ),
            inputSchema=_SEARCH_SCHEMA,
        ),
    ]


@app.call_tool()
async def call_tool(name: str, arguments: dict[str, Any]) -> list[types.ContentBlock]:
    if name != "search_kb":
        return [
            types.TextContent(
                type="text", text=json.dumps({"status": "error", "error": f"unknown tool: {name}"})
            )
        ]

    query = arguments.get("query", "").strip()
    if not query:
        return [
            types.TextContent(
                type="text", text=json.dumps({"status": "error", "error": "query is required"})
            )
        ]

    top_k = int(arguments.get("top_k", 3))

    await _ensure_index()
    loop = asyncio.get_running_loop()
    async with _SEARCH_LOCK:
        hits = await loop.run_in_executor(None, lambda: search(query, top_k=top_k))

    return [
        types.TextContent(
            type="text",
            text=json.dumps(
                {
                    "status": "ok",
                    "query": query,
                    "count": len(hits),
                    "results": [h.to_dict() for h in hits],
                }
            ),
        )
    ]


async def main() -> None:
    # Pre-warm BEFORE the listener accepts messages — the first model load is
    # the slowest part of the system, and any HF progress-bar output during a
    # live tool call would corrupt the JSON-RPC stream.
    await asyncio.get_running_loop().run_in_executor(None, build_index)
    global _INDEX_READY
    _INDEX_READY = True
    async with stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
