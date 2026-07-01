"""MCP server: ``make_chart`` — CSV column → PNG via matplotlib/seaborn."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

# matplotlib must pick a non-interactive backend before pyplot is imported
# (transitively via seaborn). Without this, headless servers crash on import.
import matplotlib

matplotlib.use("Agg")  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from mcp.server import Server  # noqa: E402
from mcp.server.stdio import stdio_server  # noqa: E402
import mcp.types as types  # noqa: E402

CHART_TYPES = ("bar", "line", "scatter", "heatmap", "hist", "box", "count")

SCHEMA = {
    "type": "object",
    "properties": {
        "csv_path": {
            "type": "string",
            "description": "Absolute or relative path to the CSV to read.",
        },
        "chart_type": {
            "type": "string",
            "enum": list(CHART_TYPES),
            "description": "Type of chart to render.",
        },
        "x": {
            "type": "string",
            "description": "Column for the X axis (or single column for hist/box/count). Not used for heatmap.",
        },
        "y": {
            "type": "string",
            "description": "Column for the Y axis (numeric). Required for bar/line/scatter/box.",
        },
        "hue": {"type": "string", "description": "Optional column to colour / group by."},
        "title": {
            "type": "string",
            "description": "Chart title. Defaults to '<chart_type> of <x>'.",
        },
        "output_path": {
            "type": "string",
            "description": "Absolute path where the PNG will be written.",
        },
        "top_n": {
            "type": "integer",
            "description": "If set, limit bar/count to top-N categories by frequency.",
            "minimum": 1,
        },
    },
    "required": ["csv_path", "chart_type", "output_path"],
}


app = Server("chart_server")


def _summary(df: pd.DataFrame) -> str:
    return f"{len(df):,} rows × {df.shape[1]} cols"


def _coerce_numeric(series: pd.Series) -> pd.Series:
    # Telco ships TotalCharges as strings; most columns are already numeric,
    # and the check below keeps truly-categorical data untouched.
    return pd.to_numeric(series, errors="coerce")


@app.list_tools()
async def list_tools() -> list[types.Tool]:
    return [
        types.Tool(
            name="make_chart",
            description=(
                "Create a chart from a CSV file and save it as a PNG. "
                "Supported chart_type values: bar (x=categorical, y=numeric), "
                "line (x=ordered, y=numeric), scatter (x=numeric, y=numeric), "
                "hist (x=numeric), box (x=categorical, y=numeric), "
                "count (x=categorical — row counts), heatmap (correlation of all numeric columns)."
            ),
            inputSchema=SCHEMA,
        )
    ]


@app.call_tool()
async def call_tool(name: str, arguments: dict[str, Any]) -> list[types.ContentBlock]:
    if name != "make_chart":
        return [
            types.TextContent(
                type="text", text=json.dumps({"status": "error", "error": f"unknown tool: {name}"})
            )
        ]

    try:
        csv_path = arguments["csv_path"]
        chart_type = arguments["chart_type"]
        x = arguments.get("x")
        y = arguments.get("y")
        hue = arguments.get("hue")
        title = arguments.get("title")
        output_path = arguments["output_path"]
        top_n = arguments.get("top_n")

        if chart_type not in CHART_TYPES:
            return [
                types.TextContent(
                    type="text",
                    text=json.dumps(
                        {"status": "error", "error": f"unsupported chart_type: {chart_type}"}
                    ),
                )
            ]

        path = Path(csv_path)
        if not path.exists():
            return [
                types.TextContent(
                    type="text",
                    text=json.dumps({"status": "error", "error": f"CSV not found: {csv_path}"}),
                )
            ]

        df = pd.read_csv(path)
        for col in df.select_dtypes(include="object").columns:
            coerced = _coerce_numeric(df[col])
            # Adopt the coerced column only when it didn't degrade coverage;
            # otherwise we'd silently turn "Yes"/"No" into NaN.
            if coerced.notna().sum() >= df[col].notna().sum() * 0.9:
                df[col] = coerced

        if top_n and chart_type in {"bar", "count"} and x:
            top_cats = df[x].value_counts().head(top_n).index
            df = df[df[x].isin(top_cats)]

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        sns.set_theme(style="whitegrid")
        fig, ax = plt.subplots(figsize=(10, 6))

        if chart_type == "bar":
            sns.barplot(data=df, x=x, y=y, hue=hue, ax=ax)
        elif chart_type == "line":
            sns.lineplot(data=df, x=x, y=y, hue=hue, ax=ax, marker="o")
        elif chart_type == "scatter":
            sns.scatterplot(data=df, x=x, y=y, hue=hue, ax=ax, alpha=0.6)
        elif chart_type == "hist":
            sns.histplot(data=df, x=x, hue=hue, ax=ax, kde=True, bins=30)
        elif chart_type == "box":
            sns.boxplot(data=df, x=x, y=y, hue=hue, ax=ax)
        elif chart_type == "count":
            sns.countplot(data=df, x=x, hue=hue, ax=ax, order=df[x].value_counts().index)
        elif chart_type == "heatmap":
            numeric = df.select_dtypes(include="number")
            corr = numeric.corr()
            sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax, cbar=True)

        ax.set_title(title or f"{chart_type.title()} — {x or 'auto'}")
        if x and df[x].dtype == "object":
            plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(output_path, dpi=120, bbox_inches="tight")
        plt.close(fig)

        return [
            types.TextContent(
                type="text",
                text=json.dumps(
                    {
                        "status": "ok",
                        "file_path": str(Path(output_path).resolve()),
                        "chart_type": chart_type,
                        "data_summary": _summary(df),
                        "title": ax.get_title(),
                    }
                ),
            )
        ]
    except Exception as e:
        return [
            types.TextContent(
                type="text",
                text=json.dumps(
                    {
                        "status": "error",
                        "error": str(e),
                        "error_type": type(e).__name__,
                    }
                ),
            )
        ]


async def main() -> None:
    async with stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
