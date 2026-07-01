"""MCP server: ``make_pptx`` — title slide + per-entry content slides with optional embedded PNGs."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from mcp.server import Server
from mcp.server.stdio import stdio_server
import mcp.types as types
from pptx import Presentation
from pptx.util import Inches, Pt

SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string", "description": "Deck title (also title slide text)."},
        "slides": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "bullets": {"type": "array", "items": {"type": "string"}},
                    "chart_path": {"type": "string"},
                },
                "required": ["title", "bullets"],
            },
        },
        "output_path": {"type": "string"},
    },
    "required": ["title", "slides", "output_path"],
}


app = Server("presentation_server")


def _add_bullets(
    slide, bullets: list[str], left: float, top: float, width: float, height: float
) -> None:
    if not bullets:
        return
    txbox = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = txbox.text_frame
    tf.word_wrap = True
    tf.text = bullets[0]
    for b in bullets[1:]:
        p = tf.add_paragraph()
        p.text = b
        p.level = 0
        for run in p.runs:
            run.font.size = Pt(16)


def _add_image_safe(slide, chart_path: str, left: float, top: float, width: float) -> None:
    p = Path(chart_path)
    if not p.exists():
        return
    slide.shapes.add_picture(str(p), Inches(left), Inches(top), width=Inches(width))


@app.list_tools()
async def list_tools() -> list[types.Tool]:
    return [
        types.Tool(
            name="make_pptx",
            description=(
                "Generate a .pptx deck: a title slide plus one content slide "
                "per entry. Each content slide has a title, bullet list, and "
                "(optionally) a chart PNG embedded on the right side."
            ),
            inputSchema=SCHEMA,
        )
    ]


@app.call_tool()
async def call_tool(name: str, arguments: dict[str, Any]) -> list[types.ContentBlock]:
    if name != "make_pptx":
        return [
            types.TextContent(
                type="text", text=json.dumps({"status": "error", "error": f"unknown tool: {name}"})
            )
        ]

    try:
        title = arguments["title"]
        slides = arguments["slides"]
        output_path = Path(arguments["output_path"])
        output_path.parent.mkdir(parents=True, exist_ok=True)

        prs = Presentation()

        title_slide = prs.slides.add_slide(prs.slide_layouts[0])
        title_slide.shapes.title.text = title
        for placeholder in title_slide.placeholders:
            if placeholder.placeholder_format.idx != 0:
                try:
                    placeholder.text = "Junior Data Scientist FTE — auto-generated analysis"
                except Exception:
                    pass

        for spec in slides:
            slide = prs.slides.add_slide(prs.slide_layouts[1])
            slide.shapes.title.text = spec.get("title", "")
            bullets = spec.get("bullets", []) or []
            chart_path = spec.get("chart_path")

            if chart_path and Path(chart_path).exists():
                # Two-column layout: bullets left, chart right.
                _add_bullets(slide, bullets, left=0.4, top=1.3, width=5.3, height=6.0)
                _add_image_safe(slide, chart_path, left=6.0, top=1.3, width=4.0)
            else:
                _add_bullets(slide, bullets, left=0.6, top=1.4, width=9.0, height=6.0)

        prs.save(str(output_path))
        return [
            types.TextContent(
                type="text",
                text=json.dumps(
                    {
                        "status": "ok",
                        "file_path": str(output_path.resolve()),
                        "n_slides": len(prs.slides),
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
