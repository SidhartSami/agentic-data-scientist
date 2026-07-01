"""Chunked + embedded knowledge base persisted to ChromaDB.

Curated markdown docs in ``src/rag/docs/`` are split on H1–H3 headings,
embedded with sentence-transformers, and stored in a persistent ChromaDB
collection under ``outputs/_kb/``. First call lazily builds the index;
later calls hit disk and return in ~50ms.

No API calls (free, local); swap the embedder or store with a single-method
change.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Silence HuggingFace's "Loading weights" / progress-bar chatter before
# sentence-transformers / transformers are imported. These print to stderr,
# but on some MCP stdio transports the asyncio reader doesn't separate the
# streams cleanly — any non-JSON byte kills the JSON-RPC stream with
# ``Connection closed``. We disable them at the source.
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import chromadb  # noqa: E402
from chromadb.config import Settings  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

_ROOT = Path(__file__).resolve().parent
DOCS_DIR = _ROOT / "docs"
PERSIST_DIR = Path(__file__).resolve().parents[2] / "outputs" / "_kb"
COLLECTION_NAME = "junior_ds_kb"

# all-MiniLM-L6-v2: 22 MB on disk, ~80 MB RAM, solid retrieval quality for
# ~384-dim general text. Lazy-loaded so importing this module is cheap.
_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

_embedder: SentenceTransformer | None = None
_client: chromadb.api.ClientAPI | None = None


def _get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        # Belt-and-suspenders: even with HF_HUB_DISABLE_PROGRESS_BARS set, some
        # platforms still emit a stray "Loading weights" line on first load.
        # Redirect stdio at the file-descriptor level so the call cannot
        # pollute the MCP stdio JSON-RPC stream.
        with contextlib.redirect_stdout(open(os.devnull, "w")), contextlib.redirect_stderr(
            open(os.devnull, "w")
        ):
            _embedder = SentenceTransformer(_MODEL_NAME)
    return _embedder


def _get_client() -> chromadb.api.ClientAPI:
    global _client
    if _client is None:
        PERSIST_DIR.mkdir(parents=True, exist_ok=True)
        _client = chromadb.PersistentClient(
            path=str(PERSIST_DIR),
            settings=Settings(anonymized_telemetry=False, allow_reset=False),
        )
    return _client


_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)


def chunk_markdown(text: str, source: str) -> list[dict[str, Any]]:
    """Split on top-level headings (H1–H3) so chunks stay topic-sized."""
    chunks: list[dict[str, Any]] = []
    splits = list(_HEADING_RE.finditer(text))
    if not splits:
        body = text.strip()
        if body:
            chunks.append({"text": body, "heading": "(no heading)", "source": source})
        return chunks

    for idx, m in enumerate(splits):
        heading = m.group(2).strip()
        start = m.end()
        end = splits[idx + 1].start() if idx + 1 < len(splits) else len(text)
        body = text[start:end].strip()
        if not body:
            continue
        section_heading = heading if len(m.group(1)) <= 3 else "(parent)"
        chunks.append(
            {
                "text": body,
                "heading": section_heading,
                "source": source,
            }
        )
    return chunks


def _chunk_id(source: str, heading: str, idx: int) -> str:
    return hashlib.sha1(f"{source}::{heading}::{idx}".encode()).hexdigest()[:16]


def build_index(force: bool = False) -> dict[str, Any]:
    """Build (or rebuild) the KB index. Idempotent unless ``force``."""
    client = _get_client()
    existing = client.get_or_create_collection(COLLECTION_NAME)
    if existing.count() > 0 and not force:
        return {"status": "exists", "count": existing.count()}

    if force:
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
    col = client.get_or_create_collection(COLLECTION_NAME)

    embedder = _get_embedder()
    docs: list[str] = []
    ids: list[str] = []
    metas: list[dict[str, str]] = []
    idx = 0

    for path in sorted(DOCS_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for chunk in chunk_markdown(text, path.name):
            # Prefix heading so retrieval sees structural context.
            enriched = f"[{chunk['source']} › {chunk['heading']}]\n{chunk['text']}"
            docs.append(enriched)
            ids.append(_chunk_id(path.name, chunk["heading"], idx))
            metas.append({"source": chunk["source"], "heading": chunk["heading"]})
            idx += 1

    if not docs:
        return {"status": "empty", "count": 0}

    embeddings = embedder.encode(docs, show_progress_bar=False, batch_size=32).tolist()
    col.add(documents=docs, embeddings=embeddings, ids=ids, metadatas=metas)

    return {"status": "built", "count": len(docs), "sources": sorted({m["source"] for m in metas})}


@dataclass
class KBHit:
    content: str
    source: str
    heading: str
    score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "content": self.content,
            "source": self.source,
            "heading": self.heading,
            "score": round(self.score, 4),
        }


def search(query: str, top_k: int = 3) -> list[KBHit]:
    """Semantic search over the KB. Returns top-k hits by cosine similarity."""
    client = _get_client()
    col = client.get_or_create_collection(COLLECTION_NAME)

    if col.count() == 0:
        build_index()

    embedder = _get_embedder()
    q_emb = embedder.encode([query], show_progress_bar=False).tolist()

    n_results = max(1, min(top_k, col.count()))
    res = col.query(query_embeddings=q_emb, n_results=n_results)

    hits: list[KBHit] = []
    for i, doc in enumerate(res["documents"][0]):
        meta = res["metadatas"][0][i]
        # ChromaDB cosine distance in [0, 2]; similarity = 1 - dist/2.
        score = max(0.0, 1.0 - res["distances"][0][i] / 2.0)
        hits.append(
            KBHit(
                content=doc,
                source=meta.get("source", "?"),
                heading=meta.get("heading", "?"),
                score=score,
            )
        )
    return hits


if __name__ == "__main__":
    print("Building KB…")
    stats = build_index(force=True)
    print(f"  Status: {stats['status']}, count: {stats['count']}")
    print(f"  Sources: {stats.get('sources', [])}")
    print()
    print("Sample queries:")
    for q in [
        "best classifier for tabular churn data",
        "how to coerce TotalCharges from string to numeric",
        "when to use bar chart vs heatmap",
        "how to evaluate an imbalanced classifier",
    ]:
        print(f"\n  Q: {q}")
        for hit in search(q, top_k=2):
            preview = hit.content.replace("\n", " ")[:140]
            print(f"    - [{hit.source} › {hit.heading}] (score {hit.score:.3f}) {preview}…")
