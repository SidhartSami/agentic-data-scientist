"""Streamlit UI for Junior Data Scientist FTE.

Run with:
    streamlit run src/app.py
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd  # noqa: E402  — used in the artifact tabs
import streamlit as st

from src.config import (  # noqa: E402
    OUTPUTS_DIR,
    SAMPLE_DATASETS,
    get_api_key,
)
from src.run_log import LogEvent, RunLog  # noqa: E402

OUTPUTS_DIR.mkdir(exist_ok=True)


def _is_port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        try:
            s.connect(("127.0.0.1", port))
            return True
        except OSError:
            return False


def _wait_for_port(port: int, timeout_s: float = 45.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if _is_port_in_use(port):
            time.sleep(1.5)
            return True
        time.sleep(0.5)
    return False


def _stop_dashboard() -> None:
    proc = st.session_state.get("dashboard_proc")
    if proc is not None and proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
    st.session_state.dashboard_proc = None
    st.session_state.dashboard_url = None
    st.session_state.dashboard_pid = None


def _maybe_launch_dashboard() -> None:
    info_path = OUTPUTS_DIR / "dashboard_info.json"
    if not info_path.exists():
        return
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
    except Exception:
        return
    dash_path = Path(info["file_path"])
    if not dash_path.exists():
        return
    port = int(info.get("port") or 8502)
    if st.session_state.get("dashboard_pid"):
        proc = st.session_state.dashboard_proc
        if proc is not None and proc.poll() is None:
            st.session_state.dashboard_url = info.get("url")
            return
        _stop_dashboard()
    if _is_port_in_use(port):
        st.session_state.dashboard_url = info.get("url")
        st.session_state.dashboard_pid = -1
        return
    log_path = OUTPUTS_DIR / f"_dashboard_{port}.log"
    log_fh = log_path.open("w", encoding="utf-8")
    log_fh.flush()
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(dash_path),
        "--server.port",
        str(port),
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false",
    ]
    env = os.environ.copy()
    kwargs = {
        "stdin": subprocess.DEVNULL,
        "stdout": log_fh,
        "stderr": subprocess.STDOUT,
        "env": env,
        "cwd": str(dash_path.parent),
    }
    # Keep the dashboard as a child of this Streamlit process — when Streamlit
    # exits, the dashboard dies with it. We track the Popen handle for teardown.
    proc = subprocess.Popen(cmd, **kwargs)
    log_fh.close()
    if _wait_for_port(port):
        st.session_state.dashboard_proc = proc
        st.session_state.dashboard_url = info.get("url")
        st.session_state.dashboard_pid = proc.pid
    else:
        st.session_state.dashboard_url = None
        st.session_state.dashboard_pid = None


def _is_thread_alive() -> bool:
    t = st.session_state.worker_thread
    return t is not None and t.is_alive()


def _start_run(task: str, ds_path: str) -> None:
    from src.agent import run_agent

    # Tear down any previously-launched dashboard so a new run gets a fresh URL.
    _stop_dashboard()

    log = RunLog()
    st.session_state.run_log = log

    def _runner() -> None:
        try:
            run_agent(task, ds_path, log)
        except Exception as e:
            log.error(f"Runner crashed: {e}")
            log.finish(error=str(e))

    t = threading.Thread(target=_runner, daemon=True, name="jds-agent")
    t.start()
    st.session_state.worker_thread = t


def _render_event(ev: LogEvent) -> None:
    ts = time.strftime("%H:%M:%S", time.localtime(ev.timestamp))
    if ev.event_type == "tool_call":
        st.markdown(f"`{ts}` &nbsp; {ev.message}")
    elif ev.event_type == "tool_result":
        msg = ev.message if len(ev.message) < 600 else ev.message[:600] + "…"
        with st.expander(f"`{ts}` ↳ {ev.data.get('tool', 'tool')} result", expanded=False):
            st.code(msg, language="text")
    elif ev.event_type == "error":
        st.error(f"`{ts}` {ev.message}")
    elif ev.event_type == "done":
        if ev.data.get("error"):
            st.error(f"`{ts}` {ev.message}")
        else:
            st.success(f"`{ts}` {ev.message}")
    elif ev.event_type == "step":
        st.markdown(f"`{ts}` &nbsp; *{ev.message}*")
    else:
        st.markdown(f"`{ts}` &nbsp; {ev.message}")


def _render_plan_panel() -> None:
    plan_path = OUTPUTS_DIR / "plan.md"
    st.divider()
    with st.expander("📋 Plan (live)", expanded=True):
        if not plan_path.exists():
            st.caption("_Waiting for the agent to write plan.md…_")
            return
        try:
            text = plan_path.read_text(encoding="utf-8")
        except OSError:
            st.caption("_plan.md locked, retrying…_")
            return
        total = text.count("- [ ]") + text.count("- [x]")
        done = text.count("- [x]")
        if total:
            st.progress(done / max(total, 1), text=f"{done}/{total} phases complete")
        st.markdown(text)


def _render_kb_panel() -> None:
    log_obj = st.session_state.run_log
    if log_obj is None:
        return
    events = log_obj.snapshot()
    kb_calls = [
        e for e in events if e.event_type == "tool_call" and e.data.get("tool") == "search_kb"
    ]
    if not kb_calls:
        return
    st.divider()
    with st.expander(f"🧠 Knowledge base consultations ({len(kb_calls)})", expanded=False):
        for ev in kb_calls:
            preview = ev.message if len(ev.message) < 200 else ev.message[:200] + "…"
            st.markdown(f"• `{ev.data.get('tool')}` &nbsp; {preview}")


def _render_artifacts() -> None:
    st.divider()
    st.markdown("### 📦 Deliverables")

    artifacts = sorted(
        [p for p in OUTPUTS_DIR.iterdir() if p.name not in (".gitkeep",)],
        key=lambda p: (p.is_file(), p.name),
    )
    if not artifacts:
        st.info("No artifacts were produced. Check the log above.")
        return

    tabs = st.tabs(
        [
            "📑 PPTX",
            "📊 Dashboard",
            "🖼 Charts",
            "📋 Plan & Report",
            "🤖 Model",
            "🧠 KB",
            "📁 All files",
        ]
    )

    with tabs[0]:
        pptx_files = [p for p in artifacts if p.suffix == ".pptx"]
        if pptx_files:
            for p in pptx_files:
                with open(p, "rb") as f:
                    st.download_button(
                        label=f"📥 Download {p.name}",
                        data=f.read(),
                        file_name=p.name,
                        mime="application/vnd.openxmlformats-officedocument.presentationml.presentation",
                        use_container_width=True,
                    )
        else:
            st.info("No PPTX was produced.")

    with tabs[1]:
        url = st.session_state.get("dashboard_url")
        pid = st.session_state.get("dashboard_pid")
        info_path = OUTPUTS_DIR / "dashboard_info.json"
        info = {}
        if info_path.exists():
            try:
                info = json.loads(info_path.read_text(encoding="utf-8"))
                if not url:
                    url = info.get("url")
            except Exception:
                pass
        if url:
            st.success(f"✅ Dashboard live at: [{url}]({url})")
            if pid and pid != -1:
                st.caption(f"Process PID: `{pid}` · stop with the 🧹 Clear outputs button below.")
        else:
            st.info("Dashboard URL unknown — check the log.")

        dash_files = [p for p in artifacts if p.name == "dashboard.py"]
        if dash_files:
            with st.expander("📄 View dashboard.py source"):
                st.code(dash_files[0].read_text(encoding="utf-8"), language="python")
            st.caption(
                f"To re-run manually: `streamlit run {dash_files[0]}` "
                f"(edit `port` in `.env` if 8502 is taken)."
            )

        if info and not st.session_state.get("dashboard_proc"):
            if st.button("🚀 Launch dashboard now", use_container_width=True):
                _maybe_launch_dashboard()
                st.rerun()

    with tabs[2]:
        png_files = sorted(p for p in artifacts if p.suffix.lower() == ".png")
        if png_files:
            grid = st.columns(2)
            for i, p in enumerate(png_files):
                with grid[i % 2]:
                    caption = p.stem.replace("_", " ").title()
                    if "matrix" in p.stem or "roc" in p.stem:
                        caption = f"📈 {caption}"
                    st.image(str(p), caption=caption, use_container_width=True)
        else:
            st.info("No charts were produced.")

    with tabs[3]:
        md_files = [p for p in artifacts if p.suffix == ".md"]
        if md_files:
            for p in md_files:
                with st.expander(f"📄 {p.name}", expanded=True):
                    st.markdown(p.read_text(encoding="utf-8"))
        else:
            log_obj = st.session_state.run_log
            if log_obj:
                final_events = [
                    e for e in log_obj.snapshot() if "DELIVERABLES READY" in str(e.message)
                ]
                if final_events:
                    st.markdown(final_events[-1].message)
                else:
                    st.info("No markdown report. The agent's final answer is in the log.")
            else:
                st.info("No markdown report.")

    with tabs[4]:
        mj = OUTPUTS_DIR / "metrics.json"
        if mj.exists():
            st.markdown("#### 📊 Metrics")
            st.json(json.loads(mj.read_text(encoding="utf-8")))
        pkl = OUTPUTS_DIR / "model.pkl"
        if pkl.exists():
            size_mb = pkl.stat().st_size / 1024 / 1024
            st.caption(f"Trained model: `{pkl.name}` ({size_mb:.1f} MB)")
        else:
            st.info("No model artifacts.")
        hr = OUTPUTS_DIR / "high_risk_customers.csv"
        if hr.exists():
            st.markdown("#### 🚨 High-risk customers")
            st.caption(f"Top-decile flagged. {hr.stat().st_size // 1024} KB · {hr.name}")
            with st.expander("Preview"):
                df_hr = pd.read_csv(hr)
                st.dataframe(df_hr.head(20), use_container_width=True)

    with tabs[5]:
        kb_dir = OUTPUTS_DIR / "_kb"
        if kb_dir.exists():
            st.markdown("#### 🧠 Knowledge base")
            st.caption(
                "ChromaDB collection `junior_ds_kb`, embedded with "
                "sentence-transformers/all-MiniLM-L6-v2. Built from the "
                "curated docs in `src/rag/docs/`."
            )
            try:
                from src.rag.knowledge_base import _get_client

                client = _get_client()
                col = client.get_or_create_collection("junior_ds_kb")
                st.metric("Chunks", col.count())
                metas = col.peek(limit=200).get("metadatas", [])
                if metas:
                    sources = sorted({m["source"] for m in metas if "source" in m})
                    st.markdown("**Sources:**")
                    for s in sources:
                        st.markdown(f"- `{s}`")
            except Exception as e:
                st.warning(f"KB not built yet: {e}")
        else:
            st.info("KB is built lazily on first agent run.")

    with tabs[6]:
        for p in artifacts:
            try:
                size = p.stat().st_size
            except OSError:
                continue
            if size > 1024 * 1024:
                size_str = f"{size / 1024 / 1024:.1f} MB"
            elif size > 1024:
                size_str = f"{size / 1024:.1f} KB"
            else:
                size_str = f"{size} B"
            kind = "📁" if p.is_dir() else "📄"
            st.markdown(f"- {kind} `{p.relative_to(OUTPUTS_DIR)}` &nbsp; ({size_str})")


st.set_page_config(
    page_title="Junior Data Scientist FTE",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


DEFAULTS = {
    "user_api_key": "",
    "model_name_input": "gpt-4o-mini",
    "dataset_choice": "Sample (Telco Churn)",
    "uploaded_csv_path": None,
    "task_text": (
        "Find why customers churn and flag high-risk accounts. "
        "Train a quick classifier to predict churn, and build a PPTX + "
        "Streamlit dashboard summarising the findings."
    ),
    "run_log": None,
    "worker_thread": None,
    "last_rerun_at": 0.0,
    "dashboard_proc": None,
    "dashboard_url": None,
    "dashboard_pid": None,
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


with st.sidebar:
    st.markdown("## ⚙️ Configuration")

    api_key_input = st.text_input(
        "API Key",
        type="password",
        value=st.session_state.user_api_key,
        help="Overrides the API_KEY env var. Leave blank to use .env.",
    )
    st.session_state.user_api_key = api_key_input
    if api_key_input:
        os.environ["JDS_API_KEY_OVERRIDE"] = api_key_input

    model_input = st.text_input("Model name", value=st.session_state.model_name_input)
    st.session_state.model_name_input = model_input
    os.environ["MODEL_NAME"] = model_input

    st.divider()
    st.markdown("## 📂 Dataset")
    sample_labels = [d["label"] for d in SAMPLE_DATASETS]
    radio_options = sample_labels + ["Upload my own CSV"]
    current_choice = st.session_state.dataset_choice
    if current_choice not in radio_options:
        current_choice = sample_labels[0]
    data_source = st.radio(
        "Pick a dataset",
        radio_options,
        index=radio_options.index(current_choice),
    )
    st.session_state.dataset_choice = data_source

    dataset_path: str | None = None
    if data_source == "Upload my own CSV":
        uploaded = st.file_uploader("Upload a CSV", type=["csv"])
        if uploaded is not None:
            tmp_path = OUTPUTS_DIR / f"uploaded_{int(time.time())}.csv"
            tmp_path.write_bytes(uploaded.getvalue())
            st.session_state.uploaded_csv_path = str(tmp_path.resolve())
            dataset_path = st.session_state.uploaded_csv_path
            st.caption(f"✅ `{uploaded.name}` · {len(uploaded.getvalue()) // 1024} KB")
    else:
        match = next((d for d in SAMPLE_DATASETS if d["label"] == data_source), None)
        if match is not None:
            from src.config import SAMPLE_DIR

            csv_path = SAMPLE_DIR / match["file"]
            if csv_path.exists():
                dataset_path = str(csv_path.resolve())
                size_kb = csv_path.stat().st_size // 1024
                st.caption(
                    f"✅ `{match['file']}` · {size_kb} KB · "
                    f"target=`{match['target']}` ({match['kind']})"
                )
            else:
                st.error(f"Missing `{match['file']}` in data/sample/.")

    st.divider()
    st.markdown("## 📋 Status")
    status_placeholder = st.empty()
    with st.container():
        if st.button("🧹 Clear outputs", use_container_width=True):
            _stop_dashboard()
            for p in OUTPUTS_DIR.iterdir():
                if p.name == ".gitkeep":
                    continue
                if p.is_dir():
                    shutil.rmtree(p, ignore_errors=True)
                else:
                    try:
                        p.unlink()
                    except OSError:
                        pass
            st.session_state.run_log = None
            st.session_state.worker_thread = None
            st.rerun()


st.markdown("# 🧠 Junior Data Scientist FTE")
st.caption(
    "An autonomous data scientist that **executes** a full workflow — "
    "loading data, running real Python, training a model, building a PPTX, "
    "and shipping a live dashboard. *Not a chatbot.*"
)

task_text = st.text_area(
    "📝 What should the agent do?",
    value=st.session_state.task_text,
    height=100,
    placeholder='e.g. "Find why customers churn and flag high-risk accounts."',
)
st.session_state.task_text = task_text

cols = st.columns([1, 1, 6])
run_clicked = cols[0].button(
    "🚀 Run Agent",
    type="primary",
    use_container_width=True,
    disabled=not dataset_path or not get_api_key(),
)
if not get_api_key():
    cols[2].warning("Set `API_KEY` in `.env` or paste one in the sidebar.")
elif not dataset_path:
    cols[2].warning("Pick or upload a dataset.")


if run_clicked and not _is_thread_alive() and dataset_path:
    _start_run(task_text, dataset_path)
    time.sleep(0.4)
    st.rerun()


log = st.session_state.run_log
if log is not None:
    with status_placeholder.container():
        if _is_thread_alive():
            st.info(f"⏳ Running… {log.elapsed:.1f}s")
        elif log.is_finished and log.error_message:
            st.error(f"❌ Failed in {log.elapsed:.1f}s — {log.error_message}")
        elif log.is_finished:
            st.success(f"✅ Done in {log.elapsed:.1f}s")
        else:
            st.info("Idle")

    _render_plan_panel()
    _render_kb_panel()

    st.divider()
    st.markdown("### 📜 Agent Log")
    events = log.snapshot()
    if not events:
        st.caption("_Waiting for first event…_")
    for ev in events:
        _render_event(ev)

    if _is_thread_alive():
        time.sleep(1.0)
        st.rerun()

    if log.is_finished and not log.error_message:
        _maybe_launch_dashboard()
        _render_artifacts()

elif run_clicked:
    st.warning("Hit `Run Agent` again — the worker exited unexpectedly.")
