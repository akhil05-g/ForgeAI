"""ForgeAI — Streamlit UI (no separate backend server required).

Wraps the existing forgeai package directly:
1. Build & Evaluate a new grounded agent from a brief + uploaded/local docs.
2. Chat interactively with any generated agent (with citations & refusal reasons).
3. Inspect saved run reports, scorecards, holdout scores, and optimization diaries.
"""

import contextlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import List, Optional

import requests
import streamlit as st

from forgeai import pipeline
from forgeai.helper import HelperRuntime
from forgeai.schemas import AgentDefinition, Chunk, RunReport

RUNS_DIR = Path("runs")

st.set_page_config(
    page_title="ForgeAI — Agent Factory",
    layout="wide",
)


class _StatusLogStream(io.TextIOBase):
    """Forwards [PIPELINE] / [GATEWAY] stderr lines into a Streamlit status box."""

    def __init__(self, status_box, orig_stderr):
        self.status_box = status_box
        self.orig_stderr = orig_stderr
        self._buf = ""

    def write(self, s: str) -> int:
        if self.orig_stderr:
            self.orig_stderr.write(s)
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            clean = line.strip()
            if clean:
                if clean.startswith("[PIPELINE]"):
                    self.status_box.update(label=clean.replace("[PIPELINE] ", ""))
                self.status_box.text(clean)
        return len(s)

    def flush(self) -> None:
        if self.orig_stderr:
            self.orig_stderr.flush()


def _list_run_dirs() -> List[Path]:
    if not RUNS_DIR.exists():
        return []
    dirs = [
        p for p in RUNS_DIR.iterdir()
        if p.is_dir() and (p / "report.json").exists()
    ]
    return sorted(dirs, key=lambda p: p.stat().st_mtime, reverse=True)


def _load_chunks(run_dir: Path) -> List[Chunk]:
    chunks_file = run_dir / "chunks.jsonl"
    if not chunks_file.exists():
        return []
    return [
        Chunk.model_validate_json(line)
        for line in chunks_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _render_report_view(report: RunReport, run_dir: Path) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dev Score", f"{report.final_score * 100:.1f}%")
    if report.holdout_score is not None:
        c2.metric(
            "Frozen Holdout",
            f"{report.holdout_score * 100:.1f}%",
            f"{report.holdout_passed}/{report.holdout_total}",
        )
    else:
        c2.metric("Frozen Holdout", "N/A")
    c3.metric("Exit Code", f"{report.exit_code}")
    if report.load_report:
        c4.metric(
            "Files Loaded",
            f"{report.load_report.loaded_files}/{report.load_report.total_files}",
            f"{report.load_report.total_chunks} chunks",
        )

    st.caption(f"Run ID: `{report.run_id}` | Status: `{report.exit_reason or 'OK'}`")

    if report.load_report and report.load_report.files:
        with st.expander("S0: Document Loading", expanded=False):
            st.dataframe(
                [
                    {
                        "File": f.filename,
                        "Status": f.status,
                        "Chunks": f.chunks,
                        "Rows": f.rows or "-",
                        "Notes": f.error or "-",
                    }
                    for f in report.load_report.files
                ],
                use_container_width=True,
            )

    if report.groundability and report.groundability.topics:
        with st.expander("S2: Groundability Assessment", expanded=False):
            st.write(report.groundability.summary)
            st.dataframe(
                [
                    {
                        "Topic": t.topic,
                        "Status": t.status,
                        "Evidence": t.evidence_count,
                        "Rationale": t.rationale,
                    }
                    for t in report.groundability.topics
                ],
                use_container_width=True,
            )

    if report.scorecards:
        with st.expander("S6–S7: Scorecards & Optimization Diary", expanded=True):
            st.dataframe(
                [
                    {
                        "Round": sc.round_num,
                        "Total": sc.total,
                        "Passed": sc.passed,
                        "Failed": sc.failed,
                        "Score": f"{sc.score * 100:.1f}%",
                        "Failures": ", ".join(f"{k}:{v}" for k, v in sc.by_category.items()) or "-",
                    }
                    for sc in report.scorecards
                ],
                use_container_width=True,
            )
            if report.patches:
                for p in report.patches:
                    badge = "[Accepted]" if p.accepted else "[Skipped]"
                    st.write(
                        f"**{badge} Round {p.round_num}** (`{p.patch_type}` | `{p.failure_category}`): "
                        f"{p.patch_description} ({p.score_before * 100:.1f}% -> {p.score_after * 100:.1f}%)"
                    )

    if report.unresolved_failures:
        with st.expander(f"Unresolved Failures ({len(report.unresolved_failures)})", expanded=False):
            for uf in report.unresolved_failures:
                st.markdown(
                    f"- **[{uf.get('failure_category', 'unknown')}]** {uf.get('question', '')} "
                    f"— _{uf.get('details', '')}_"
                )

    md_path = run_dir / "report.md"
    if md_path.exists():
        st.download_button(
            "Download report.md",
            data=md_path.read_text(encoding="utf-8"),
            file_name=f"forgeai_report_{report.run_id}.md",
            mime="text/markdown",
        )


# ── Sidebar: LLM Backend Configuration ───────────────────────
def _get_secret(name: str) -> str:
    try:
        return str(st.secrets.get(name, "")).strip()
    except Exception:
        return ""


with st.sidebar:
    st.title("ForgeAI")
    st.caption("The Agent Factory That Refuses To Bluff")

    server_gemini = _get_secret("GEMINI_API_KEY")
    env_gemini = os.environ.get("GEMINI_API_KEY", "").strip()
    has_default_gemini = bool(server_gemini or env_gemini)
    default_idx = 0 if has_default_gemini else 1
    provider = st.radio(
        "LLM Backend",
        ["Gemini API (Cloud / Live)", "Ollama (Local / Colab Tunnel)"],
        index=default_idx,
    )

    if st.session_state.get("last_provider") != provider:
        st.session_state["last_provider"] = provider
        if provider.startswith("Gemini"):
            st.session_state["cfg_factory_model"] = "gemini-2.5-flash"
            st.session_state["cfg_judge_model"] = "gemma-4-26b-a4b-it"
        else:
            st.session_state["cfg_factory_model"] = "qwen3:4b"
            st.session_state["cfg_judge_model"] = "gemma3:4b"

    if provider.startswith("Gemini"):
        os.environ["FORGEAI_PROVIDER"] = "gemini"
        user_gemini_key = st.text_input(
            "Gemini API Key (optional override)",
            value="",
            placeholder="Using server Secret (hidden) — or paste your own key" if server_gemini else "Paste your Gemini API key",
            type="password",
            help="Server secret stays hidden on the backend and is never sent to the browser.",
        ).strip()
        gemini_key = user_gemini_key or server_gemini or env_gemini
        if gemini_key:
            os.environ["GEMINI_API_KEY"] = gemini_key
        if server_gemini and not user_gemini_key:
            st.caption("Server API key loaded from Secrets (hidden).")

        factory_model = st.text_input("Factory / Agent Model", key="cfg_factory_model").strip()
        judge_model = st.text_input("Judge Model", key="cfg_judge_model").strip()
        os.environ["FORGEAI_MODEL"] = factory_model or "gemini-2.5-flash"
        os.environ["FORGEAI_JUDGE_MODEL"] = judge_model or "gemma-4-26b-a4b-it"

        if st.button("Check Gemini Connection"):
            if not gemini_key:
                st.error("Please enter a Gemini API Key.")
            else:
                try:
                    r = requests.get(
                        f"https://generativelanguage.googleapis.com/v1beta/models?key={gemini_key}",
                        timeout=8,
                    )
                    if r.status_code == 200:
                        st.success("Connected to Gemini API.")
                    else:
                        st.error(f"HTTP {r.status_code}: {r.text[:150]}")
                except Exception as exc:
                    st.error(f"Connection failed: {exc}")
    else:
        os.environ["FORGEAI_PROVIDER"] = "ollama"
        ollama_host = st.text_input(
            "Ollama Host URL",
            value=os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
            help="Local Ollama URL or Colab Cloudflare tunnel URL (e.g. https://xxx.trycloudflare.com).",
        ).strip()
        if ollama_host:
            os.environ["OLLAMA_HOST"] = ollama_host

        factory_model = st.text_input("Factory / Agent Model", key="cfg_factory_model").strip()
        judge_model = st.text_input("Judge Model", key="cfg_judge_model").strip()
        os.environ["FORGEAI_MODEL"] = factory_model or "qwen3:4b"
        os.environ["FORGEAI_JUDGE_MODEL"] = judge_model or "gemma3:4b"

        if st.button("Check Ollama Connection"):
            try:
                r = requests.get(f"{ollama_host.rstrip('/')}/api/tags", timeout=8)
                if r.status_code == 200:
                    models = [m.get("name") for m in r.json().get("models", [])]
                    st.success(f"Connected. Models: {', '.join(models) or 'none'}")
                else:
                    st.error(f"HTTP {r.status_code}: {r.text[:150]}")
            except Exception as exc:
                st.error(f"Connection failed: {exc}")

    st.divider()
    st.markdown(
        "**Note:** Inspecting saved runs works offline. "
        "Building new agents or chatting uses the selected LLM backend."
    )


# ── Main Tabs ────────────────────────────────────────────────
tab_build, tab_chat, tab_runs = st.tabs(
    ["Build Agent", "Chat with Agent", "Inspect Run Reports"]
)

with tab_build:
    st.subheader("Build & Evaluate a Grounded Agent")
    brief_text = st.text_area(
        "Agent Brief",
        height=120,
        placeholder=(
            "Example: Build a Learning Poverty and Education Policy Analyst that explains "
            "learning poverty causes and country-level indicators using the uploaded reports. "
            "Never invent statistics and refuse unsupported questions."
        ),
    )

    source_mode = st.radio(
        "Document Source",
        ["Upload files", "Local folder path"],
        horizontal=True,
    )
    uploaded_files = None
    local_dir = ""
    if source_mode == "Upload files":
        uploaded_files = st.file_uploader(
            "Upload documents (PDF, CSV, TXT, MD, DOCX, XLSX, PPTX, HTML, JSON, JSONL)",
            accept_multiple_files=True,
        )
    else:
        local_dir = st.text_input("Local documents folder path", value="")

    max_rounds = st.slider("Max Doctor optimization rounds", min_value=0, max_value=3, value=2)

    if st.button("Build & Evaluate Agent", type="primary"):
        if not brief_text.strip():
            st.error("Please enter an agent brief.")
        elif source_mode == "Upload files" and not uploaded_files:
            st.error("Please upload at least one document.")
        elif source_mode == "Local folder path" and not local_dir.strip():
            st.error("Please enter a valid folder path.")
        else:
            with st.status("Running ForgeAI pipeline (S0 -> S8)...", expanded=True) as status_box:
                tee = _StatusLogStream(status_box, sys.stderr)
                with contextlib.redirect_stderr(tee):
                    if source_mode == "Upload files" and uploaded_files:
                        with tempfile.TemporaryDirectory() as tmpdir:
                            for uf in uploaded_files:
                                (Path(tmpdir) / uf.name).write_bytes(uf.getvalue())
                            report, run_dir = pipeline.run_pipeline(
                                brief_text=brief_text.strip(),
                                doc_dir=tmpdir,
                                mode="auto",
                                max_rounds=max_rounds,
                            )
                    else:
                        report, run_dir = pipeline.run_pipeline(
                            brief_text=brief_text.strip(),
                            doc_dir=local_dir.strip(),
                            mode="auto",
                            max_rounds=max_rounds,
                        )
                status_box.update(
                    label=f"Run complete: {Path(run_dir).name} ({report.exit_reason or 'OK'})",
                    state="complete",
                    expanded=False,
                )
            st.session_state["last_build_report"] = report
            st.session_state["last_build_dir"] = str(run_dir)

    if "last_build_report" in st.session_state:
        st.success(f"Run complete: `{st.session_state['last_build_dir']}`")
        _render_report_view(
            st.session_state["last_build_report"],
            Path(st.session_state["last_build_dir"]),
        )

with tab_chat:
    st.subheader("Chat with a Generated Agent")
    run_dirs = _list_run_dirs()
    chat_eligible = [d for d in run_dirs if (d / "agent_definition.json").exists()]
    if not chat_eligible:
        st.info("No built agents found in `runs/` yet. Build an agent first!")
    else:
        selected_chat_run = st.selectbox(
            "Select Agent Run",
            options=chat_eligible,
            format_func=lambda p: p.name,
            key="chat_run_select",
        )
        agent_def = AgentDefinition.model_validate_json(
            (selected_chat_run / "agent_definition.json").read_text(encoding="utf-8")
        )
        st.caption(
            f"Agent: `{agent_def.name}` (v{agent_def.version}) | "
            f"Model: `{agent_def.model}` | `top_k={agent_def.top_k}`, `threshold={agent_def.similarity_threshold}`"
        )

        if st.session_state.get("active_chat_run") != str(selected_chat_run):
            st.session_state["active_chat_run"] = str(selected_chat_run)
            st.session_state["chat_messages"] = []

        for msg in st.session_state.get("chat_messages", []):
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        user_q = st.chat_input("Ask the agent a question grounded in its documents...")
        if user_q:
            st.session_state["chat_messages"].append({"role": "user", "content": user_q})
            with st.chat_message("user"):
                st.markdown(user_q)

            chunks = _load_chunks(selected_chat_run)
            if not chunks:
                reply = "Error: No `chunks.jsonl` found in this run directory."
            else:
                with st.spinner("Retrieving evidence and generating grounded response..."):
                    runtime = HelperRuntime(agent_def, chunks)
                    resp = runtime.answer(user_q)
                    if resp.response_type == "refusal" and resp.refusal:
                        reply = f"**[REFUSED — `{resp.refusal.reason}`]**\n\n{resp.refusal.explanation}"
                    elif resp.grounded_answer:
                        ga = resp.grounded_answer
                        cites = ", ".join(f"`{c.chunk_id}`" for c in ga.citations) or "none"
                        tools_str = ", ".join(ga.tools_used) if ga.tools_used else "none"
                        reply = (
                            f"{ga.answer}\n\n"
                            f"---\n"
                            f"**Citations:** {cites} | **Tools:** {tools_str} | "
                            f"**Confidence:** `{ga.confidence:.2f}`"
                        )
                    else:
                        reply = "Error: Agent returned an empty response."

            st.session_state["chat_messages"].append({"role": "assistant", "content": reply})
            with st.chat_message("assistant"):
                st.markdown(reply)

with tab_runs:
    st.subheader("Inspect Saved Run Reports")
    run_dirs = _list_run_dirs()
    if not run_dirs:
        st.info("No saved runs found in `runs/`.")
    else:
        selected_run = st.selectbox(
            "Select Run",
            options=run_dirs,
            format_func=lambda p: p.name,
            key="inspect_run_select",
        )
        raw_report = json.loads((selected_run / "report.json").read_text(encoding="utf-8"))
        report = RunReport.model_validate(raw_report)
        st.markdown(f"**Brief:** {report.brief}")
        _render_report_view(report, selected_run)
