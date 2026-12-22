"""Briefdesk — Streamlit UI for the multi-tool LangGraph research agent."""

from __future__ import annotations

import os
import re
import time
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv

from agent import MODEL_REGISTRY, run_research_stream

load_dotenv()

APP_NAME = "Briefdesk"
APP_TAGLINE = "Multi-source research briefs with verified math and live tool traces."

SAMPLE_TOPICS = [
    "Compare recent advances in test-time compute (DeepSeek-R1 vs OpenAI o-series) and report percentage benchmark gains.",
    "Quantum error correction breakthroughs in 2025-2026 and logical error rate reductions.",
    "Open-weight vs closed-weight small language models for edge deployment: latency and memory trade-offs.",
]

st.set_page_config(
    page_title=APP_NAME,
    page_icon="🥼",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Uses Streamlit native CSS variables so both dark and light themes stay readable.
st.markdown(
    """
    <style>
      .bd-hero {
        border: 1px solid color-mix(in srgb, var(--text-color) 14%, transparent);
        background: var(--secondary-background-color);
        border-radius: 14px;
        padding: 1.35rem 1.6rem;
        margin-bottom: 1.2rem;
      }
      .bd-brand-row {
        display: flex;
        align-items: center;
        gap: 0.65rem;
        margin-bottom: 0.35rem;
      }
      .bd-mark {
        width: 30px;
        height: 30px;
        border-radius: 8px;
        background: var(--primary-color);
        color: #ffffff;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-weight: 800;
        font-size: 2.25rem;
        letter-spacing: -0.02em;
      }
      .bd-title {
        font-size: 1.55rem;
        font-weight: 750;
        color: var(--text-color);
        letter-spacing: -0.03em;
        margin: 0;
        line-height: 1.1;
      }
      .bd-tagline {
        color: color-mix(in srgb, var(--text-color) 72%, transparent);
        font-size: 0.96rem;
        margin: 0.25rem 0 0 0;
      }
      .bd-chip-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-top: 0.85rem;
      }
      .bd-chip {
        font-size: 0.78rem;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        border: 1px solid color-mix(in srgb, var(--text-color) 16%, transparent);
        background: var(--background-color);
        color: color-mix(in srgb, var(--text-color) 86%, transparent);
      }
      .bd-meta-bar {
        display: flex;
        flex-wrap: wrap;
        gap: 0.75rem;
        margin: 0.75rem 0 1rem 0;
      }
      .bd-stat {
        flex: 1 1 140px;
        border: 1px solid color-mix(in srgb, var(--text-color) 12%, transparent);
        background: var(--secondary-background-color);
        border-radius: 10px;
        padding: 0.65rem 0.9rem;
      }
      .bd-stat-label {
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: color-mix(in srgb, var(--text-color) 60%, transparent);
      }
      .bd-stat-val {
        font-size: 1.05rem;
        font-weight: 650;
        color: var(--text-color);
        margin-top: 0.15rem;
      }
      .bd-report-box {
        border: 1px solid color-mix(in srgb, var(--text-color) 14%, transparent);
        background: var(--secondary-background-color);
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def slugify(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", text.lower()).strip("-")
    return (cleaned[:48] or "research-brief").rstrip("-")


def render_hero() -> None:
    st.markdown(
        f"""
        <div class="bd-hero">
          <div class="bd-brand-row">
            <span class="bd-mark">🥼</span>
            <h1 class="bd-title">{APP_NAME}</h1>
          </div>
          <p class="bd-tagline">{APP_TAGLINE}</p>
          <div class="bd-chip-row">
            <span class="bd-chip">Tavily Advanced</span>
            <span class="bd-chip">ArXiv</span>
            <span class="bd-chip">Wikipedia</span>
            <span class="bd-chip">Quantitative Analyzer</span>
            <span class="bd-chip">Query Expansion</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> dict:
    with st.sidebar:
        st.markdown(f"### {APP_NAME} Settings")
        provider_key = st.selectbox(
            "Model",
            options=list(MODEL_REGISTRY.keys()),
            format_func=lambda k: MODEL_REGISTRY[k]["label"],
            index=0,
        )
        cfg = MODEL_REGISTRY[provider_key]
        st.caption(cfg["note"])

        st.divider()
        st.markdown("#### API Keys")
        env_key = cfg["env_key"]
        llm_api_key = st.text_input(
            env_key,
            value=os.environ.get(env_key, ""),
            type="password",
            help=f"Loaded from environment variable {env_key} if present.",
        )
        tavily_api_key = st.text_input(
            "TAVILY_API_KEY",
            value=os.environ.get("TAVILY_API_KEY", ""),
            type="password",
            help="Required for web_search via Tavily.",
        )

        st.divider()
        st.markdown("#### Pipeline")
        use_expansion = st.toggle("Expand query before search", value=True)
        max_steps = st.slider("Max agent steps", min_value=15, max_value=60, value=40, step=5)

    return {
        "provider_key": provider_key,
        "llm_api_key": llm_api_key.strip(),
        "tavily_api_key": tavily_api_key.strip(),
        "use_expansion": use_expansion,
        "max_steps": max_steps,
    }


def render_stats(model_label: str, tool_calls: int, elapsed_s: float, expansions: int) -> None:
    st.markdown(
        f"""
        <div class="bd-meta-bar">
          <div class="bd-stat">
            <div class="bd-stat-label">Model</div>
            <div class="bd-stat-val">{model_label}</div>
          </div>
          <div class="bd-stat">
            <div class="bd-stat-label">Tool calls</div>
            <div class="bd-stat-val">{tool_calls}</div>
          </div>
          <div class="bd-stat">
            <div class="bd-stat-label">Sub-queries</div>
            <div class="bd-stat-val">{expansions}</div>
          </div>
          <div class="bd-stat">
            <div class="bd-stat-label">Runtime</div>
            <div class="bd-stat-val">{elapsed_s:.1f}s</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    if "topic_input" not in st.session_state:
        st.session_state.topic_input = ""
    if "last_result" not in st.session_state:
        st.session_state.last_result = None

    settings = render_sidebar()
    render_hero()

    with st.expander("Try a sample prompt", expanded=False):
        cols = st.columns(len(SAMPLE_TOPICS))
        for idx, (col, sample) in enumerate(zip(cols, SAMPLE_TOPICS)):
            if col.button(f"Sample {idx + 1}", use_container_width=True, help=sample):
                st.session_state.topic_input = sample
                st.rerun()

    topic = st.text_area(
        "What do you want to research?",
        key="topic_input",
        height=105,
        placeholder="e.g., Compare open-weight reasoning models on math benchmarks and inference cost...",
    )

    col_run, col_clear = st.columns([3, 1])
    run_clicked = col_run.button("Run research", type="primary", use_container_width=True)
    if col_clear.button("Clear", use_container_width=True):
        st.session_state.last_result = None
        st.session_state.topic_input = ""
        st.rerun()

    if run_clicked:
        cleaned_topic = topic.strip()
        if not cleaned_topic:
            st.warning("Enter a research question first.")
            return
        if not settings["llm_api_key"]:
            st.error(f"Add {MODEL_REGISTRY[settings['provider_key']]['env_key']} in the sidebar.")
            return
        if not settings["tavily_api_key"]:
            st.error("Add TAVILY_API_KEY in the sidebar.")
            return

        t0 = time.perf_counter()
        trace_log = []
        sub_queries = []
        tool_calls = 0
        final_report = ""

        with st.status("Running research pipeline...", expanded=True) as status:
            try:
                for event in run_research_stream(
                    query=cleaned_topic,
                    provider_key=settings["provider_key"],
                    llm_api_key=settings["llm_api_key"],
                    tavily_api_key=settings["tavily_api_key"],
                    use_query_expansion=settings["use_expansion"],
                    max_steps=settings["max_steps"],
                ):
                    etype = event["type"]
                    if etype == "expanded_queries":
                        sub_queries = event["queries"]
                        status.write("**Expanded search angles:**")
                        for sq in sub_queries:
                            status.write(f"- {sq}")
                        trace_log.append(("Expanded queries", sub_queries))
                    elif etype == "tool_call":
                        tool_calls += 1
                        arg_str = ", ".join(f"{k}={v!r}" for k, v in event["args"].items())
                        status.write(f"Calling `{event['name']}` ({arg_str})")
                        trace_log.append((f"Call: {event['name']}", event["args"]))
                    elif etype == "tool_result":
                        state = "error" if event["is_error"] else f"{event['chars']:,} chars"
                        status.write(f"Received from `{event['name']}` — {state}")
                        trace_log.append((f"Result: {event['name']}", f"{state}"))
                    elif etype == "warning":
                        status.warning(event["message"])
                    elif etype == "done":
                        final_report = event["report"]
                elapsed_s = time.perf_counter() - t0
                status.update(label=f"Finished in {elapsed_s:.1f}s ({tool_calls} tool calls)", state="complete")
            except Exception as exc:
                status.update(label="Run failed", state="error")
                st.error(str(exc))
                return

        st.session_state.last_result = {
            "topic": cleaned_topic,
            "model_label": MODEL_REGISTRY[settings["provider_key"]]["label"],
            "tool_calls": tool_calls,
            "expansions": len(sub_queries),
            "elapsed_s": elapsed_s,
            "report": final_report,
            "trace": trace_log,
            "timestamp": datetime.now().strftime("%Y%m%d_%H%M"),
        }

    result = st.session_state.last_result
    if result:
        render_stats(result["model_label"], result["tool_calls"], result["elapsed_s"], result["expansions"])
        if result["report"]:
            st.markdown('<div class="bd-report-box">', unsafe_allow_html=True)
            st.markdown(result["report"])
            st.markdown("</div>", unsafe_allow_html=True)

            filename = f"{slugify(result['topic'])}_{result['timestamp']}.md"
            st.download_button(
                "Download report (.md)",
                data=result["report"],
                file_name=filename,
                mime="text/markdown",
            )
        else:
            st.info("The agent finished without emitting a final report.")

        with st.expander("View trace log", expanded=False):
            for label, payload in result["trace"]:
                st.write(f"**{label}:** {payload}")


if __name__ == "__main__":
    main()
