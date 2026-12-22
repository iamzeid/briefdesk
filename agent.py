"""Core research agent pipeline: LLM factory, tools, query expansion, and streaming."""

from __future__ import annotations

import ast
import math
import operator
import os
import statistics
from typing import Iterator

from langchain_community.tools import ArxivQueryRun, WikipediaQueryRun
from langchain_community.utilities import ArxivAPIWrapper, WikipediaAPIWrapper
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch
from langgraph.errors import GraphRecursionError
from langgraph.prebuilt import ToolNode, create_react_agent

MODEL_REGISTRY = {
    "groq_qwen": {
        "label": "Qwen 3.8 27B (Groq)",
        "provider": "groq",
        "model": "qwen/qwen3.8-27b",
        "env_key": "GROQ_API_KEY",
        "note": "Fast open-weight model on Groq free tier (131K context).",
    },
    "gemini": {
        "label": "Gemini 3.8 Flash (Google AI Studio)",
        "provider": "google",
        "model": "gemini-3.8-flash",
        "env_key": "GOOGLE_API_KEY",
        "note": "Google free tier with generous context for longer synthesis.",
    },
    "groq_gpt_oss": {
        "label": "GPT-OSS 120B (Groq)",
        "provider": "groq",
        "model": "openai/gpt-oss-120b",
        "env_key": "GROQ_API_KEY",
        "note": "Original workshop baseline model with low reasoning effort.",
    },
}

EXPANSION_PROMPT = """You are a research query strategist.
Given a user's research question, produce exactly 4 concise, non-overlapping search queries that cover:
1. Core definitions / background concepts
2. Recent developments, benchmarks, or real-world releases (2025-2026)
3. Academic / technical research papers (ArXiv terminology)
4. Limitations, critiques, costs, or trade-offs

Return ONLY the 4 queries, one per line, with no numbering or extra commentary.

User question: {query}"""

SYSTEM_PROMPT = """You are an expert, meticulous Senior Research Agent.
Your goal is to conduct thorough, objective, well-verified research and deliver a clear, evidence-backed report.

Follow this systematic research methodology:
1. **Multi-Angle Retrieval**: Use the expanded sub-queries provided by the user alongside the original question. Avoid running duplicate or overly broad queries.
2. **Tool Selection Strategy**:
   - `wikipedia_search`: Core definitions, established history, foundational concepts, and background context.
   - `arxiv_academic_search`: State-of-the-art scientific papers, formal methods, algorithms, and preprints.
   - `web_search`: Recent developments, benchmarks, releases, pricing, and real-world implementations.
   - `quantitative_analyzer`: Run real calculations whenever comparing metrics, percentages, growth rates, speedups, averages, or deltas. Never estimate arithmetic in your head.
3. **Verify & Cross-Check**:
   - Prefer primary and recent sources over secondary summaries.
   - Cross-check major numbers or claims across at least two independent tool results when possible.
   - Explicitly flag any conflicting figures, gaps, or uncertainties across sources.
   - Never fabricate citations, URLs, paper titles, or numbers.
4. **Structured Final Report**:
   - **Executive Summary**
   - **Key Findings & Analysis**
   - **Quantitative Snapshot** (only computed/verified figures from tool results)
   - **Academic Insights & Limitations**
   - **References & Sources Consulted** (exact titles/URLs returned by tools)

Be thorough, precise, and analytical. Attribute every major claim to retrieved tool output."""

_ALLOWED_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _pct_change(old: float, new: float) -> float:
    return ((new - old) / old) * 100.0


def _cagr(start: float, end: float, years: float) -> float:
    return ((end / start) ** (1.0 / years) - 1.0) * 100.0


def _speedup(baseline: float, improved: float) -> float:
    return baseline / improved


_ALLOWED_FUNCS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "mean": statistics.mean,
    "median": statistics.median,
    "stdev": statistics.stdev,
    "pct_change": _pct_change,
    "cagr": _cagr,
    "speedup": _speedup,
}


def _safe_eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.operand))
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_safe_eval(elt) for elt in node.elts]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _ALLOWED_FUNCS:
        args = [_safe_eval(arg) for arg in node.args]
        return _ALLOWED_FUNCS[node.func.id](*args)
    raise ValueError(f"Unsupported expression element: {ast.dump(node)}")


@tool("quantitative_analyzer")
def quantitative_analyzer(expression: str) -> str:
    """Evaluate a math or stats expression accurately without mental math.

    Supports arithmetic (+, -, *, /, **, %), lists, and functions:
    abs, round, min, max, sum, sqrt, log, log10, exp, mean, median, stdev,
    pct_change(old, new), cagr(start, end, years), speedup(baseline, improved).
    """
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _safe_eval(tree.body)
        if isinstance(result, float):
            return f"{expression.strip()} = {result:,.4f}"
        return f"{expression.strip()} = {result}"
    except Exception as exc:
        return f"Calculation error for '{expression}': {exc}"


def build_llm(provider_key: str, api_key: str | None = None):
    """Instantiate the selected chat model from MODEL_REGISTRY."""
    if provider_key not in MODEL_REGISTRY:
        raise ValueError(f"Unsupported provider: {provider_key}")

    cfg = MODEL_REGISTRY[provider_key]
    key = api_key or os.environ.get(cfg["env_key"])
    if not key:
        raise ValueError(f"Missing {cfg['env_key']} for {cfg['label']}.")

    if cfg["provider"] == "groq":
        kwargs = {
            "model": cfg["model"],
            "api_key": key,
            "temperature": 0.2,
            "max_tokens": 4096,
        }
        if provider_key == "groq_gpt_oss":
            kwargs["reasoning_effort"] = "low"
        return ChatGroq(**kwargs)

    return ChatGoogleGenerativeAI(
        model=cfg["model"],
        google_api_key=key,
        temperature=0.2,
        max_output_tokens=4096,
    )


def build_tools(tavily_api_key: str) -> list:
    """Build the 3 search tools plus the quantitative_analyzer tool."""
    if not tavily_api_key:
        raise ValueError("Missing TAVILY_API_KEY for web search.")

    os.environ["TAVILY_API_KEY"] = tavily_api_key

    web_search = TavilySearch(
        max_results=6,
        search_depth="advanced",
        include_answer=True,
        name="web_search",
        description=(
            "Search the web with Tavily advanced depth for recent news, benchmarks, "
            "announcements, pricing, and real-world implementations."
        ),
    )
    arxiv = ArxivQueryRun(
        api_wrapper=ArxivAPIWrapper(top_k_results=4, doc_content_chars_max=3000),
        name="arxiv_academic_search",
        description=(
            "Search academic and research papers on ArXiv. Best for scientific, AI, "
            "physics, math, and computer science papers and preprints."
        ),
    )
    wiki = WikipediaQueryRun(
        api_wrapper=WikipediaAPIWrapper(top_k_results=3, doc_content_chars_max=3000),
        name="wikipedia_search",
        description=(
            "Search Wikipedia for detailed summaries, history, background concepts, "
            "definitions, and biographies."
        ),
    )
    return [web_search, arxiv, wiki, quantitative_analyzer]


def expand_query(llm, query: str, max_queries: int = 4) -> list[str]:
    """Rewrite a raw topic into complementary sub-queries for better recall."""
    try:
        resp = llm.invoke([HumanMessage(content=EXPANSION_PROMPT.format(query=query))])
        text = resp.content if isinstance(resp.content, str) else str(resp.content)
        lines = [line.strip(" -*0123456789.)\t") for line in text.splitlines() if line.strip()]
        cleaned = [line for line in lines if len(line) > 5][:max_queries]
        return cleaned if cleaned else [query]
    except Exception:
        return [query]


def run_research_stream(
    query: str,
    provider_key: str,
    llm_api_key: str,
    tavily_api_key: str,
    use_query_expansion: bool = True,
    max_steps: int = 40,
) -> Iterator[dict]:
    """Yield structured progress events while running the LangGraph ReAct agent."""
    llm = build_llm(provider_key, llm_api_key)
    tools = build_tools(tavily_api_key)
    agent = create_react_agent(
        model=llm,
        tools=ToolNode(tools, handle_tool_errors=True),
        prompt=SYSTEM_PROMPT,
    )

    if use_query_expansion:
        sub_queries = expand_query(llm, query)
        yield {"type": "expanded_queries", "queries": sub_queries}
        prompt = (
            f"Research Question: {query}\n\n"
            "Suggested expanded search angles (adapt or refine as needed):\n"
            + "\n".join(f"- {sq}" for sq in sub_queries)
        )
    else:
        prompt = query

    inputs = {"messages": [HumanMessage(content=prompt)]}
    seen = 0
    final_report = ""

    try:
        for chunk in agent.stream(inputs, config={"recursion_limit": max_steps}, stream_mode="values"):
            new_messages = chunk["messages"][seen:]
            seen = len(chunk["messages"])
            for msg in new_messages:
                if msg.type == "ai":
                    for tc in msg.tool_calls:
                        yield {"type": "tool_call", "name": tc["name"], "args": tc["args"]}
                    if msg.content and not msg.tool_calls:
                        final_report = msg.content if isinstance(msg.content, str) else str(msg.content)
                elif msg.type == "tool":
                    is_error = getattr(msg, "status", "") == "error"
                    content_str = msg.content if isinstance(msg.content, str) else str(msg.content)
                    yield {
                        "type": "tool_result",
                        "name": msg.name,
                        "is_error": is_error,
                        "chars": len(content_str),
                        "preview": content_str[:220],
                    }
    except GraphRecursionError:
        yield {
            "type": "warning",
            "message": f"Stopped after reaching the {max_steps}-step limit. Try narrowing the topic or raising the limit.",
        }

    yield {"type": "done", "report": final_report}
