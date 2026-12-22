# Briefdesk

Briefdesk is a lightweight Streamlit app wrapped around a LangGraph ReAct research agent. You give it a question, it expands it into a few non-overlapping search angles, pulls context from Tavily, ArXiv, and Wikipedia, runs math through a local calculator tool instead of guessing, and outputs a structured Markdown brief you can download.

It started as a workshop notebook and got refactored into a small repo so it's easier to run, swap models, and demo locally.

## What's inside

- **Swappable free-tier models** via one dropdown in the sidebar:
  - `qwen/qwen3.8-27b` on Groq (`GROQ_API_KEY`)
  - `gemini-3.8-flash` via Google AI Studio (`GOOGLE_API_KEY`)
  - `openai/gpt-oss-120b` on Groq (`GROQ_API_KEY`)
- **Query expansion**: rewrites your prompt into 4 focused sub-queries (definitions, recent developments, academic framing, limitations) before calling tools. You can toggle this off in the sidebar.
- **4 tools**:
  1. `web_search` — Tavily with `search_depth="advanced"` and `include_answer=True`
  2. `arxiv_academic_search` — top 4 ArXiv results, up to 3,000 chars each
  3. `wikipedia_search` — top 3 Wikipedia results, up to 3,000 chars each
  4. `quantitative_analyzer` — safe AST-based Python evaluator (`pct_change`, `cagr`, `speedup`, `mean`, `median`, `stdev`, basic math) so benchmark numbers and deltas are actually computed
- **Live tool trace & theme-safe UI**: uses Streamlit's native CSS theme variables so it stays readable in both dark and light mode, with a `.md` download button at the bottom.

## Project structure

```text
briefdesk/
├── app.py                  # Streamlit interface
├── agent.py                # Model factory, tools, query expansion, ReAct stream
├── .streamlit/config.toml  # Accent color and server defaults
├── requirements.txt
├── .env.example
└── .gitignore
```

## Run it locally

1. Clone the repo and move into it:
   ```bash
   git clone https://github.com/iamzeid/briefdesk.git
   cd briefdesk
   ```

2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. Add your API keys to `.env` (or paste them into the sidebar at runtime):
   ```bash
   cp .env.example .env
   ```
   You need a free key from [Tavily](https://tavily.com), plus either [Groq](https://console.groq.com) or [Google AI Studio](https://aistudio.google.com) depending on which model you pick.

4. Start the app:
   ```bash
   streamlit run app.py
   ```

## Notes

- Keep `.env` out of git. It's already listed in `.gitignore`.
- If Groq or Google deprecates a model ID later, update `MODEL_REGISTRY` in `agent.py`.
- `ToolNode(..., handle_tool_errors=True)` is enabled so a rate limit or timeout from one tool gets returned to the model instead of crashing the whole run.
- You can drop the notebook back into the repo if you want both, or keep it standalone.
