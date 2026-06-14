# Multimodal AI Design Analysis Suite

A Streamlit hackathon app that analyzes UI/UX design screenshots using 6 specialized AI agents, LangGraph orchestration, Chroma RAG, and ReportLab PDF export.

## Quick Start

### 1. Install dependencies
```bash
cd multimodal_design_suite
pip install -r requirements.txt
```

### 2. Configure API keys
```bash
cp .env.example .env
# Edit .env and add your keys
```

Minimum required: **OPENROUTER_API_KEY** (free tier available at https://openrouter.ai)

### 3. Run the app
```bash
streamlit run app.py
```

## API Keys

| Key | Required | Purpose |
|-----|----------|---------|
| `OPENROUTER_API_KEY` | ✅ Yes (or OpenAI) | Vision LLM calls |
| `OPENROUTER_MODEL` | Optional | Defaults to `meta-llama/llama-3.2-11b-vision-instruct:free` |
| `OPENAI_API_KEY` | Alternative | Use GPT-4o-mini if no OpenRouter |
| `HF_TOKEN` | Optional | Only needed for gated HuggingFace models |
| `TAVILY_API_KEY` | Optional | Better market research (falls back to DuckDuckGo) |

## Architecture

```
Upload → Stage 1 (Visual + Accessibility)
       → Stage 2 (UX Critique + Design System)
       → Stage 3 (Market Research + Competitor Compare)
       → Stage 4 (Coordinator synthesis)
       → PDF Export
```

### Agent Roster

| Agent | Analyzes |
|-------|---------|
| Visual Analysis | Layout, typography, color, CTA prominence |
| Accessibility Audit | WCAG 2.1 AA, contrast, touch targets |
| UX Critique | Nielsen heuristics, cognitive load, friction |
| Design System | Token consistency, spacing, components |
| Market Research | Category conventions, differentiation opportunities |
| Competitor Compare | RAG-based gap analysis vs. reference designs |

## Project Structure

```
multimodal_design_suite/
├── app.py              # Streamlit UI
├── agents.py           # 6 specialized agents + coordinator
├── graph.py            # LangGraph-style pipeline DAG
├── schemas.py          # Pydantic structured output models
├── rag.py              # Chroma + sentence-transformers RAG
├── image_utils.py      # Pillow image processing utilities
├── search_utils.py     # Tavily / DuckDuckGo market search
├── report.py           # ReportLab PDF generation
├── config.py           # .env config loader
├── sample_data/
│   └── reference_designs.json   # 15 curated reference designs
├── outputs/            # Chroma DB + generated PDFs
├── requirements.txt
├── .env.example
└── README.md
```

## Recommended Free Models (OpenRouter)

- `meta-llama/llama-3.2-11b-vision-instruct:free` — vision capable, free tier
- `google/gemini-flash-1.5` — fast, multimodal
- `qwen/qwen-2-vl-7b-instruct:free` — vision capable, free

## Demo Flow

1. Open the app at `http://localhost:8501`
2. Upload 1–4 design screenshots (PNG/JPG/WEBP)
3. Enter product category and optional context
4. Click **Initialize Reference Index** (first time only)
5. Click **Run Analysis**
6. Review per-agent findings in the Agent Results tab
7. See prioritized recommendations in the Recommendations tab
8. Check RAG benchmark matches in the RAG Matches tab
9. Export a PDF report from the Export tab
