# Product Requirements Document: Multimodal AI Design Analysis Suite

## 1. Product Summary

The Multimodal AI Design Analysis Suite is a Streamlit-based hackathon application that allows users to upload product, web, or mobile app design screenshots and receive structured analysis from multiple AI agents. The system combines multimodal vision models, LangGraph agent orchestration, image RAG, market search, and deterministic report generation to produce actionable UI/UX recommendations.

The product is designed for product managers, UI/UX designers, developers, startup founders, and hackathon judges who need fast, explainable design review and competitive insight.

## 2. Goal

Build a working demo that proves GenAI can automate design review by analyzing screenshots, comparing them against design references, auditing accessibility and design-system consistency, and exporting a prioritized improvement report.

## 3. Target Users

- Product teams reviewing early UI concepts.
- Designers validating layout, hierarchy, accessibility, and consistency.
- Developers converting designs into production-ready interfaces.
- Startup teams benchmarking product screens against competitors.
- Hackathon judges evaluating practical multimodal AI use cases.

## 4. Core User Journey

1. User opens the Streamlit app.
2. User uploads one or more design screenshots.
3. User optionally enters product category, target audience, competitor names, or business context.
4. User clicks "Run Analysis".
5. LangGraph runs specialized agents in a staged workflow.
6. User reviews:
   - Overall score and summary.
   - Per-agent findings.
   - Prioritized recommendations.
   - Accessibility issues.
   - Design-system consistency audit.
   - Market and competitor insights.
   - RAG matches from reference designs.
7. User exports the final report as PDF.

## 5. Required Tech Stack

- Python
- Streamlit for UI
- LangGraph and LangChain for agent workflow
- OpenRouter, OpenAI, or Gemini vision model for multimodal reasoning
- Free or low-token LLM models where possible
- HuggingFace Embeddings API for embeddings
- Chroma for vector storage
- Pydantic for structured outputs
- Pillow for image processing
- Playwright for optional screenshot capture and browser-based validation
- python-dotenv for environment variables
- ReportLab for PDF export
- Tavily or DuckDuckGo Search for market research

## 6. Application Modules

### 6.1 Streamlit UI

The UI should be clean, compact, and demo-friendly. It should follow the supplied HTML concept:

- Header with product name and status badges.
- Sidebar with upload control, agent roster, RAG index status, and run button.
- Main area with tabs:
  - Overview
  - Agent Results
  - Comparison
  - RAG Matches
  - Export Report
- Preview cards for uploaded screenshots.
- Live agent pipeline status.
- Score cards and findings grouped by severity.
- Prioritized recommendation list.
- PDF export action.

### 6.2 Agent Orchestration

LangGraph should coordinate the analysis workflow as a DAG:

1. Visual Analysis Agent and Accessibility Audit Agent run first.
2. UX Critique Agent and Design System Agent run after visual analysis.
3. Market Research Agent and Competitor Compare Agent run after earlier findings are available.
4. Coordinator Agent synthesizes all agent outputs into the final report.

## 7. Agent Roster

### 7.1 Visual Analysis Agent

Responsibilities:

- Analyze raw screenshots using a vision-capable LLM.
- Evaluate layout hierarchy, typography, color palette, visual balance, spacing, and CTA prominence.
- Return a score, key findings, affected regions, and improvement recommendations.

### 7.2 UX Critique Agent

Responsibilities:

- Apply UX heuristics including Nielsen's heuristics, Fitts's Law, cognitive load, and task clarity.
- Identify user-flow friction across multiple uploaded screens.
- Estimate risk areas such as confusion, drop-off, or low discoverability.

### 7.3 Market Research Agent

Responsibilities:

- Use Tavily or DuckDuckGo search to gather competitor and market context.
- Summarize category conventions and design expectations.
- Identify opportunities for differentiation.

### 7.4 Accessibility Audit Agent

Responsibilities:

- Inspect contrast, readable text areas, touch target sizes, visual focus order, and WCAG 2.1 AA risks.
- Use Pillow-based image processing where possible.
- Return a compliance matrix and remediation actions.

### 7.5 Design System Agent

Responsibilities:

- Detect consistency of colors, spacing, typography scale, border radius, shadows, and repeated component variants.
- Produce a token consistency summary and flag outliers.

### 7.6 Competitor Compare Agent

Responsibilities:

- Compare uploaded screenshots with reference designs using image/text embeddings in Chroma.
- Retrieve similar design examples.
- Produce a gap analysis against best-in-class patterns.

## 8. RAG Requirements

The demo should include a lightweight image RAG pipeline:

- Store reference design metadata in Chroma.
- Use HuggingFace embeddings for text descriptions, tags, categories, and optional image-derived captions.
- Support retrieval by uploaded design context, category, and agent-generated observations.
- Show top matching references with similarity scores and rationale.

For the hackathon version, the reference corpus can be a curated local seed dataset with sample metadata. The implementation should allow future expansion to real design sources such as Mobbin, Dribbble, app store screenshots, or internal design libraries.

## 9. Structured Output Schema

All agents should return Pydantic-validated structured data:

```json
{
  "agent_name": "Visual Analysis",
  "score": 82,
  "summary": "Clear hierarchy but weak CTA contrast.",
  "findings": [
    {
      "severity": "medium",
      "region": "Hero CTA",
      "text": "Primary action blends into surrounding background.",
      "evidence": "Low visual contrast and competing secondary action."
    }
  ],
  "recommendations": [
    {
      "priority": "high",
      "action": "Increase primary CTA contrast and spacing.",
      "rationale": "Improves discoverability and task completion likelihood.",
      "reference": "Retrieved SaaS onboarding benchmark"
    }
  ]
}
```

## 10. Environment Variables

The app should use `.env` for credentials:

```env
OPENROUTER_API_KEY=
OPENROUTER_MODEL=
GEMINI_API_KEY=
OPENAI_API_KEY=
HF_TOKEN=
TAVILY_API_KEY=
```

OpenRouter should be supported as the preferred hackathon option because the user already has an OpenRouter key and wants free or low-token models.

## 11. Folder Structure

All demo scripts should live in one project folder:

```text
multimodal_design_suite/
  app.py
  agents.py
  graph.py
  schemas.py
  rag.py
  image_utils.py
  search_utils.py
  report.py
  config.py
  sample_data/
    reference_designs.json
  outputs/
  requirements.txt
  .env.example
  README.md
```

## 12. Functional Requirements

- Upload PNG, JPG, JPEG, or WEBP screenshots.
- Preview uploaded images in the UI.
- Run all agents through LangGraph.
- Show real-time pipeline status in Streamlit.
- Call a vision-capable model for screenshot reasoning.
- Use Chroma retrieval for benchmark/reference context.
- Use market search for competitor context.
- Validate agent output with Pydantic.
- Generate final prioritized recommendations.
- Export a PDF report using ReportLab.
- Keep the UI clean and easy to demo.

## 13. Non-Functional Requirements

- Should run locally with `streamlit run app.py`.
- Should degrade gracefully if optional API keys are missing.
- Should use low-token prompts and concise JSON outputs.
- Should cache embeddings and reference index creation.
- Should keep hackathon demo latency reasonable.
- Should avoid storing API keys in source code.

## 14. Demo Success Criteria

The project is successful if a judge can:

1. Upload one or more UI screenshots.
2. Run the analysis pipeline.
3. See six specialized agent outputs.
4. View RAG-based benchmark matches.
5. Read a clear prioritized improvement plan.
6. Export a professional PDF report.
7. Understand that the architecture uses multimodal AI, RAG, agents, and structured outputs.

## 15. Implementation Feasibility

This solution is feasible with the requested stack. I understand the product goal, architecture, required agents, UI expectations, and hackathon constraints. I can build the working Python + Streamlit implementation with LangGraph orchestration, OpenRouter/Gemini/OpenAI vision calls, Chroma RAG, Pydantic schemas, Pillow image utilities, DuckDuckGo/Tavily market search, and ReportLab PDF export.

Recommended implementation order:

1. Scaffold the one-folder Python project and `requirements.txt`.
2. Build Pydantic schemas and config loading.
3. Implement image upload, preview, and clean Streamlit UI.
4. Implement agent prompts and OpenRouter vision client.
5. Add LangGraph orchestration.
6. Add Chroma reference index and retrieval.
7. Add market search.
8. Add PDF export.
9. Test with sample screenshots and polish the demo flow.
