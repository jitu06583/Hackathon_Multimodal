"""Six specialized design analysis agents backed by OpenRouter/OpenAI vision LLM."""

from __future__ import annotations
import json
import re
from typing import List, Dict, Any

from PIL import Image
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from config import config
from schemas import (
    Finding, Recommendation, AccessibilityIssue, DesignToken, RAGMatch,
    VisualAnalysisResult, UXCritiqueResult, MarketResearchResult,
    AccessibilityResult, DesignSystemResult, CompetitorCompareResult,
)
from image_utils import (
    image_to_base64, resize_for_api, estimate_text_contrast,
    check_touch_targets, generate_image_description_prompt,
)
from search_utils import search_market_research, format_search_results
from rag import retrieve_similar_designs


# ---------------------------------------------------------------------------
# LLM client factory
# ---------------------------------------------------------------------------

def _get_llm_client() -> ChatOpenAI:
    """Return a LangChain ChatOpenAI client configured for the active provider (OpenRouter or OpenAI)."""
    provider = config.get_llm_provider()
    
    if provider == "openrouter":
        return ChatOpenAI(
            model=config.OPENROUTER_MODEL,
            api_key=config.OPENROUTER_API_KEY,
            base_url=config.OPENROUTER_BASE_URL,
            temperature=0.3,
        )
    elif provider == "openai":
        return ChatOpenAI(
            model="gpt-4o-mini",
            api_key=config.OPENAI_API_KEY,
            temperature=0.3,
        )
    else:
        raise RuntimeError(
            "No LLM API key configured. Set OPENROUTER_API_KEY or OPENAI_API_KEY in .env"
        )


def _call_vision_llm(
    system_prompt: str,
    user_text: str,
    images: List[Image.Image],
    max_tokens: int = 1200,
) -> str:
    """Call vision-capable LLM with text + images using LangChain. Returns raw text response."""
    llm = _get_llm_client()
    llm = llm.bind(max_tokens=max_tokens)

    # Build message content with images
    content: List[dict] = [{"type": "text", "text": user_text}]
    for img in images:
        resized = resize_for_api(img, max_dim=1024)
        b64 = image_to_base64(resized)
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{b64}", "detail": "auto"},
        })

    # Create messages with system and human roles
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=content),
    ]

    response = llm.invoke(messages)
    return response.content or ""


def _call_text_llm(system_prompt: str, user_text: str, max_tokens: int = 800) -> str:
    """Call LLM with text only using LangChain (for agents that don't need images)."""
    llm = _get_llm_client()
    llm = llm.bind(max_tokens=max_tokens)
    
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_text),
    ]

    response = llm.invoke(messages)
    return response.content or ""


def _extract_json(text: str) -> dict:
    """Extract first JSON object from LLM response."""
    # Try direct parse
    try:
        return json.loads(text)
    except Exception:
        pass
    # Try extracting from markdown code block
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except Exception:
            pass
    # Try extracting any {...}
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            pass
    return {}


def _parse_findings(raw: list) -> List[Finding]:
    findings = []
    for f in raw or []:
        try:
            findings.append(Finding(**f))
        except Exception:
            pass
    return findings


def _parse_recommendations(raw: list) -> List[Recommendation]:
    recs = []
    for r in raw or []:
        try:
            recs.append(Recommendation(**r))
        except Exception:
            pass
    return recs


# ---------------------------------------------------------------------------
# 1. Visual Analysis Agent
# ---------------------------------------------------------------------------

VISUAL_SYSTEM = """You are a senior UI/UX visual designer. Analyze the provided design screenshot(s).
Evaluate: layout hierarchy, typography, color palette, visual balance, spacing, and CTA prominence.
Return ONLY valid JSON with this exact structure:
{
  "score": <int 0-100>,
  "summary": "<2-3 sentence overview>",
  "layout_score": <int 0-100>,
  "typography_score": <int 0-100>,
  "color_score": <int 0-100>,
  "cta_score": <int 0-100>,
  "findings": [{"severity":"medium","region":"<region>","text":"<issue>","evidence":"<evidence>"}],
  "recommendations": [{"priority":"high","action":"<action>","rationale":"<why>","reference":"<optional>"}]
}
Keep findings ≤ 5, recommendations ≤ 4. Be specific and actionable."""


def run_visual_analysis_agent(
    images: List[Image.Image], context: str = ""
) -> VisualAnalysisResult:
    img_context = generate_image_description_prompt(images[0]) if images else ""
    user_text = f"Context: {context}\nImage metadata: {img_context}\n\nAnalyze the design screenshot(s) and return JSON."

    try:
        raw = _call_vision_llm(VISUAL_SYSTEM, user_text, images, max_tokens=1200)
        data = _extract_json(raw)
        return VisualAnalysisResult(
            score=data.get("score", 60),
            summary=data.get("summary", "Visual analysis completed."),
            layout_score=data.get("layout_score", 60),
            typography_score=data.get("typography_score", 60),
            color_score=data.get("color_score", 60),
            cta_score=data.get("cta_score", 60),
            findings=_parse_findings(data.get("findings", [])),
            recommendations=_parse_recommendations(data.get("recommendations", [])),
        )
    except Exception as e:
        return VisualAnalysisResult(
            score=0,
            summary=f"Visual analysis failed: {e}",
            layout_score=0, typography_score=0, color_score=0, cta_score=0,
        )


# ---------------------------------------------------------------------------
# 2. UX Critique Agent
# ---------------------------------------------------------------------------

UX_SYSTEM = """You are a UX strategist applying Nielsen's heuristics, Fitts's Law, and cognitive load theory.
Analyze the uploaded screen(s) for user experience issues.
Return ONLY valid JSON:
{
  "score": <int 0-100>,
  "summary": "<overview>",
  "cognitive_load_level": "low|medium|high",
  "heuristic_violations": ["<violation1>", ...],
  "friction_points": ["<point1>", ...],
  "findings": [{"severity":"high","region":"<region>","text":"<issue>","evidence":"<evidence>"}],
  "recommendations": [{"priority":"high","action":"<action>","rationale":"<why>"}]
}
Heuristic violations ≤ 5, friction_points ≤ 4, findings ≤ 4, recommendations ≤ 3."""


def run_ux_critique_agent(
    images: List[Image.Image],
    visual_summary: str = "",
    context: str = "",
) -> UXCritiqueResult:
    user_text = (
        f"Context: {context}\n"
        f"Visual analysis summary: {visual_summary}\n"
        "Apply UX heuristics and return JSON."
    )
    try:
        raw = _call_vision_llm(UX_SYSTEM, user_text, images, max_tokens=1100)
        data = _extract_json(raw)
        return UXCritiqueResult(
            score=data.get("score", 60),
            summary=data.get("summary", "UX critique completed."),
            cognitive_load_level=data.get("cognitive_load_level", "medium"),  # type: ignore
            heuristic_violations=data.get("heuristic_violations", []),
            friction_points=data.get("friction_points", []),
            findings=_parse_findings(data.get("findings", [])),
            recommendations=_parse_recommendations(data.get("recommendations", [])),
        )
    except Exception as e:
        return UXCritiqueResult(score=0, summary=f"UX critique failed: {e}")


# ---------------------------------------------------------------------------
# 3. Accessibility Audit Agent
# ---------------------------------------------------------------------------

ACCESSIBILITY_SYSTEM = """You are a WCAG 2.1 AA accessibility specialist.
Audit the design screenshot for: contrast ratios, text readability, touch target sizes, focus order, and color-only information.
Return ONLY valid JSON:
{
  "score": <int 0-100>,
  "compliance_score": <int 0-100>,
  "wcag_level": "AA|A|fails AA",
  "summary": "<overview>",
  "issues": [
    {"wcag_criterion":"<e.g. 1.4.3 Contrast>","severity":"fail|warning|pass","region":"<region>","detail":"<detail>","fix":"<fix>"}
  ],
  "findings": [{"severity":"high","region":"<region>","text":"<issue>","evidence":"<evidence>"}],
  "recommendations": [{"priority":"high","action":"<action>","rationale":"<why>"}]
}
Issues ≤ 6, findings ≤ 4, recommendations ≤ 3."""


def run_accessibility_agent(
    images: List[Image.Image], context: str = ""
) -> AccessibilityResult:
    # Add Pillow-derived metrics to context
    img = images[0] if images else None
    pillow_data = {}
    if img:
        pillow_data = {
            **estimate_text_contrast(img),
            **check_touch_targets(img),
        }

    user_text = (
        f"Context: {context}\n"
        f"Pillow image metrics: {json.dumps(pillow_data)}\n"
        "Audit accessibility and return JSON."
    )
    try:
        raw = _call_vision_llm(ACCESSIBILITY_SYSTEM, user_text, images, max_tokens=1200)
        data = _extract_json(raw)

        issues = []
        for iss in data.get("issues", []):
            try:
                issues.append(AccessibilityIssue(**iss))
            except Exception:
                pass

        return AccessibilityResult(
            score=data.get("score", 60),
            compliance_score=data.get("compliance_score", 60),
            wcag_level=data.get("wcag_level", "AA"),  # type: ignore
            summary=data.get("summary", "Accessibility audit completed."),
            issues=issues,
            findings=_parse_findings(data.get("findings", [])),
            recommendations=_parse_recommendations(data.get("recommendations", [])),
        )
    except Exception as e:
        return AccessibilityResult(
            score=0, compliance_score=0,
            summary=f"Accessibility audit failed: {e}",
        )


# ---------------------------------------------------------------------------
# 4. Design System Agent
# ---------------------------------------------------------------------------

DESIGN_SYSTEM_PROMPT = """You are a design systems expert. Analyze the screenshot for consistency of:
colors, spacing, typography scale, border radius, shadows, button styles, and component variants.
Return ONLY valid JSON:
{
  "score": <int 0-100>,
  "consistency_score": <int 0-100>,
  "summary": "<overview>",
  "tokens": [
    {"token_type":"color|spacing|typography|radius|shadow","value":"<value>","consistent":true|false,"issue":"<optional>"}
  ],
  "flagged_outliers": ["<outlier1>", ...],
  "findings": [{"severity":"medium","region":"<region>","text":"<issue>","evidence":"<evidence>"}],
  "recommendations": [{"priority":"medium","action":"<action>","rationale":"<why>"}]
}
Tokens ≤ 8, outliers ≤ 4, findings ≤ 4, recommendations ≤ 3."""


def run_design_system_agent(
    images: List[Image.Image],
    visual_summary: str = "",
    context: str = "",
) -> DesignSystemResult:
    user_text = (
        f"Context: {context}\n"
        f"Visual summary: {visual_summary}\n"
        "Audit design system consistency and return JSON."
    )
    try:
        raw = _call_vision_llm(DESIGN_SYSTEM_PROMPT, user_text, images, max_tokens=1100)
        data = _extract_json(raw)

        tokens = []
        for t in data.get("tokens", []):
            try:
                tokens.append(DesignToken(**t))
            except Exception:
                pass

        return DesignSystemResult(
            score=data.get("score", 60),
            consistency_score=data.get("consistency_score", 60),
            summary=data.get("summary", "Design system audit completed."),
            tokens=tokens,
            flagged_outliers=data.get("flagged_outliers", []),
            findings=_parse_findings(data.get("findings", [])),
            recommendations=_parse_recommendations(data.get("recommendations", [])),
        )
    except Exception as e:
        return DesignSystemResult(score=0, consistency_score=0, summary=f"Design system audit failed: {e}")


# ---------------------------------------------------------------------------
# 5. Market Research Agent
# ---------------------------------------------------------------------------

MARKET_SYSTEM = """You are a product market analyst. Using the search results provided, summarize:
1. Category design conventions and user expectations.
2. Key competitor patterns.
3. Differentiation opportunities.
Return ONLY valid JSON:
{
  "score": <int 0-100>,
  "summary": "<overview>",
  "category_conventions": ["<convention1>", ...],
  "differentiation_opportunities": ["<opportunity1>", ...],
  "sources": ["<url1>", ...],
  "findings": [{"severity":"info","region":"Market","text":"<insight>","evidence":"<source>"}],
  "recommendations": [{"priority":"medium","action":"<action>","rationale":"<why>"}]
}"""


def run_market_research_agent(
    category: str = "mobile app",
    context: str = "",
    competitor_names: str = "",
) -> MarketResearchResult:
    query = f"{category} UI UX design patterns best practices {competitor_names}".strip()
    results = search_market_research(query, max_results=5)
    search_text = format_search_results(results)

    user_text = (
        f"Product category: {category}\n"
        f"Context: {context}\n"
        f"Competitors: {competitor_names}\n\n"
        f"Search results:\n{search_text}\n\n"
        "Synthesize market insights and return JSON."
    )
    try:
        raw = _call_text_llm(MARKET_SYSTEM, user_text, max_tokens=900)
        data = _extract_json(raw)
        return MarketResearchResult(
            score=data.get("score", 70),
            summary=data.get("summary", "Market research completed."),
            category_conventions=data.get("category_conventions", []),
            differentiation_opportunities=data.get("differentiation_opportunities", []),
            sources=[r["url"] for r in results if r.get("url")],
            findings=_parse_findings(data.get("findings", [])),
            recommendations=_parse_recommendations(data.get("recommendations", [])),
        )
    except Exception as e:
        return MarketResearchResult(score=0, summary=f"Market research failed: {e}")


# ---------------------------------------------------------------------------
# 6. Competitor Compare Agent
# ---------------------------------------------------------------------------

COMPETITOR_SYSTEM = """You are a competitive design analyst. Compare the uploaded design against
the reference patterns provided. Identify gaps, strengths, and alignment with best practices.
Return ONLY valid JSON:
{
  "score": <int 0-100>,
  "summary": "<overview>",
  "gap_analysis": ["<gap1>", ...],
  "best_practices_observed": ["<practice1>", ...],
  "findings": [{"severity":"medium","region":"<region>","text":"<finding>","evidence":"<evidence>"}],
  "recommendations": [{"priority":"high","action":"<action>","rationale":"<why>","reference":"<ref>"}]
}
Gap analysis ≤ 5, best practices ≤ 4, findings ≤ 4, recommendations ≤ 3."""


def run_competitor_compare_agent(
    images: List[Image.Image],
    category: str = "mobile app",
    visual_summary: str = "",
    context: str = "",
) -> CompetitorCompareResult:
    # Retrieve reference designs from RAG
    rag_query = f"{category} {context} {visual_summary}"[:300]
    rag_matches = retrieve_similar_designs(rag_query, n_results=5)
    rag_context = "\n".join(
        f"- {m.title} ({m.category}): {m.rationale} [score: {m.similarity_score:.2f}]"
        for m in rag_matches
    )

    user_text = (
        f"Category: {category}\nContext: {context}\n"
        f"Visual summary: {visual_summary}\n\n"
        f"Reference design matches from library:\n{rag_context or 'None available.'}\n\n"
        "Perform gap analysis and return JSON."
    )
    try:
        raw = _call_vision_llm(COMPETITOR_SYSTEM, user_text, images, max_tokens=1100)
        data = _extract_json(raw)
        return CompetitorCompareResult(
            score=data.get("score", 65),
            summary=data.get("summary", "Competitor comparison completed."),
            rag_matches=rag_matches,
            gap_analysis=data.get("gap_analysis", []),
            best_practices_observed=data.get("best_practices_observed", []),
            findings=_parse_findings(data.get("findings", [])),
            recommendations=_parse_recommendations(data.get("recommendations", [])),
        )
    except Exception as e:
        return CompetitorCompareResult(
            score=0, summary=f"Competitor compare failed: {e}",
            rag_matches=rag_matches,
        )


# ---------------------------------------------------------------------------
# Coordinator synthesis
# ---------------------------------------------------------------------------

COORDINATOR_SYSTEM = """You are a senior product design director synthesizing multiple expert agent reports.
Create a concise executive summary and a top-5 prioritized recommendation list.
Return ONLY valid JSON:
{
  "overall_score": <int 0-100>,
  "executive_summary": "<3-4 sentence summary>",
  "top_recommendations": [
    {"priority":"critical|high|medium","action":"<action>","rationale":"<why>","reference":"<optional>"}
  ]
}"""


def run_coordinator_agent(agent_summaries: Dict[str, Any]) -> Dict[str, Any]:

    # TODO: Reevaluate if we need to only send subset of summaries to avoid token limits. For now, truncate to 3000 chars.
    summaries_text = json.dumps(agent_summaries, indent=2)[:3000]
    user_text = f"Agent reports:\n{summaries_text}\n\nSynthesize and return JSON."
    try:
        raw = _call_text_llm(COORDINATOR_SYSTEM, user_text, max_tokens=800)
        data = _extract_json(raw)
        return {
            "overall_score": data.get("overall_score", 65),
            "executive_summary": data.get("executive_summary", "Analysis complete."),
            "top_recommendations": data.get("top_recommendations", []),
        }
    except Exception as e:
        return {
            "overall_score": 0,
            "executive_summary": f"Coordinator synthesis failed: {e}",
            "top_recommendations": [],
        }
