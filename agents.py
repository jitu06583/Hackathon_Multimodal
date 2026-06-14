"""Six specialized design analysis agents backed by OpenRouter/OpenAI vision LLM."""

from __future__ import annotations
import json
import re
from typing import List, Optional, Dict, Any

from PIL import Image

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

def _get_openai_client():
    """Return an OpenAI-compatible client pointing at the configured provider."""
    from openai import OpenAI

    provider = config.get_llm_provider()
    if provider == "openrouter":
        return OpenAI(
            api_key=config.OPENROUTER_API_KEY,
            base_url=config.OPENROUTER_BASE_URL,
        ), config.OPENROUTER_MODEL
    elif provider == "openai":
        return OpenAI(api_key=config.OPENAI_API_KEY), "gpt-4o-mini"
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
    """Call vision-capable LLM with text + images. Returns raw text response."""
    client, model = _get_openai_client()

    content: List[dict] = [{"type": "text", "text": user_text}]
    for img in images:
        resized = resize_for_api(img, max_dim=1024)
        b64 = image_to_base64(resized)
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{b64}", "detail": "auto"},
        })

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ],
        max_tokens=max_tokens,
        temperature=0.3,
    )
    return response.choices[0].message.content or ""


def _call_text_llm(system_prompt: str, user_text: str, max_tokens: int = 800) -> str:
    """Call LLM with text only (for agents that don't need images)."""
    client, model = _get_openai_client()
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ],
        max_tokens=max_tokens,
        temperature=0.3,
    )
    return response.choices[0].message.content or ""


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
            cognitive_load_level=data.get("cognitive_load_level", "medium"),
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
            wcag_level=data.get("wcag_level", "AA"),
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


# ===========================================================================
# INTERRUPT / COMMAND PATTERN FOR RECOMMENDATIONS REVIEW
# ===========================================================================
#
# How it works in the LangGraph pipeline (graph.py):
#
#   graph.add_node("coordinator",   run_coordinator_node)
#   graph.add_node("human_review",  recommendations_interrupt_node)   ← NEW
#   graph.add_node("image_gen",     run_recommendations_image_node)   ← NEW
#
#   graph.add_edge("coordinator",  "human_review")
#   graph.add_edge("human_review", "image_gen")
#
# The interrupt node raises NodeInterrupt, pausing the graph and surfacing
# the coordinator's top_recommendations to the Streamlit UI.
# The UI renders them for editing, then resumes the graph by calling:
#
#   graph.invoke(Command(resume=ReviewCommand(...)), config=thread_config)
#
# The image_gen node then renders the approved recommendations into a PNG.
# ===========================================================================

from dataclasses import dataclass, field
from typing import Literal

# LangGraph interrupt — graceful import so the module loads even if langgraph
# is not installed (agents can still be called individually).
try:
    from langgraph.types import interrupt, Command
    _LANGGRAPH_AVAILABLE = True
except ImportError:
    _LANGGRAPH_AVAILABLE = False
    # Minimal shims so type annotations below resolve at import time
    class interrupt:  # type: ignore[no-redef]
        pass
    class Command:    # type: ignore[no-redef]
        pass


# ---------------------------------------------------------------------------
# ReviewCommand — the value the human sends back via Command(resume=...)
# ---------------------------------------------------------------------------

@dataclass
class ReviewCommand:
    """
    Encodes the human's decision after reviewing the coordinator's recommendations.

    action:
        "approve"  — accept all recommendations as-is and generate the image.
        "edit"     — replace top_recommendations with the edited list below.
        "reject"   — discard recommendations; skip image generation.

    edited_recommendations:
        Only used when action == "edit".  Each dict must match the
        Recommendation schema: {"priority", "action", "rationale", "reference"?}

    notes:
        Optional free-text notes from the reviewer (stored in graph state).
    """
    action: Literal["approve", "edit", "reject"] = "approve"
    edited_recommendations: List[Dict[str, Any]] = field(default_factory=list)
    notes: str = ""


# ---------------------------------------------------------------------------
# Interrupt node — call this as the "human_review" graph node
# ---------------------------------------------------------------------------

def recommendations_interrupt_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    LangGraph node that pauses execution and surfaces recommendations for human review.

    Raises NodeInterrupt (via langgraph.types.interrupt) so the graph suspends.
    When the caller resumes with Command(resume=ReviewCommand(...)), this node
    returns an updated state slice that the next node (image_gen) reads.

    State keys read:   "coordinator_result"  (dict with "top_recommendations")
    State keys written: "approved_recommendations", "review_notes", "review_action"
    """
    coordinator_result: Dict[str, Any] = state.get("coordinator_result", {})
    top_recs: List[Dict[str, Any]] = coordinator_result.get("top_recommendations", [])

    if not _LANGGRAPH_AVAILABLE:
        raise RuntimeError(
            "langgraph is not installed. "
            "Run: pip install langgraph  — then restart the app."
        )

    # ── PAUSE HERE ──────────────────────────────────────────────────────────
    # interrupt() serialises top_recs into the graph checkpoint so the UI can
    # display them.  Execution resumes when Command(resume=ReviewCommand(...))
    # is passed back into graph.invoke() / graph.stream().
    review_command: ReviewCommand = interrupt(
        {
            "type": "recommendations_review",
            "message": (
                "Review the top recommendations below. "
                "Resume with ReviewCommand(action='approve'|'edit'|'reject', ...)."
            ),
            "top_recommendations": top_recs,
        }
    )
    # ── RESUMED ─────────────────────────────────────────────────────────────

    if review_command.action == "edit":
        approved = review_command.edited_recommendations or top_recs
    elif review_command.action == "reject":
        approved = []
    else:  # "approve"
        approved = top_recs

    return {
        "approved_recommendations": approved,
        "review_notes": review_command.notes,
        "review_action": review_command.action,
    }


# ---------------------------------------------------------------------------
# Recommendations image generator
# ---------------------------------------------------------------------------

IMAGE_GEN_SYSTEM = """You are a visual design brief writer.
Given a list of design recommendations, produce a detailed, self-contained
image prompt that can be fed to an image generation model (e.g. DALL·E,
Stable Diffusion, Flux) to create a professional design recommendation card.

The card should:
- Have a clean, modern dark-mode look with a white/gray card layout
- Display a numbered list of the recommendations as legible text labels
- Use clear section headers and priority color-coding:
    critical → red  |  high → orange  |  medium → yellow  |  low → teal
- Include a top title: "Design Recommendations"
- Feel like a real design audit deliverable (think Figma handoff card)

Return ONLY the image prompt string — no JSON, no preamble."""


def generate_recommendations_image(
    approved_recommendations: List[Dict[str, Any]],
    overall_score: int = 0,
    executive_summary: str = "",
    output_path: Optional[str] = None,
) -> Optional[str]:
    """
    Generate a recommendations summary image via the vision LLM.

    The LLM is asked to produce a detailed image-generation prompt describing
    a polished design-audit card.  That prompt is then rendered into a PNG
    using the configured image provider (OpenAI images API when available,
    otherwise a Pillow-drawn fallback card).

    Args:
        approved_recommendations: List of recommendation dicts after human review.
        overall_score:            Overall design score from the coordinator.
        executive_summary:        Short summary from the coordinator.
        output_path:              Where to save the PNG.  Defaults to
                                  <CHROMA_PERSIST_DIR>/../recommendations_card.png

    Returns:
        Absolute path to the saved PNG, or None if generation failed.
    """
    import os

    if output_path is None:
        outputs_dir = os.path.join(os.path.dirname(config.CHROMA_PERSIST_DIR), "..")
        output_path = os.path.abspath(
            os.path.join(outputs_dir, "outputs", "recommendations_card.png")
        )
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    if not approved_recommendations:
        _draw_fallback_card(
            [], overall_score, executive_summary, output_path,
            note="No recommendations approved."
        )
        return output_path

    # ── Step 1: ask the LLM to write a rich image prompt ────────────────────
    recs_text = "\n".join(
        f"{i+1}. [{r.get('priority','medium').upper()}] {r.get('action','')}"
        f" — {r.get('rationale','')}"
        for i, r in enumerate(approved_recommendations)
    )
    user_text = (
        f"Overall design score: {overall_score}/100\n"
        f"Executive summary: {executive_summary}\n\n"
        f"Recommendations:\n{recs_text}\n\n"
        "Write the image generation prompt for the recommendations card."
    )
    try:
        image_prompt = _call_text_llm(IMAGE_GEN_SYSTEM, user_text, max_tokens=400).strip()
    except Exception as e:
        image_prompt = ""
        print(f"[image_gen] LLM prompt generation failed: {e}")

    # ── Step 2: try OpenAI Images API (dall-e-3) ────────────────────────────
    provider = config.get_llm_provider()
    generated = False

    if provider in ("openai",) and config.OPENAI_API_KEY and image_prompt:
        try:
            from openai import OpenAI
            oai = OpenAI(api_key=config.OPENAI_API_KEY)
            resp = oai.images.generate(
                model="dall-e-3",
                prompt=image_prompt[:1000],
                size="1024x1024",
                response_format="b64_json",
                n=1,
            )
            import base64
            img_bytes = base64.b64decode(resp.data[0].b64_json)
            with open(output_path, "wb") as fh:
                fh.write(img_bytes)
            generated = True
        except Exception as e:
            print(f"[image_gen] DALL·E generation failed, falling back to Pillow: {e}")

    # ── Step 3: Pillow fallback — always works, no extra API key needed ──────
    if not generated:
        _draw_fallback_card(
            approved_recommendations, overall_score, executive_summary,
            output_path, llm_prompt=image_prompt,
        )

    return output_path


def _draw_fallback_card(
    recommendations: List[Dict[str, Any]],
    overall_score: int,
    executive_summary: str,
    output_path: str,
    note: str = "",
    llm_prompt: str = "",
) -> None:
    """
    Render a styled recommendations card as a PNG using Pillow only.
    No external image API required.  Used when DALL·E is unavailable or fails.
    """
    from PIL import Image as PILImage, ImageDraw, ImageFont
    import textwrap

    # ── Canvas setup ─────────────────────────────────────────────────────────
    W, H = 900, max(700, 220 + len(recommendations) * 110)
    img = PILImage.new("RGB", (W, H), color=(18, 18, 24))   # near-black bg
    draw = ImageDraw.Draw(img)

    # Colour palette
    PRIORITY_COLORS = {
        "critical": (239, 68,  68),   # red-500
        "high":     (249, 115, 22),   # orange-500
        "medium":   (234, 179, 8),    # yellow-500
        "low":      (20,  184, 166),  # teal-500
    }
    WHITE   = (255, 255, 255)
    GRAY    = (160, 160, 180)
    CARD_BG = (30,  30,  42)
    ACCENT  = (99,  102, 241)         # indigo-500

    # Fonts — fall back to default if truetype unavailable
    def _font(size: int):
        try:
            return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size)
        except Exception:
            return ImageFont.load_default()

    def _font_reg(size: int):
        try:
            return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
        except Exception:
            return ImageFont.load_default()

    # ── Header bar ───────────────────────────────────────────────────────────
    draw.rectangle([(0, 0), (W, 72)], fill=ACCENT)
    draw.text((24, 18), "Design Recommendations", font=_font(26), fill=WHITE)
    score_label = f"Score: {overall_score}/100"
    draw.text((W - 160, 22), score_label, font=_font(22), fill=WHITE)

    # ── Executive summary ────────────────────────────────────────────────────
    y = 88
    if executive_summary:
        for line in textwrap.wrap(executive_summary, width=90)[:3]:
            draw.text((24, y), line, font=_font_reg(14), fill=GRAY)
            y += 20
    y += 10

    # ── Recommendation cards ─────────────────────────────────────────────────
    if note:
        draw.text((24, y), note, font=_font(16), fill=GRAY)
    else:
        for idx, rec in enumerate(recommendations):
            priority = rec.get("priority", "medium").lower()
            color    = PRIORITY_COLORS.get(priority, PRIORITY_COLORS["medium"])
            action   = rec.get("action", "")
            rationale= rec.get("rationale", "")
            ref      = rec.get("reference", "")

            # Card background
            card_top = y
            draw.rounded_rectangle([(20, card_top), (W - 20, card_top + 96)],
                                    radius=10, fill=CARD_BG)
            # Priority pill
            draw.rounded_rectangle([(32, card_top + 10), (32 + 90, card_top + 30)],
                                    radius=8, fill=color)
            draw.text((38, card_top + 11), priority.upper(), font=_font(12), fill=WHITE)

            # Index number
            draw.text((140, card_top + 10), f"#{idx + 1}", font=_font(14), fill=color)

            # Action text
            for i, line in enumerate(textwrap.wrap(action, width=80)[:2]):
                draw.text((32, card_top + 36 + i * 18), line, font=_font(14), fill=WHITE)

            # Rationale text
            rationale_lines = textwrap.wrap(rationale, width=95)[:2]
            for i, line in enumerate(rationale_lines):
                draw.text((32, card_top + 64 + i * 14), line, font=_font_reg(12), fill=GRAY)

            if ref:
                draw.text((W - 24 - len(ref) * 7, card_top + 76),
                          ref, font=_font_reg(11), fill=ACCENT)

            y += 110

    # ── Footer ────────────────────────────────────────────────────────────────
    draw.rectangle([(0, H - 32), (W, H)], fill=(12, 12, 18))
    draw.text((24, H - 22), "Multimodal Design Analysis Suite",
              font=_font_reg(11), fill=GRAY)
    if llm_prompt:
        snippet = llm_prompt[:80] + ("…" if len(llm_prompt) > 80 else "")
        draw.text((24, H - 10), f"Prompt: {snippet}", font=_font_reg(9), fill=(80, 80, 100))

    img.save(output_path, "PNG")


# ---------------------------------------------------------------------------
# LangGraph node wrapper — add as "image_gen" node in graph.py
# ---------------------------------------------------------------------------

def run_recommendations_image_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    LangGraph node.  Reads approved_recommendations from state (written by the
    human_review interrupt node) and generates the recommendations card PNG.

    State keys read:    "approved_recommendations", "coordinator_result"
    State keys written: "recommendations_image_path"

    Wire it in graph.py:
        graph.add_node("image_gen", run_recommendations_image_node)
        graph.add_edge("human_review", "image_gen")
    """
    approved: List[Dict[str, Any]] = state.get("approved_recommendations", [])
    coord: Dict[str, Any]          = state.get("coordinator_result", {})
    action: str                    = state.get("review_action", "approve")

    if action == "reject" or not approved:
        return {"recommendations_image_path": None}

    path = generate_recommendations_image(
        approved_recommendations=approved,
        overall_score=coord.get("overall_score", 0),
        executive_summary=coord.get("executive_summary", ""),
    )
    return {"recommendations_image_path": path}
