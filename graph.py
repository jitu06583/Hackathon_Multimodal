"""LangGraph DAG orchestration for design analysis pipeline."""

from __future__ import annotations
from typing import List, Dict, Any, Optional, Callable
from dataclasses import dataclass, field

from PIL import Image

from schemas import (
    FinalReport, VisualAnalysisResult, UXCritiqueResult,
    MarketResearchResult, AccessibilityResult, DesignSystemResult,
    CompetitorCompareResult, Recommendation,
)
from agents import (
    run_visual_analysis_agent,
    run_ux_critique_agent,
    run_accessibility_agent,
    run_design_system_agent,
    run_market_research_agent,
    run_competitor_compare_agent,
    run_coordinator_agent,
)


# ---------------------------------------------------------------------------
# Pipeline state
# ---------------------------------------------------------------------------

@dataclass
class PipelineState:
    images: List[Image.Image]
    category: str = "mobile app"
    context: str = ""
    competitor_names: str = ""

    # Stage 1 results
    visual: Optional[VisualAnalysisResult] = None
    accessibility: Optional[AccessibilityResult] = None

    # Stage 2 results
    ux: Optional[UXCritiqueResult] = None
    design_system: Optional[DesignSystemResult] = None

    # Stage 3 results
    market: Optional[MarketResearchResult] = None
    competitor: Optional[CompetitorCompareResult] = None

    # Final
    final_report: Optional[FinalReport] = None

    # Progress tracking
    completed_agents: List[str] = field(default_factory=list)
    errors: Dict[str, str] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Stage runners
# ---------------------------------------------------------------------------

def _safe_run(name: str, fn, state: PipelineState, progress_cb: Optional[Callable] = None):
    """Run an agent function with error handling and progress reporting."""
    try:
        if progress_cb:
            progress_cb(name, "running")
        result = fn()
        state.completed_agents.append(name)
        if progress_cb:
            progress_cb(name, "done")
        return result
    except Exception as e:
        state.errors[name] = str(e)
        if progress_cb:
            progress_cb(name, "error")
        return None


def stage_1_visual_and_accessibility(
    state: PipelineState, progress_cb: Optional[Callable] = None
):
    """Stage 1: Visual Analysis + Accessibility run in parallel (sequential here for simplicity)."""
    state.visual = _safe_run(
        "Visual Analysis",
        lambda: run_visual_analysis_agent(state.images, state.context),
        state, progress_cb,
    )
    state.accessibility = _safe_run(
        "Accessibility Audit",
        lambda: run_accessibility_agent(state.images, state.context),
        state, progress_cb,
    )


def stage_2_ux_and_design_system(
    state: PipelineState, progress_cb: Optional[Callable] = None
):
    """Stage 2: UX Critique + Design System (depend on visual summary)."""
    visual_summary = state.visual.summary if state.visual else ""

    state.ux = _safe_run(
        "UX Critique",
        lambda: run_ux_critique_agent(state.images, visual_summary, state.context),
        state, progress_cb,
    )
    state.design_system = _safe_run(
        "Design System",
        lambda: run_design_system_agent(state.images, visual_summary, state.context),
        state, progress_cb,
    )


def stage_3_market_and_competitor(
    state: PipelineState, progress_cb: Optional[Callable] = None
):
    """Stage 3: Market Research + Competitor Compare."""
    visual_summary = state.visual.summary if state.visual else ""

    state.market = _safe_run(
        "Market Research",
        lambda: run_market_research_agent(
            state.category, state.context, state.competitor_names
        ),
        state, progress_cb,
    )
    state.competitor = _safe_run(
        "Competitor Compare",
        lambda: run_competitor_compare_agent(
            state.images, state.category, visual_summary, state.context
        ),
        state, progress_cb,
    )


def stage_4_coordinator(
    state: PipelineState, progress_cb: Optional[Callable] = None
):
    """Stage 4: Coordinator synthesizes all agent outputs."""
    agent_summaries = {
        "visual_analysis": {
            "score": state.visual.score if state.visual else 0,
            "summary": state.visual.summary if state.visual else "",
            "findings": [f.model_dump() for f in (state.visual.findings if state.visual else [])],
        },
        "ux_critique": {
            "score": state.ux.score if state.ux else 0,
            "summary": state.ux.summary if state.ux else "",
            "heuristic_violations": state.ux.heuristic_violations if state.ux else [],
        },
        "accessibility": {
            "score": state.accessibility.score if state.accessibility else 0,
            "summary": state.accessibility.summary if state.accessibility else "",
            "wcag_level": state.accessibility.wcag_level if state.accessibility else "unknown",
        },
        "design_system": {
            "score": state.design_system.score if state.design_system else 0,
            "summary": state.design_system.summary if state.design_system else "",
        },
        "market_research": {
            "summary": state.market.summary if state.market else "",
            "conventions": state.market.category_conventions if state.market else [],
        },
        "competitor_compare": {
            "score": state.competitor.score if state.competitor else 0,
            "summary": state.competitor.summary if state.competitor else "",
            "gaps": state.competitor.gap_analysis if state.competitor else [],
        },
    }

    if progress_cb:
        progress_cb("Coordinator", "running")

    coord = run_coordinator_agent(agent_summaries)

    top_recs = []
    for r in coord.get("top_recommendations", []):
        try:
            top_recs.append(Recommendation(**r))
        except Exception:
            pass

    rag_matches = state.competitor.rag_matches if state.competitor else []

    state.final_report = FinalReport(
        overall_score=coord.get("overall_score", 65),
        executive_summary=coord.get("executive_summary", "Analysis complete."),
        visual_analysis=state.visual,
        ux_critique=state.ux,
        market_research=state.market,
        accessibility=state.accessibility,
        design_system=state.design_system,
        competitor_compare=state.competitor,
        top_recommendations=top_recs,
        rag_matches=rag_matches,
    )

    state.completed_agents.append("Coordinator")
    if progress_cb:
        progress_cb("Coordinator", "done")


# ---------------------------------------------------------------------------
# Main pipeline entry point
# ---------------------------------------------------------------------------

AGENT_STAGES = [
    ("Stage 1", ["Visual Analysis", "Accessibility Audit"]),
    ("Stage 2", ["UX Critique", "Design System"]),
    ("Stage 3", ["Market Research", "Competitor Compare"]),
    ("Stage 4", ["Coordinator"]),
]


def run_pipeline(
    images: List[Image.Image],
    category: str = "mobile app",
    context: str = "",
    competitor_names: str = "",
    progress_cb: Optional[Callable] = None,
) -> FinalReport:
    """
    Run the full 4-stage LangGraph-style analysis pipeline.

    Args:
        images: List of PIL Images to analyze.
        category: Product category (e.g. "SaaS dashboard", "e-commerce mobile").
        context: Additional business context.
        competitor_names: Comma-separated competitor names for research.
        progress_cb: Optional callback(agent_name: str, status: str) for live updates.

    Returns:
        FinalReport with all agent results and top recommendations.
    """
    state = PipelineState(
        images=images,
        category=category,
        context=context,
        competitor_names=competitor_names,
    )

    stage_1_visual_and_accessibility(state, progress_cb)
    stage_2_ux_and_design_system(state, progress_cb)
    stage_3_market_and_competitor(state, progress_cb)
    stage_4_coordinator(state, progress_cb)

    return state.final_report
