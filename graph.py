"""LangGraph DAG orchestration for design analysis pipeline."""

from __future__ import annotations
from typing import Annotated, List, Dict, Optional, Callable
from dataclasses import dataclass, field
import operator
import os

from PIL import Image
from langgraph.graph import StateGraph, START, END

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

def _merge_errors(left: Dict[str, str], right: Dict[str, str]) -> Dict[str, str]:
    """Merge error dictionaries emitted by parallel graph nodes."""
    return {**left, **right}


@dataclass
class PipelineState:
    """State schema for the LangGraph pipeline."""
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
    completed_agents: Annotated[List[str], operator.add] = field(default_factory=list)
    errors: Annotated[Dict[str, str], _merge_errors] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Node functions for LangGraph
# ---------------------------------------------------------------------------

# Global progress callback for nodes (set when graph is invoked)
_progress_callback: Optional[Callable] = None


def _update_progress(name: str, status: str):
    """Helper to update progress if callback is set."""
    if _progress_callback:
        try:
            _progress_callback(name, status)
        except Exception:
            pass


def node_visual_analysis(state: PipelineState) -> Dict:
    """Node for Visual Analysis agent."""
    try:
        _update_progress("Visual Analysis", "running")
        result = run_visual_analysis_agent(state.images, state.context)
        _update_progress("Visual Analysis", "done")
        return {"visual": result, "completed_agents": ["Visual Analysis"]}
    except Exception as e:
        _update_progress("Visual Analysis", "error")
        return {"visual": None, "errors": {"Visual Analysis": str(e)}}


def node_accessibility_audit(state: PipelineState) -> Dict:
    """Node for Accessibility Audit agent."""
    try:
        _update_progress("Accessibility Audit", "running")
        result = run_accessibility_agent(state.images, state.context)
        _update_progress("Accessibility Audit", "done")
        return {"accessibility": result, "completed_agents": ["Accessibility Audit"]}
    except Exception as e:
        _update_progress("Accessibility Audit", "error")
        return {"accessibility": None, "errors": {"Accessibility Audit": str(e)}}


def node_ux_critique(state: PipelineState) -> Dict:
    """Node for UX Critique agent (depends on Visual Analysis)."""
    try:
        _update_progress("UX Critique", "running")
        visual_summary = state.visual.summary if state.visual else ""
        result = run_ux_critique_agent(state.images, visual_summary, state.context)
        _update_progress("UX Critique", "done")
        return {"ux": result, "completed_agents": ["UX Critique"]}
    except Exception as e:
        _update_progress("UX Critique", "error")
        return {"ux": None, "errors": {"UX Critique": str(e)}}


def node_design_system(state: PipelineState) -> Dict:
    """Node for Design System agent (depends on Visual Analysis)."""
    try:
        _update_progress("Design System", "running")
        visual_summary = state.visual.summary if state.visual else ""
        result = run_design_system_agent(state.images, visual_summary, state.context)
        _update_progress("Design System", "done")
        return {"design_system": result, "completed_agents": ["Design System"]}
    except Exception as e:
        _update_progress("Design System", "error")
        return {"design_system": None, "errors": {"Design System": str(e)}}


def node_market_research(state: PipelineState) -> Dict:
    """Node for Market Research agent."""
    try:
        _update_progress("Market Research", "running")
        result = run_market_research_agent(
            state.category, state.context, state.competitor_names
        )
        _update_progress("Market Research", "done")
        return {"market": result, "completed_agents": ["Market Research"]}
    except Exception as e:
        _update_progress("Market Research", "error")
        return {"market": None, "errors": {"Market Research": str(e)}}


def node_competitor_compare(state: PipelineState) -> Dict:
    """Node for Competitor Compare agent (depends on Visual Analysis)."""
    try:
        _update_progress("Competitor Compare", "running")
        visual_summary = state.visual.summary if state.visual else ""
        result = run_competitor_compare_agent(
            state.images, state.category, visual_summary, state.context
        )
        _update_progress("Competitor Compare", "done")
        return {"competitor": result, "completed_agents": ["Competitor Compare"]}
    except Exception as e:
        _update_progress("Competitor Compare", "error")
        return {"competitor": None, "errors": {"Competitor Compare": str(e)}}


def node_coordinator(state: PipelineState) -> Dict:
    """Node for Coordinator agent (depends on all stage results)."""
    try:
        _update_progress("Coordinator", "running")
        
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

        coord = run_coordinator_agent(agent_summaries)

        top_recs = []
        for r in coord.get("top_recommendations", []):
            try:
                top_recs.append(Recommendation(**r))
            except Exception:
                pass

        rag_matches = state.competitor.rag_matches if state.competitor else []

        final_report = FinalReport(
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

        _update_progress("Coordinator", "done")
        return {"final_report": final_report, "completed_agents": ["Coordinator"]}
    except Exception as e:
        _update_progress("Coordinator", "error")
        return {"final_report": None, "errors": {"Coordinator": str(e)}}


# ---------------------------------------------------------------------------
# LangGraph StateGraph construction
# ---------------------------------------------------------------------------

def _build_graph():
    """Build and compile the LangGraph StateGraph."""
    # Create the state graph using the PipelineState dataclass
    graph = StateGraph(PipelineState)

    # Add all nodes
    # Stage 1: Visual Analysis and Accessibility (can run in parallel)
    graph.add_node("visual_analysis", node_visual_analysis)
    graph.add_node("accessibility_audit", node_accessibility_audit)

    # Stage 2: UX Critique and Design System (depend on visual_analysis, can run in parallel)
    graph.add_node("ux_critique", node_ux_critique)
    graph.add_node("design_system", node_design_system)

    # Stage 3: Market Research and Competitor Compare (can run in parallel)
    graph.add_node("market_research", node_market_research)
    graph.add_node("competitor_compare", node_competitor_compare)

    # Stage 4: Coordinator (depends on all stages)
    graph.add_node("coordinator", node_coordinator)

    # Add edges: START -> Stage 1 nodes (parallel execution)
    graph.add_edge(START, "visual_analysis")
    graph.add_edge(START, "accessibility_audit")

    # Add edges: Stage 1 -> Stage 2 nodes (parallel execution after Stage 1)
    graph.add_edge("visual_analysis", "ux_critique")
    graph.add_edge("visual_analysis", "design_system")

    # Add edges: Stage 1 -> Stage 3 nodes (parallel execution after Stage 1)
    graph.add_edge("visual_analysis", "market_research")
    graph.add_edge("visual_analysis", "competitor_compare")
    graph.add_edge("accessibility_audit", "market_research")
    graph.add_edge("accessibility_audit", "competitor_compare")

    # Add edges: Stage 2 & 3 -> Stage 4 (Coordinator depends on all)
    graph.add_edge("ux_critique", "coordinator")
    graph.add_edge("design_system", "coordinator")
    graph.add_edge("market_research", "coordinator")
    graph.add_edge("competitor_compare", "coordinator")

    # Add edges: Stage 4 -> END
    graph.add_edge("coordinator", END)

    # Compile the graph
    return graph.compile()


# Singleton compiled graph
_compiled_graph = None


def _get_compiled_graph():
    """Get or create the compiled graph (lazy initialization)."""
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = _build_graph()
    return _compiled_graph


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
    Run the full 4-stage LangGraph analysis pipeline with parallel node execution.

    Uses LangGraph's StateGraph for DAG orchestration with proper parallelization:
    - Stage 1: Visual Analysis + Accessibility Audit run in parallel
    - Stage 2: UX Critique + Design System run in parallel (after Stage 1)
    - Stage 3: Market Research + Competitor Compare run in parallel (after Stage 1)
    - Stage 4: Coordinator synthesizes all results (after Stages 2 & 3)

    Args:
        images: List of PIL Images to analyze.
        category: Product category (e.g. "SaaS dashboard", "e-commerce mobile").
        context: Additional business context.
        competitor_names: Comma-separated competitor names for research.
        progress_cb: Optional callback(agent_name: str, status: str) for live updates.

    Returns:
        FinalReport with all agent results and top recommendations.
    """
    global _progress_callback
    _progress_callback = progress_cb

    # Get the compiled graph
    compiled_graph = _get_compiled_graph()

    # Prepare initial state as PipelineState dataclass
    initial_state = PipelineState(
        images=images,
        category=category,
        context=context,
        competitor_names=competitor_names,
    )

    try:
        # Run the compiled graph
        result_state = compiled_graph.invoke(initial_state)
    finally:
        _progress_callback = None

    # Extract final report from result state
    if isinstance(result_state, PipelineState):
        return result_state.final_report
    else:
        return result_state.get("final_report")


# ---------------------------------------------------------------------------
# Graph visualization
# ---------------------------------------------------------------------------

def display_graph() -> None:
    """
    Display the LangGraph pipeline visualization as a Mermaid diagram in the terminal.
    
    Prints the Mermaid diagram code to stdout.
    Also saves the diagram to outputs/pipeline_graph.mmd for reference.
    """
    compiled_graph = _get_compiled_graph()
    
    try:
        # Get the Mermaid diagram code
        mermaid_code = compiled_graph.get_graph().draw_mermaid()
        
        # Save to file
        os.makedirs("outputs", exist_ok=True)
        with open("outputs/pipeline_graph.mmd", "w") as f:
            f.write(mermaid_code)
        print("✓ Mermaid diagram saved to: outputs/pipeline_graph.mmd")
        
        # Print to terminal
        print("\n📊 Mermaid Diagram:")
        print("=" * 70)
        print(mermaid_code)
        print("=" * 70)
        print("\n✓ Copy the above diagram to https://mermaid.live to visualize")
    
    except Exception as e:
        print(f"Could not display graph. Error: {e}")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 70)
    print("LangGraph Pipeline Visualization")
    print("=" * 70 + "\n")
    
    display_graph()
