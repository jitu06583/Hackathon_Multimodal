"""Pydantic schemas for structured agent outputs."""

from __future__ import annotations
from typing import List, Optional, Literal
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Sub-models
# ---------------------------------------------------------------------------

class Finding(BaseModel):
    severity: Literal["critical", "high", "medium", "low", "info"] = "medium"
    region: str = Field(description="UI region or component affected")
    text: str = Field(description="Description of the issue")
    evidence: str = Field(description="Supporting observation or rationale")


class Recommendation(BaseModel):
    priority: Literal["critical", "high", "medium", "low"] = "medium"
    action: str = Field(description="Concrete improvement action")
    rationale: str = Field(description="Why this matters")
    reference: Optional[str] = Field(default=None, description="Benchmark or best-practice reference")


class AccessibilityIssue(BaseModel):
    wcag_criterion: str = Field(description="WCAG 2.1 criterion, e.g. 1.4.3 Contrast")
    severity: Literal["fail", "warning", "pass"] = "warning"
    region: str
    detail: str
    fix: str


class DesignToken(BaseModel):
    token_type: str = Field(description="color | spacing | typography | radius | shadow")
    value: str
    consistent: bool = True
    issue: Optional[str] = None


class RAGMatch(BaseModel):
    title: str
    category: str
    similarity_score: float
    rationale: str
    url: Optional[str] = None


# ---------------------------------------------------------------------------
# Agent result models
# ---------------------------------------------------------------------------

class AgentResult(BaseModel):
    agent_name: str
    score: int = Field(ge=0, le=100, description="0-100 quality score")
    summary: str
    findings: List[Finding] = []
    recommendations: List[Recommendation] = []
    raw_data: Optional[dict] = None


class VisualAnalysisResult(AgentResult):
    agent_name: str = "Visual Analysis"
    layout_score: int = Field(default=0, ge=0, le=100)
    typography_score: int = Field(default=0, ge=0, le=100)
    color_score: int = Field(default=0, ge=0, le=100)
    cta_score: int = Field(default=0, ge=0, le=100)


class UXCritiqueResult(AgentResult):
    agent_name: str = "UX Critique"
    heuristic_violations: List[str] = []
    friction_points: List[str] = []
    cognitive_load_level: Literal["low", "medium", "high"] = "medium"


class MarketResearchResult(AgentResult):
    agent_name: str = "Market Research"
    category_conventions: List[str] = []
    differentiation_opportunities: List[str] = []
    sources: List[str] = []


class AccessibilityResult(AgentResult):
    agent_name: str = "Accessibility Audit"
    wcag_level: Literal["AA", "A", "fails AA"] = "AA"
    issues: List[AccessibilityIssue] = []
    compliance_score: int = Field(default=0, ge=0, le=100)


class DesignSystemResult(AgentResult):
    agent_name: str = "Design System"
    tokens: List[DesignToken] = []
    consistency_score: int = Field(default=0, ge=0, le=100)
    flagged_outliers: List[str] = []


class CompetitorCompareResult(AgentResult):
    agent_name: str = "Competitor Compare"
    rag_matches: List[RAGMatch] = []
    gap_analysis: List[str] = []
    best_practices_observed: List[str] = []


# ---------------------------------------------------------------------------
# Final report
# ---------------------------------------------------------------------------

class FinalReport(BaseModel):
    overall_score: int = Field(ge=0, le=100)
    executive_summary: str
    visual_analysis: Optional[VisualAnalysisResult] = None
    ux_critique: Optional[UXCritiqueResult] = None
    market_research: Optional[MarketResearchResult] = None
    accessibility: Optional[AccessibilityResult] = None
    design_system: Optional[DesignSystemResult] = None
    competitor_compare: Optional[CompetitorCompareResult] = None
    top_recommendations: List[Recommendation] = []
    rag_matches: List[RAGMatch] = []

    def all_agent_results(self) -> List[AgentResult]:
        results = []
        for field in [
            self.visual_analysis,
            self.ux_critique,
            self.market_research,
            self.accessibility,
            self.design_system,
            self.competitor_compare,
        ]:
            if field is not None:
                results.append(field)
        return results
