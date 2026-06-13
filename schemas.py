"""Pydantic schemas for structured agent outputs."""

from __future__ import annotations
from typing import List, Optional, Literal
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Sub-models
# ---------------------------------------------------------------------------

class Finding(BaseModel):
    severity: Literal["critical", "high", "medium", "low", "info"] = Field(default="medium", description="Severity level of the finding: critical issues require immediate attention, high are significant problems, medium are noteworthy, low are minor, info is informational")
    region: str = Field(description="UI region or component affected")
    text: str = Field(description="Description of the issue")
    evidence: str = Field(description="Supporting observation or rationale")


class Recommendation(BaseModel):
    priority: Literal["critical", "high", "medium", "low"] = Field(default="medium", description="Priority level for implementing this recommendation: critical must be addressed immediately, high are important, medium are good to have, low are nice to have")
    action: str = Field(description="Concrete improvement action")
    rationale: str = Field(description="Why this matters")
    reference: Optional[str] = Field(default=None, description="Benchmark or best-practice reference")


class AccessibilityIssue(BaseModel):
    wcag_criterion: str = Field(description="WCAG 2.1 criterion, e.g. 1.4.3 Contrast")
    severity: Literal["fail", "warning", "pass"] = Field(default="warning", description="Severity level: fail means it violates WCAG standards, warning means it may cause issues, pass means it meets standards")
    region: str = Field(description="UI region or component where the accessibility issue is located")
    detail: str = Field(description="Detailed explanation of the accessibility issue and its impact on users")
    fix: str = Field(description="Suggested fix or remediation steps to address the accessibility issue")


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
    agent_name: str = Field(default="Design System", description="The name of this analysis agent")
    tokens: List[DesignToken] = Field(default_factory=list, description="List of design tokens (colors, spacing, typography, etc.) identified in the design")
    consistency_score: int = Field(default=0, ge=0, le=100, description="Score 0-100 indicating how consistently design tokens are applied throughout the design")
    flagged_outliers: List[str] = Field(default_factory=list, description="List of design elements that deviate from established design system tokens")


class CompetitorCompareResult(AgentResult):
    agent_name: str = Field(default="Competitor Compare", description="The name of this analysis agent")
    rag_matches: List[RAGMatch] = Field(default_factory=list, description="List of similar designs and references found from competitor or best practice databases")
    gap_analysis: List[str] = Field(default_factory=list, description="List of gaps identified between this design and competitor designs in key areas")
    best_practices_observed: List[str] = Field(default_factory=list, description="List of best practices found in competitor designs that could be applied here")


# ---------------------------------------------------------------------------
# Final report
# ---------------------------------------------------------------------------

class FinalReport(BaseModel):
    overall_score: int = Field(ge=0, le=100, description="Score 0-100 representing the overall quality and performance of the design across all analyses")
    executive_summary: str = Field(description="High-level summary of the design analysis, main findings, and key recommendations")
    visual_analysis: Optional[VisualAnalysisResult] = Field(default=None, description="Results from visual design analysis including layout, typography, color, and CTA evaluation")
    ux_critique: Optional[UXCritiqueResult] = Field(default=None, description="Results from UX critique including heuristic violations and user experience assessment")
    market_research: Optional[MarketResearchResult] = Field(default=None, description="Results from market research showing industry conventions and differentiation opportunities")
    accessibility: Optional[AccessibilityResult] = Field(default=None, description="Results from accessibility audit including WCAG compliance and accessibility issues")
    design_system: Optional[DesignSystemResult] = Field(default=None, description="Results from design system analysis including design tokens and consistency assessment")
    competitor_compare: Optional[CompetitorCompareResult] = Field(default=None, description="Results from competitor comparison showing similar designs, gaps, and best practices")
    top_recommendations: List[Recommendation] = Field(default_factory=list, description="List of top priority recommendations aggregated from all agents")
    rag_matches: List[RAGMatch] = Field(default_factory=list, description="List of relevant reference designs and best practices from RAG database")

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
