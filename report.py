"""PDF report generation using ReportLab."""

from __future__ import annotations
import io
import os
from datetime import datetime
from typing import List

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, KeepTogether, PageBreak
)
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_RIGHT

from schemas import FinalReport, AgentResult, Recommendation


# ---------------------------------------------------------------------------
# Color palette
# ---------------------------------------------------------------------------

BRAND_BLUE = colors.HexColor("#1E40AF")
BRAND_INDIGO = colors.HexColor("#4F46E5")
LIGHT_GRAY = colors.HexColor("#F3F4F6")
MID_GRAY = colors.HexColor("#9CA3AF")
DARK_GRAY = colors.HexColor("#1F2937")
GREEN = colors.HexColor("#10B981")
YELLOW = colors.HexColor("#F59E0B")
RED = colors.HexColor("#EF4444")
ORANGE = colors.HexColor("#F97316")

SEVERITY_COLORS = {
    "critical": RED,
    "high": ORANGE,
    "medium": YELLOW,
    "low": GREEN,
    "info": BRAND_BLUE,
}

PRIORITY_COLORS = {
    "critical": RED,
    "high": ORANGE,
    "medium": YELLOW,
    "low": GREEN,
}


# ---------------------------------------------------------------------------
# Styles
# ---------------------------------------------------------------------------

def _build_styles():
    base = getSampleStyleSheet()
    styles = {
        "title": ParagraphStyle(
            "ReportTitle", parent=base["Title"],
            fontSize=22, textColor=BRAND_BLUE, spaceAfter=6,
            fontName="Helvetica-Bold", alignment=TA_LEFT
        ),
        "subtitle": ParagraphStyle(
            "Subtitle", parent=base["Normal"],
            fontSize=10, textColor=MID_GRAY, spaceAfter=12,
        ),
        "h2": ParagraphStyle(
            "H2", parent=base["Heading2"],
            fontSize=14, textColor=BRAND_BLUE, spaceBefore=14, spaceAfter=6,
            fontName="Helvetica-Bold", keepWithNext=True
        ),
        "h3": ParagraphStyle(
            "H3", parent=base["Heading3"],
            fontSize=11, textColor=DARK_GRAY, spaceBefore=10, spaceAfter=4,
            fontName="Helvetica-Bold", keepWithNext=True
        ),
        "body": ParagraphStyle(
            "Body", parent=base["Normal"],
            fontSize=9, textColor=DARK_GRAY, spaceAfter=6, leading=14,
        ),
        "small": ParagraphStyle(
            "Small", parent=base["Normal"],
            fontSize=8, textColor=DARK_GRAY, spaceAfter=2, leading=11,
        ),
        "table_header": ParagraphStyle(
            "TableHeader", parent=base["Normal"],
            fontSize=9, fontName="Helvetica-Bold", textColor=colors.white,
        ),
        "score_label": ParagraphStyle(
            "ScoreLabel", parent=base["Normal"],
            fontSize=10, textColor=MID_GRAY, alignment=TA_CENTER, fontName="Helvetica-Bold"
        ),
        "score_value": ParagraphStyle(
            "ScoreValue", parent=base["Normal"],
            fontSize=26, fontName="Helvetica-Bold", textColor=BRAND_BLUE,
            alignment=TA_CENTER,
        ),
    }
    return styles


# ---------------------------------------------------------------------------
# Score color helper
# ---------------------------------------------------------------------------

def _score_color(score: int) -> colors.Color:
    if score >= 80:
        return GREEN
    if score >= 60:
        return YELLOW
    return RED


# ---------------------------------------------------------------------------
# Section builders
# ---------------------------------------------------------------------------

def _cover_section(report: FinalReport, styles: dict) -> list:
    story = []
    story.append(Spacer(1, 10 * mm))
    story.append(Paragraph("Multimodal AI Design Analysis Suite", styles["title"]))
    story.append(Paragraph(
        f"Generated: {datetime.now().strftime('%B %d, %Y %H:%M')}",
        styles["subtitle"]
    ))
    story.append(HRFlowable(width="100%", thickness=1.5, color=BRAND_BLUE, spaceAfter=15))

    # Overall score card
    score_color = _score_color(report.overall_score)
    score_table = Table(
        [[
            Paragraph("OVERALL SCORE", styles["score_label"]),
        ], [
            Paragraph(f'<font color="#{score_color.hexval()[2:]}"><b>{report.overall_score}/100</b></font>',
                      styles["score_value"]),
        ]],
        colWidths=[180 * mm],  # Matches total printable width perfectly
    )
    score_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT_GRAY),
        ("BOX", (0, 0), (-1, -1), 0.5, MID_GRAY),
        ("ROUNDEDCORNERS", [4, 4, 4, 4]),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
    ]))
    story.append(score_table)
    story.append(Spacer(1, 6 * mm))

    # Executive summary
    story.append(Paragraph("Executive Summary", styles["h2"]))
    story.append(Paragraph(report.executive_summary, styles["body"]))
    story.append(Spacer(1, 6 * mm))

    return story


def _agent_scores_table(report: FinalReport, styles: dict) -> list:
    story = []
    story.append(Paragraph("Agent Score Summary", styles["h2"]))

    headers = [
        Paragraph("Agent", styles["table_header"]),
        Paragraph("Score", styles["table_header"]),
        Paragraph("Summary", styles["table_header"])
    ]
    rows = [headers]

    for agent in report.all_agent_results():
        score_str = f"{agent.score}/100"
        rows.append([
            Paragraph(agent.agent_name, styles["body"]),
            Paragraph(f'<font color="#{_score_color(agent.score).hexval()[2:]}"><b>{score_str}</b></font>',
                      styles["body"]),
            Paragraph(agent.summary, styles["small"]),
        ])

    if len(rows) > 1:
        # Adjusted width sum = 180mm to match margins perfectly
        t = Table(rows, colWidths=[45 * mm, 25 * mm, 110 * mm])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), BRAND_BLUE),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_GRAY]),
            ("GRID", (0, 0), (-1, -1), 0.5, MID_GRAY),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(t)

    story.append(Spacer(1, 6 * mm))
    return story


def _recommendations_section(report: FinalReport, styles: dict) -> list:
    story = []
    story.append(Paragraph("Top Prioritized Recommendations", styles["h2"]))

    recs = report.top_recommendations
    if not recs:
        # Fallback: collect from all agents
        seen = set()
        for agent in report.all_agent_results():
            for r in agent.recommendations:
                key = r.action[:50]
                if key not in seen:
                    recs.append(r)
                    seen.add(key)
        recs = sorted(recs, key=lambda r: ["critical", "high", "medium", "low"].index(r.priority))[:8]

    for i, rec in enumerate(recs, 1):
        pc = PRIORITY_COLORS.get(rec.priority, MID_GRAY)
        priority_badge = f'<font color="#{pc.hexval()[2:]}"><b>■ {rec.priority.upper()}</b></font>'
        header = Paragraph(f"{i}. {rec.action}", styles["h3"])
        priority_p = Paragraph(priority_badge, styles["small"])
        rationale_p = Paragraph(f"<i>{rec.rationale}</i>", styles["body"])

        # Wrapped in a KeepTogether block to ensure recommendations don't break awkwardly across pages
        block = KeepTogether([header, priority_p, rationale_p, Spacer(1, 3 * mm)])
        story.append(block)

    story.append(Spacer(1, 4 * mm))
    return story


def _findings_section(agent: AgentResult, styles: dict) -> list:
    story = []
    story.append(Paragraph(f"{agent.agent_name} — Findings", styles["h2"]))

    if agent.summary:
        story.append(Paragraph(agent.summary, styles["body"]))

    if agent.findings:
        headers = [
            Paragraph("Severity", styles["table_header"]),
            Paragraph("Region", styles["table_header"]),
            Paragraph("Finding", styles["table_header"])
        ]
        rows = [headers]
        for f in agent.findings:
            sc = SEVERITY_COLORS.get(f.severity, MID_GRAY)
            rows.append([
                Paragraph(f'<font color="#{sc.hexval()[2:]}"><b>{f.severity.upper()}</b></font>', styles["small"]),
                Paragraph(f.region, styles["small"]),
                Paragraph(f.text, styles["small"]),
            ])
        # Total layout width = 180mm
        t = Table(rows, colWidths=[25 * mm, 35 * mm, 120 * mm])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), DARK_GRAY),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_GRAY]),
            ("GRID", (0, 0), (-1, -1), 0.5, MID_GRAY),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        story.append(t)

    story.append(Spacer(1, 6 * mm))
    return story


def _rag_section(report: FinalReport, styles: dict) -> list:
    if not report.rag_matches:
        return []
    story = []
    story.append(Paragraph("RAG Reference Design Matches", styles["h2"]))

    headers = [
        Paragraph("Title", styles["table_header"]),
        Paragraph("Category", styles["table_header"]),
        Paragraph("Similarity", styles["table_header"]),
        Paragraph("Rationale", styles["table_header"])
    ]
    rows = [headers]
    for m in report.rag_matches[:6]:
        rows.append([
            Paragraph(m.title, styles["small"]),
            Paragraph(m.category, styles["small"]),
            Paragraph(f"{m.similarity_score:.0%}", styles["small"]),
            Paragraph(m.rationale, styles["small"]),
        ])

    # Total layout width = 180mm
    t = Table(rows, colWidths=[45 * mm, 30 * mm, 20 * mm, 85 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), BRAND_INDIGO),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_GRAY]),
        ("GRID", (0, 0), (-1, -1), 0.5, MID_GRAY),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(t)
    story.append(Spacer(1, 6 * mm))
    return story


# ---------------------------------------------------------------------------
# Main export function
# ---------------------------------------------------------------------------

def generate_pdf_report(report: FinalReport, output_path: str) -> str:
    """
    Generate a highly clean PDF report from FinalReport and save to output_path.
    Returns the output path.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Margins expanded slightly to 15mm. Full content width = 210 - 30 = 180mm.
    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        rightMargin=15 * mm,
        leftMargin=15 * mm,
        topMargin=15 * mm,
        bottomMargin=15 * mm,
    )

    styles = _build_styles()
    story = []

    # Cover + summary
    story.extend(_cover_section(report, styles))

    # Agent scores table
    story.extend(_agent_scores_table(report, styles))

    # Top recommendations
    story.extend(_recommendations_section(report, styles))

    # Per-agent findings
    for agent in report.all_agent_results():
        if agent and (agent.findings or agent.summary):
            story.extend(_findings_section(agent, styles))

    # RAG matches
    story.extend(_rag_section(report, styles))

    # Footer note layout container
    footer_story = []
    footer_story.append(HRFlowable(width="100%", thickness=0.5, color=MID_GRAY, spaceBefore=10, spaceAfter=4))
    footer_story.append(Paragraph(
        "Generated by Multimodal AI Design Analysis Suite · Powered by LangGraph + OpenRouter",
        ParagraphStyle("footer", fontSize=7, textColor=MID_GRAY, alignment=TA_CENTER),
    ))
    story.append(KeepTogether(footer_story))

    doc.build(story)
    return output_path


def generate_pdf_bytes(report: FinalReport) -> bytes:
    """Generate PDF and return as bytes (for Streamlit download)."""
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        path = tmp.name
    generate_pdf_report(report, path)
    with open(path, "rb") as f:
        data = f.read()
    os.unlink(path)
    return data