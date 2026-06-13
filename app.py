"""Multimodal AI Design Analysis Suite — Streamlit App."""

from __future__ import annotations
import os
import sys
import io
import time
from typing import List, Optional, Dict

import streamlit as st
from PIL import Image

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))

from config import config
from schemas import FinalReport
from graph import run_pipeline, AGENT_STAGES
from rag import seed_reference_index, get_index_status
from report import generate_pdf_bytes

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Multimodal AI Design Analysis Suite",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------

st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1E40AF 0%, #4F46E5 100%);
        padding: 1.2rem 1.5rem;
        border-radius: 12px;
        color: white;
        margin-bottom: 1rem;
    }
    .main-header h1 { margin: 0; font-size: 1.6rem; font-weight: 700; }
    .main-header p  { margin: 0.2rem 0 0; font-size: 0.85rem; opacity: 0.85; }
    .badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 600;
        margin-left: 8px;
    }
    .badge-blue   { background: #DBEAFE; color: #1E40AF; }
    .badge-green  { background: #D1FAE5; color: #065F46; }
    .badge-purple { background: #EDE9FE; color: #5B21B6; }

    .score-card {
        background: white;
        border: 1px solid #E5E7EB;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
        box-shadow: 0 1px 4px rgba(0,0,0,0.06);
    }
    .score-card .score-num { font-size: 2rem; font-weight: 800; }
    .score-card .score-lbl { font-size: 0.75rem; color: #6B7280; margin-top: 2px; }

    .severity-critical { color: #EF4444; font-weight: 700; }
    .severity-high     { color: #F97316; font-weight: 700; }
    .severity-medium   { color: #F59E0B; font-weight: 700; }
    .severity-low      { color: #10B981; font-weight: 700; }
    .severity-info     { color: #3B82F6; font-weight: 700; }

    .agent-card {
        background: #F9FAFB;
        border-left: 4px solid #4F46E5;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        margin-bottom: 0.6rem;
    }
    .finding-row {
        background: white;
        border: 1px solid #E5E7EB;
        border-radius: 6px;
        padding: 0.6rem 0.8rem;
        margin-bottom: 0.4rem;
        font-size: 0.85rem;
    }
    .rec-card {
        background: #EFF6FF;
        border-radius: 8px;
        padding: 0.7rem 1rem;
        margin-bottom: 0.5rem;
    }
    .rag-card {
        background: white;
        border: 1px solid #E5E7EB;
        border-radius: 8px;
        padding: 0.7rem;
        margin-bottom: 0.5rem;
    }
    .pipeline-step {
        display: flex;
        align-items: center;
        padding: 0.35rem 0;
        font-size: 0.82rem;
    }
    .step-dot {
        width: 10px; height: 10px;
        border-radius: 50%;
        margin-right: 8px;
        flex-shrink: 0;
    }
    .dot-pending  { background: #D1D5DB; }
    .dot-running  { background: #F59E0B; animation: pulse 1s infinite; }
    .dot-done     { background: #10B981; }
    .dot-error    { background: #EF4444; }
    @keyframes pulse { 0%,100% { opacity:1; } 50% { opacity:0.4; } }

    div[data-testid="stSidebar"] { background: #F8FAFC; }
    .stTabs [data-baseweb="tab-list"] { gap: 4px; }
    .stTabs [data-baseweb="tab"] {
        border-radius: 6px 6px 0 0;
        padding: 6px 18px;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Session state helpers
# ---------------------------------------------------------------------------

def _init_state():
    defaults = {
        "report": None,
        "agent_statuses": {},
        "running": False,
        "images": [],
        "rag_seeded": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.markdown("""
<div class="main-header">
  <h1>🎨 Multimodal AI Design Analysis Suite
    <span class="badge badge-blue">LangGraph</span>
    <span class="badge badge-green">RAG</span>
    <span class="badge badge-purple">Multimodal AI</span>
  </h1>
  <p>Upload design screenshots · Run 6 specialized AI agents · Get prioritized recommendations · Export PDF</p>
</div>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### 📁 Upload Designs")
    uploaded_files = st.file_uploader(
        "PNG / JPG / WEBP",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("### ⚙️ Analysis Context")
    category = st.text_input(
        "Product Category",
        value="mobile app",
        placeholder="e.g. SaaS dashboard, e-commerce",
    )
    target_audience = st.text_input(
        "Target Audience",
        placeholder="e.g. B2B professionals, Gen Z shoppers",
    )
    competitor_names = st.text_input(
        "Competitors (optional)",
        placeholder="e.g. Figma, Notion, Linear",
    )
    business_context = st.text_area(
        "Business Context (optional)",
        placeholder="e.g. Early-stage SaaS onboarding flow for SMBs",
        height=80,
    )

    st.markdown("---")
    st.markdown("### 🤖 Agent Roster")
    agent_list = [
        "🔍 Visual Analysis",
        "♿ Accessibility Audit",
        "🧪 UX Critique",
        "🎨 Design System",
        "📊 Market Research",
        "🏆 Competitor Compare",
    ]
    for a in agent_list:
        st.markdown(f"<small>✓ {a}</small>", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 📚 RAG Index")
    if st.button("🔄 Initialize Reference Index"):
        with st.spinner("Seeding reference designs..."):
            n = seed_reference_index(force=True)
            st.session_state["rag_seeded"] = True
            st.success(f"Indexed {n} reference designs")

    status = get_index_status()
    if status["indexed"]:
        st.markdown(
            f"<small>✅ {status['count']} designs indexed</small>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown("<small>⚪ Not yet indexed</small>", unsafe_allow_html=True)

    st.markdown("---")
    run_disabled = not uploaded_files or st.session_state["running"]
    run_btn = st.button(
        "🚀 Run Analysis",
        use_container_width=True,
        disabled=run_disabled,
        type="primary",
    )

    if not config.get_llm_provider() or config.get_llm_provider() == "none":
        st.warning("⚠️ No LLM API key found. Add OPENROUTER_API_KEY to .env")


# ---------------------------------------------------------------------------
# Image loading
# ---------------------------------------------------------------------------

images: List[Image.Image] = []
if uploaded_files:
    for uf in uploaded_files:
        try:
            img = Image.open(io.BytesIO(uf.read())).convert("RGB")
            images.append(img)
        except Exception:
            st.error(f"Could not load {uf.name}")
    st.session_state["images"] = images


# ---------------------------------------------------------------------------
# Pipeline execution
# ---------------------------------------------------------------------------

if run_btn and images:
    st.session_state["running"] = True
    st.session_state["report"] = None
    st.session_state["agent_statuses"] = {
        "Visual Analysis": "pending",
        "Accessibility Audit": "pending",
        "UX Critique": "pending",
        "Design System": "pending",
        "Market Research": "pending",
        "Competitor Compare": "pending",
        "Coordinator": "pending",
    }

    # Seed RAG if not done yet
    if not st.session_state.get("rag_seeded"):
        seed_reference_index()
        st.session_state["rag_seeded"] = True

    context_str = f"{target_audience}. {business_context}".strip(". ")

    # Pipeline status display
    status_placeholder = st.empty()

    def update_status(agent_name: str, status: str):
        st.session_state["agent_statuses"][agent_name] = status

    def render_status():
        dot_cls = {
            "pending": "dot-pending", "running": "dot-running",
            "done": "dot-done", "error": "dot-error",
        }
        html = "<div style='background:#F9FAFB;border-radius:8px;padding:12px 16px;margin-bottom:8px'>"
        html += "<b style='font-size:0.85rem;color:#374151'>🔄 Pipeline Status</b><br/><br/>"
        for name, s in st.session_state["agent_statuses"].items():
            dc = dot_cls.get(s, "dot-pending")
            icon = {"pending": "⏳", "running": "⚡", "done": "✅", "error": "❌"}.get(s, "")
            html += f"<div class='pipeline-step'><div class='step-dot {dc}'></div>{icon} {name}</div>"
        html += "</div>"
        status_placeholder.markdown(html, unsafe_allow_html=True)

    render_status()

    def progress_cb(agent_name: str, status: str):
        update_status(agent_name, status)
        render_status()

    try:
        report = run_pipeline(
            images=images,
            category=category,
            context=context_str,
            competitor_names=competitor_names,
            progress_cb=progress_cb,
        )
        st.session_state["report"] = report
    except Exception as e:
        st.error(f"Pipeline error: {e}")
    finally:
        st.session_state["running"] = False

    st.rerun()


# ---------------------------------------------------------------------------
# Results display
# ---------------------------------------------------------------------------

report: Optional[FinalReport] = st.session_state.get("report")

# Image previews (always show if uploaded)
if images:
    with st.expander("📸 Uploaded Screenshots", expanded=(report is None)):
        cols = st.columns(min(len(images), 4))
        for i, (img, col) in enumerate(zip(images, cols)):
            col.image(img, caption=f"Screen {i+1}", use_container_width=True)

if report is None:
    if not images:
        st.info("👈 Upload design screenshots in the sidebar and click **Run Analysis** to get started.")
    elif not st.session_state["running"]:
        st.info("👈 Click **Run Analysis** in the sidebar.")
    st.stop()


# ---------------------------------------------------------------------------
# Score cards row
# ---------------------------------------------------------------------------

st.markdown("### 📊 Analysis Results")
score_cols = st.columns(7)
agents_for_scores = [
    ("Overall", report.overall_score),
    ("Visual", report.visual_analysis.score if report.visual_analysis else 0),
    ("UX", report.ux_critique.score if report.ux_critique else 0),
    ("Access.", report.accessibility.score if report.accessibility else 0),
    ("Design Sys.", report.design_system.score if report.design_system else 0),
    ("Market", report.market_research.score if report.market_research else 0),
    ("Competitor", report.competitor_compare.score if report.competitor_compare else 0),
]

score_colors_map = lambda s: "#10B981" if s >= 80 else "#F59E0B" if s >= 60 else "#EF4444"

for col, (label, score) in zip(score_cols, agents_for_scores):
    col.markdown(
        f"""<div class="score-card">
            <div class="score-num" style="color:{score_colors_map(score)}">{score}</div>
            <div class="score-lbl">{label}</div>
        </div>""",
        unsafe_allow_html=True,
    )

st.markdown("")

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab_overview, tab_agents, tab_recs, tab_rag, tab_export = st.tabs([
    "📋 Overview",
    "🤖 Agent Results",
    "🎯 Recommendations",
    "🔍 RAG Matches",
    "📄 Export Report",
])


# ── Tab 1: Overview ──────────────────────────────────────────────────────────

with tab_overview:
    st.markdown("#### Executive Summary")
    st.info(report.executive_summary)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Key Findings by Severity")
        severity_order = ["critical", "high", "medium", "low", "info"]
        all_findings = []
        for agent in report.all_agent_results():
            for f in agent.findings:
                all_findings.append((agent.agent_name, f))

        all_findings.sort(key=lambda x: severity_order.index(x[1].severity) if x[1].severity in severity_order else 5)

        if all_findings:
            for agent_name, f in all_findings[:8]:
                sev_cls = f"severity-{f.severity}"
                st.markdown(
                    f"""<div class="finding-row">
                        <span class="{sev_cls}">[{f.severity.upper()}]</span>
                        <b> {f.region}</b> · <i>{agent_name}</i><br/>
                        {f.text}
                    </div>""",
                    unsafe_allow_html=True,
                )
        else:
            st.success("No critical findings detected.")

    with col2:
        st.markdown("#### Top Recommendations")
        recs = report.top_recommendations or []
        if not recs:
            for agent in report.all_agent_results():
                recs.extend(agent.recommendations)
            recs = sorted(recs, key=lambda r: ["critical", "high", "medium", "low"].index(r.priority) if r.priority in ["critical","high","medium","low"] else 4)[:6]

        for rec in recs[:6]:
            pc = {"critical": "#EF4444", "high": "#F97316", "medium": "#F59E0B", "low": "#10B981"}.get(rec.priority, "#6B7280")
            st.markdown(
                f"""<div class="rec-card">
                    <span style="color:{pc};font-weight:700">[{rec.priority.upper()}]</span>
                    <b> {rec.action}</b><br/>
                    <small style="color:#6B7280">{rec.rationale}</small>
                </div>""",
                unsafe_allow_html=True,
            )


# ── Tab 2: Agent Results ──────────────────────────────────────────────────────

with tab_agents:
    agent_results = report.all_agent_results()
    if not agent_results:
        st.warning("No agent results available.")
    else:
        for agent in agent_results:
            score_color = score_colors_map(agent.score)
            with st.expander(f"**{agent.agent_name}** — Score: {agent.score}/100", expanded=False):
                st.markdown(
                    f"""<div class="agent-card">
                        <span style="font-size:1.5rem;font-weight:800;color:{score_color}">{agent.score}/100</span>
                        &nbsp;&nbsp;<span style="color:#374151">{agent.summary}</span>
                    </div>""",
                    unsafe_allow_html=True,
                )

                # Extra fields per agent type
                from schemas import (
                    VisualAnalysisResult, UXCritiqueResult,
                    AccessibilityResult, DesignSystemResult,
                    MarketResearchResult, CompetitorCompareResult,
                )

                if isinstance(agent, VisualAnalysisResult):
                    c1, c2, c3, c4 = st.columns(4)
                    for col, (lbl, val) in zip([c1,c2,c3,c4], [
                        ("Layout", agent.layout_score),
                        ("Typography", agent.typography_score),
                        ("Color", agent.color_score),
                        ("CTA", agent.cta_score),
                    ]):
                        col.metric(lbl, f"{val}/100")

                elif isinstance(agent, UXCritiqueResult):
                    st.markdown(f"**Cognitive Load:** `{agent.cognitive_load_level}`")
                    if agent.heuristic_violations:
                        st.markdown("**Heuristic Violations:**")
                        for v in agent.heuristic_violations:
                            st.markdown(f"- {v}")
                    if agent.friction_points:
                        st.markdown("**Friction Points:**")
                        for fp in agent.friction_points:
                            st.markdown(f"- {fp}")

                elif isinstance(agent, AccessibilityResult):
                    st.markdown(f"**WCAG Level:** `{agent.wcag_level}` &nbsp; **Compliance Score:** `{agent.compliance_score}/100`")
                    if agent.issues:
                        st.markdown("**WCAG Issues:**")
                        for iss in agent.issues:
                            color = {"fail": "🔴", "warning": "🟡", "pass": "🟢"}.get(iss.severity, "⚪")
                            st.markdown(f"{color} **{iss.wcag_criterion}** — {iss.region}: {iss.detail}")

                elif isinstance(agent, DesignSystemResult):
                    st.markdown(f"**Consistency Score:** `{agent.consistency_score}/100`")
                    if agent.flagged_outliers:
                        st.markdown("**Flagged Outliers:**")
                        for o in agent.flagged_outliers:
                            st.markdown(f"- ⚠️ {o}")
                    if agent.tokens:
                        st.markdown("**Design Tokens Detected:**")
                        token_data = [[t.token_type, t.value, "✅" if t.consistent else f"⚠️ {t.issue or ''}"] for t in agent.tokens]
                        st.table({"Type": [r[0] for r in token_data],
                                  "Value": [r[1] for r in token_data],
                                  "Status": [r[2] for r in token_data]})

                elif isinstance(agent, MarketResearchResult):
                    if agent.category_conventions:
                        st.markdown("**Category Conventions:**")
                        for c in agent.category_conventions:
                            st.markdown(f"- {c}")
                    if agent.differentiation_opportunities:
                        st.markdown("**Differentiation Opportunities:**")
                        for d in agent.differentiation_opportunities:
                            st.markdown(f"- 💡 {d}")

                elif isinstance(agent, CompetitorCompareResult):
                    if agent.gap_analysis:
                        st.markdown("**Gap Analysis:**")
                        for g in agent.gap_analysis:
                            st.markdown(f"- 📍 {g}")
                    if agent.best_practices_observed:
                        st.markdown("**Best Practices Observed:**")
                        for bp in agent.best_practices_observed:
                            st.markdown(f"- ✅ {bp}")

                # Findings
                if agent.findings:
                    st.markdown("**Findings:**")
                    for f in agent.findings:
                        sev_cls = f"severity-{f.severity}"
                        st.markdown(
                            f"""<div class="finding-row">
                                <span class="{sev_cls}">[{f.severity.upper()}]</span>
                                <b> {f.region}:</b> {f.text}<br/>
                                <small style="color:#6B7280">Evidence: {f.evidence}</small>
                            </div>""",
                            unsafe_allow_html=True,
                        )

                # Recommendations
                if agent.recommendations:
                    st.markdown("**Agent Recommendations:**")
                    for rec in agent.recommendations:
                        pc = {"critical": "#EF4444", "high": "#F97316", "medium": "#F59E0B", "low": "#10B981"}.get(rec.priority, "#6B7280")
                        ref_str = f" · <i>{rec.reference}</i>" if rec.reference else ""
                        st.markdown(
                            f"""<div class="rec-card">
                                <span style="color:{pc};font-weight:700">[{rec.priority.upper()}]</span>
                                <b> {rec.action}</b><br/>
                                <small style="color:#6B7280">{rec.rationale}{ref_str}</small>
                            </div>""",
                            unsafe_allow_html=True,
                        )


# ── Tab 3: Recommendations ────────────────────────────────────────────────────

with tab_recs:
    st.markdown("#### 🎯 Prioritized Improvement Plan")

    all_recs = list(report.top_recommendations)
    if not all_recs:
        for agent in report.all_agent_results():
            all_recs.extend(agent.recommendations)
        all_recs = sorted(
            all_recs,
            key=lambda r: ["critical", "high", "medium", "low"].index(r.priority) if r.priority in ["critical","high","medium","low"] else 4,
        )

    if not all_recs:
        st.info("No recommendations generated yet.")
    else:
        for i, rec in enumerate(all_recs, 1):
            pc = {"critical": "#EF4444", "high": "#F97316", "medium": "#F59E0B", "low": "#10B981"}.get(rec.priority, "#6B7280")
            ref_str = f"<br/><small style='color:#9CA3AF'>📎 Reference: {rec.reference}</small>" if rec.reference else ""
            st.markdown(
                f"""<div class="rec-card" style="border-left:4px solid {pc}">
                    <span style="color:{pc};font-size:0.75rem;font-weight:700">#{i} · {rec.priority.upper()}</span>
                    <br/><b style="font-size:0.95rem">{rec.action}</b>
                    <br/><small style="color:#6B7280">{rec.rationale}</small>
                    {ref_str}
                </div>""",
                unsafe_allow_html=True,
            )


# ── Tab 4: RAG Matches ────────────────────────────────────────────────────────

with tab_rag:
    st.markdown("#### 🔍 Reference Design Matches")
    matches = report.rag_matches
    if not matches:
        st.info("No RAG matches found. Initialize the reference index in the sidebar and re-run analysis.")
    else:
        for m in matches:
            sim_color = "#10B981" if m.similarity_score >= 0.7 else "#F59E0B" if m.similarity_score >= 0.5 else "#6B7280"
            url_str = f'<a href="{m.url}" target="_blank">🔗 View</a>' if m.url else ""
            st.markdown(
                f"""<div class="rag-card">
                    <b>{m.title}</b>
                    <span style="background:#EDE9FE;color:#5B21B6;padding:2px 8px;border-radius:99px;font-size:0.72rem;margin-left:8px">{m.category}</span>
                    <span style="color:{sim_color};font-weight:700;float:right">{m.similarity_score:.0%} match</span>
                    <br/><small style="color:#6B7280">{m.rationale}</small>
                    {"<br/>" + url_str if url_str else ""}
                </div>""",
                unsafe_allow_html=True,
            )


# ── Tab 5: Export ─────────────────────────────────────────────────────────────

with tab_export:
    st.markdown("#### 📄 Export PDF Report")
    st.markdown("""
    The exported PDF includes:
    - Overall score and executive summary
    - Agent score summary table
    - Prioritized recommendations
    - Per-agent findings tables
    - RAG reference design matches
    """)

    if st.button("📥 Generate PDF Report", type="primary"):
        with st.spinner("Generating PDF..."):
            try:
                pdf_bytes = generate_pdf_bytes(report)
                st.success("✅ PDF report ready!")
                st.download_button(
                    label="⬇️ Download Report",
                    data=pdf_bytes,
                    file_name="design_analysis_report.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            except Exception as e:
                st.error(f"PDF generation failed: {e}")
                st.exception(e)
