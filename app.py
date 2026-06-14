"""Product UX/UI Design Analysis  — Streamlit App."""

from __future__ import annotations
import os
import sys
import io
import time
from typing import List, Optional, Dict

import base64
import json
import textwrap
import urllib.request

import streamlit as st
from PIL import Image, ImageDraw, ImageFont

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
    page_title="UX UI DesignIQ",
    page_icon="🎨",
    layout="wide",
    #initial_sidebar_state="expanded",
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
    .main-header h1 { margin: 0; font-size: 3.0rem; font-weight: 700; }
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
        "implemented_image": None,   # PIL Image with recommendations applied
        "implementing": False,
        "report_html": None,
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
  <h1>🎨 UX UI DesignIQ <span class="badge badge-blue">LangGraph</span>
    <span class="badge badge-green">RAG</span>
    <span class="badge badge-purple">Multimodal AI</span>
  </h1>
  <p>Upload design screenshots · Run 7 specialized AI agents · Get prioritized recommendations · Export PDF</p>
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

    # ── helpers ────────────────────────────────────────────────────────────────

    def _pil_to_png_bytes(img: Image.Image) -> bytes:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    def _pil_to_b64(img: Image.Image) -> str:
        return base64.b64encode(_pil_to_png_bytes(img)).decode()

    def _build_rec_text(report: "FinalReport") -> str:
        recs = list(report.top_recommendations)
        if not recs:
            for agent in report.all_agent_results():
                recs.extend(agent.recommendations)
            recs = sorted(recs, key=lambda r: ["critical","high","medium","low"].index(r.priority)
                          if r.priority in ["critical","high","medium","low"] else 4)
        lines = []
        for i, r in enumerate(recs[:8], 1):
            lines.append(f"{i}. [{r.priority.upper()}] {r.action} — {r.rationale}")
        return "\n".join(lines)

    def _call_openrouter_vision(b64_image: str, prompt: str) -> str:
        """Call OpenRouter vision model and return text response."""
        from config import config as cfg
        payload = {
            "model": cfg.OPENROUTER_MODEL,
            "max_tokens": 1500,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/png;base64,{b64_image}"}},
                    {"type": "text", "text": prompt},
                ],
            }],
        }
        req = urllib.request.Request(
            f"{cfg.OPENROUTER_BASE_URL}/chat/completions",
            data=json.dumps(payload).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {cfg.OPENROUTER_API_KEY}",
                "HTTP-Referer": "https://design-suite.local",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read())
        return data["choices"][0]["message"]["content"]

    def _annotate_image(base_img: Image.Image, annotation_text: str) -> Image.Image:
        """
        Overlay recommendation annotations on the image.
        Draws a semi-transparent sidebar panel listing the AI suggestions.
        """
        W, H = base_img.size
        panel_w = min(420, W // 2)
        out_w = W + panel_w
        canvas = Image.new("RGB", (out_w, H), "#0F172A")
        canvas.paste(base_img, (0, 0))

        draw = ImageDraw.Draw(canvas)

        # Panel background
        draw.rectangle([W, 0, out_w, H], fill="#1E293B")
        # Thin accent line
        draw.rectangle([W, 0, W + 3, H], fill="#6366F1")

        # Try to load a font; fall back to default
        try:
            title_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 25)
            body_font  = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
            small_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 11)
        except Exception:
            title_font = body_font = small_font = ImageFont.load_default()

        x0, y = W + 14, 18
        draw.text((x0, y), "✦ Recommendations", font=title_font, fill="#A5B4FC")
        y += 28
        draw.line([x0, y, out_w - 10, y], fill="#334155", width=1)
        y += 10

        priority_colors = {
            "CRITICAL": "#F87171",
            "HIGH":     "#FB923C",
            "MEDIUM":   "#FBBF24",
            "LOW":      "#34D399",
        }

        for line in annotation_text.split("\n"):
            if not line.strip():
                y += 6
                continue
            if y > H - 30:
                break

            # Detect priority badge
            badge_color = "#94A3B8"
            for prio, col in priority_colors.items():
                if f"[{prio}]" in line:
                    badge_color = col
                    break

            # Number prefix
            num_part = ""
            rest = line
            if line and line[0].isdigit():
                dot = line.find(".")
                if dot != -1:
                    num_part = line[:dot+1]
                    rest = line[dot+1:].strip()

            if num_part:
                draw.text((x0, y), num_part, font=body_font, fill="#64748B")

            # Wrap text
            max_chars = max(10, (panel_w - 28) // 7)
            wrapped = textwrap.wrap(rest, width=max_chars)
            for j, wline in enumerate(wrapped):
                color = badge_color if j == 0 else "#CBD5E1"
                draw.text((x0 + (18 if num_part else 0), y), wline, font=(body_font if j == 0 else small_font), fill=color)
                y += 16
            y += 4

        # Footer
        draw.text((x0, H - 22), "AI Design Analysis Suite", font=small_font, fill="#475569")

        return canvas

    def _implement_recommendations():
        """Main handler: call vision AI, then annotate image."""
        imgs = st.session_state.get("images", [])
        if not imgs:
            st.warning("No uploaded images found.")
            return

        rpt = st.session_state.get("report")
        rec_text = _build_rec_text(rpt) if rpt else "Improve visual hierarchy, contrast, and spacing."

        base_img = imgs[0]
        b64 = _pil_to_b64(base_img)

        prompt = f"""You are an expert UI/UX designer.
The following design has been analysed and these improvements were recommended:

{rec_text}

Look at the uploaded image. For each recommendation, describe in ONE short sentence exactly WHERE on the screen the change should go and WHAT visual change it represents (e.g. "Increase contrast on the top-left nav text from grey to white").
Return a numbered list only — no preamble."""

        try:
            ai_notes = _call_openrouter_vision(b64, prompt)
        except Exception as e:
            ai_notes = rec_text  # fall back to raw recs if API unavailable
            st.caption(f"Vision API unavailable ({e}); using raw recommendations.")

        annotated = _annotate_image(base_img, ai_notes)
        st.session_state["implemented_image"] = annotated

    # ── Build inline HTML report ────────────────────────────────────────────

    def _build_html_report(rpt: "FinalReport") -> str:
        agents = rpt.all_agent_results()
        score_color = lambda s: "#10B981" if s>=80 else "#F59E0B" if s>=60 else "#EF4444"
        prio_color  = lambda p: {"critical":"#EF4444","high":"#F97316","medium":"#F59E0B","low":"#10B981"}.get(p,"#6B7280")

        score_blocks = "".join(
            f'<div class="sc"><span style="color:{score_color(s)};font-size:2rem;font-weight:800">{s}</span>'
            f'<br/><small>{lbl}</small></div>'
            for lbl, s in [
                ("Overall", rpt.overall_score),
                ("Visual", rpt.visual_analysis.score if rpt.visual_analysis else 0),
                ("UX", rpt.ux_critique.score if rpt.ux_critique else 0),
                ("Access.", rpt.accessibility.score if rpt.accessibility else 0),
                ("Design Sys.", rpt.design_system.score if rpt.design_system else 0),
                ("Market", rpt.market_research.score if rpt.market_research else 0),
                ("Competitor", rpt.competitor_compare.score if rpt.competitor_compare else 0),
            ]
        )

        recs = list(rpt.top_recommendations)
        if not recs:
            for ag in agents:
                recs.extend(ag.recommendations)
            recs = sorted(recs, key=lambda r: ["critical","high","medium","low"].index(r.priority)
                          if r.priority in ["critical","high","medium","low"] else 4)

        rec_html = "".join(
            f'<div style="border-left:4px solid {prio_color(r.priority)};padding:6px 12px;margin-bottom:6px;background:#F9FAFB;border-radius:4px">'
            f'<b style="color:{prio_color(r.priority)}">[{r.priority.upper()}]</b> {r.action}'
            f'<br/><small style="color:#6B7280">{r.rationale}</small></div>'
            for r in recs[:10]
        )

        findings_html = ""
        for ag in agents:
            for f in ag.findings[:3]:
                fc = {"critical":"#EF4444","high":"#F97316","medium":"#F59E0B","low":"#10B981","info":"#3B82F6"}.get(f.severity,"#6B7280")
                findings_html += (
                    f'<div style="padding:5px 10px;margin-bottom:4px;border:1px solid #E5E7EB;border-radius:4px;font-size:0.82rem">'
                    f'<b style="color:{fc}">[{f.severity.upper()}]</b> <b>{f.region}</b> · <i>{ag.agent_name}</i><br/>{f.text}</div>'
                )

        html = f"""<!DOCTYPE html><html>
<head><meta charset="utf-8"/><title>Design Analysis Report</title>
<style>
  body{{font-family:system-ui,sans-serif;margin:0;padding:20px 32px;color:#111827;background:#fff}}
  h1{{font-size:1.5rem;color:#1E40AF}}
  h2{{font-size:1.05rem;color:#374151;border-bottom:1px solid #E5E7EB;padding-bottom:4px;margin-top:24px}}
  .scores{{display:flex;gap:12px;flex-wrap:wrap;margin:16px 0}}
  .sc{{text-align:center;padding:12px 18px;border:1px solid #E5E7EB;border-radius:8px;min-width:80px}}
  .exec{{background:#EFF6FF;border-left:4px solid #3B82F6;padding:12px 16px;border-radius:6px;margin:12px 0;font-size:0.9rem}}
</style>
</head>
<body>
<h1>🎨 AI Design Analysis Report</h1>
<div class="exec">{rpt.executive_summary}</div>
<h2>Score Breakdown</h2>
<div class="scores">{score_blocks}</div>
<h2>Top Recommendations</h2>
{rec_html}
<h2>Key Findings</h2>
{findings_html}
<p style="color:#9CA3AF;font-size:0.75rem;margin-top:32px">Generated by Multimodal AI Design Analysis Suite</p>
</body></html>"""
        return html

    # ── UI layout ───────────────────────────────────────────────────────────

    st.markdown("#### 🛠️ Actions")

    col_a, col_b, col_c = st.columns(3)

    # ── Button 1: Implement Recommendations ──────────────────────────────────
    with col_a:
        impl_btn = st.button(
            "✨ Implement Recommendations",
            use_container_width=True,
            type="primary",
            help="Apply AI-powered recommendation annotations onto the first uploaded screenshot",
        )

    # ── Button 2: Download Latest Screenshot ─────────────────────────────────
    with col_b:
        imgs_available = bool(st.session_state.get("images"))
        impl_img = st.session_state.get("implemented_image")
        dl_img   = impl_img if impl_img is not None else (st.session_state["images"][0] if imgs_available else None)
        dl_label = "⬇️ Download Annotated" if impl_img is not None else "⬇️ Download Screenshot"
        if dl_img is not None:
            st.download_button(
                label=dl_label,
                data=_pil_to_png_bytes(dl_img),
                file_name="design_screenshot_annotated.png" if impl_img else "design_screenshot.png",
                mime="image/png",
                use_container_width=True,
                help="Download the latest screenshot (annotated if recommendations have been applied)",
            )
        else:
            st.button("⬇️ Download Screenshot", disabled=True, use_container_width=True)

    # ── Button 3: View Report ─────────────────────────────────────────────────
    with col_c:
        view_report_btn = st.button(
            "👁️ View Report",
            use_container_width=True,
            help="Preview the full analysis report inline before exporting",
        )

    st.markdown("---")

    # ── Handle Implement Recommendations ─────────────────────────────────────
    if impl_btn:
        if not st.session_state.get("images"):
            st.error("Please upload at least one screenshot first.")
        else:
            with st.spinner("🤖 Analysing recommendations and annotating screenshot…"):
                _implement_recommendations()
            st.success("✅ Recommendations applied to screenshot!")

    if st.session_state.get("implemented_image") is not None:
        st.markdown("##### 🖼️ Annotated Design Preview")
        st.image(
            st.session_state["implemented_image"],
            caption="Screenshot with AI Recommendation Annotations",
            use_container_width=True,
        )
        st.caption("👆 This image has been annotated with prioritised recommendations from the analysis. Use the **Download Annotated** button above to save it.")

    # ── Handle View Report ────────────────────────────────────────────────────
    if view_report_btn:
        st.session_state["report_html"] = _build_html_report(report)

    if st.session_state.get("report_html"):
        st.markdown("##### 📋 Inline Report Preview")
        st.components.v1.html(st.session_state["report_html"], height=600, scrolling=True)
        st.download_button(
            label="⬇️ Save Report as HTML",
            data=st.session_state["report_html"].encode(),
            file_name="design_analysis_report.html",
            mime="text/html",
            use_container_width=False,
        )
        st.markdown("---")

    # ── PDF Export ────────────────────────────────────────────────────────────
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
                    label="⬇️ Download PDF Report",
                    data=pdf_bytes,
                    file_name="design_analysis_report.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            except Exception as e:
                st.error(f"PDF generation failed: {e}")
                st.exception(e)