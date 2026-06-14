"""
Integration guide — how to wire the interrupt/command pattern into graph.py and app.py.
Copy the relevant sections into your existing files.
"""

# ===========================================================================
# graph.py  — add the two new nodes and edges
# ===========================================================================

GRAPH_PY_ADDITION = """
# In your existing StateGraph setup, add after the coordinator node:

from agents import (
    recommendations_interrupt_node,
    run_recommendations_image_node,
    ReviewCommand,
)
from langgraph.types import Command

# ── New nodes ───────────────────────────────────────────────────────────────
graph.add_node("human_review", recommendations_interrupt_node)
graph.add_node("image_gen",    run_recommendations_image_node)

# ── New edges ───────────────────────────────────────────────────────────────
graph.add_edge("coordinator", "human_review")   # was: coordinator → END
graph.add_edge("human_review", "image_gen")
graph.add_edge("image_gen",    END)

# The graph must be compiled with a checkpointer so interrupt state is
# persisted between the pause and the resume call.
from langgraph.checkpoint.memory import MemorySaver
checkpointer = MemorySaver()
compiled_graph = graph.compile(checkpointer=checkpointer)
"""

# ===========================================================================
# app.py  — Streamlit UI for the interrupt / review / resume flow
# ===========================================================================

APP_PY_ADDITION = """
import streamlit as st
from langgraph.types import Command
from agents import ReviewCommand

# ── Session state init (call once at top of app) ────────────────────────────
if "thread_id" not in st.session_state:
    st.session_state.thread_id = None
if "interrupted" not in st.session_state:
    st.session_state.interrupted = False
if "pending_recs" not in st.session_state:
    st.session_state.pending_recs = []
if "graph_result" not in st.session_state:
    st.session_state.graph_result = None


# ── Step 1: Run the pipeline until interrupt ─────────────────────────────────
def run_pipeline_until_interrupt(images, category, context):
    import uuid
    thread_id = str(uuid.uuid4())
    st.session_state.thread_id = thread_id
    thread_config = {"configurable": {"thread_id": thread_id}}

    result = None
    for event in compiled_graph.stream(
        {
            "images": images,
            "category": category,
            "context": context,
        },
        config=thread_config,
        stream_mode="updates",
    ):
        # LangGraph emits {"__interrupt__": [...]} when NodeInterrupt fires
        if "__interrupt__" in event:
            interrupt_payload = event["__interrupt__"][0].value
            st.session_state.interrupted   = True
            st.session_state.pending_recs  = interrupt_payload.get("top_recommendations", [])
            return None   # paused — wait for human input

        result = event   # keep last event for final state
    return result


# ── Step 2: Render the review UI (shown only while interrupted) ──────────────
def render_review_ui():
    st.subheader("📋 Review Recommendations")
    st.info(
        "The analysis is paused. Review, edit, or reject each recommendation "
        "before the system generates the visual summary card."
    )

    recs = st.session_state.pending_recs
    edited_recs = []

    for i, rec in enumerate(recs):
        with st.expander(
            f"#{i+1}  [{rec.get('priority','?').upper()}]  {rec.get('action','')[:60]}",
            expanded=True,
        ):
            priority = st.selectbox(
                "Priority", ["critical", "high", "medium", "low"],
                index=["critical","high","medium","low"].index(rec.get("priority","medium")),
                key=f"priority_{i}",
            )
            action = st.text_input("Action", value=rec.get("action", ""), key=f"action_{i}")
            rationale = st.text_area("Rationale", value=rec.get("rationale",""), key=f"rat_{i}", height=80)
            reference = st.text_input("Reference (optional)", value=rec.get("reference",""), key=f"ref_{i}")
            edited_recs.append({
                "priority": priority,
                "action": action,
                "rationale": rationale,
                "reference": reference,
            })

    notes = st.text_area("Reviewer notes (optional)", key="review_notes")

    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("✅ Approve as-is", use_container_width=True):
            _resume_graph(ReviewCommand(action="approve", notes=notes))
    with col2:
        if st.button("✏️ Apply edits & continue", use_container_width=True):
            _resume_graph(ReviewCommand(action="edit", edited_recommendations=edited_recs, notes=notes))
    with col3:
        if st.button("🚫 Reject — skip image", use_container_width=True, type="secondary"):
            _resume_graph(ReviewCommand(action="reject", notes=notes))


# ── Step 3: Resume the graph with the human's decision ───────────────────────
def _resume_graph(review_command: ReviewCommand):
    thread_config = {"configurable": {"thread_id": st.session_state.thread_id}}
    final_state = compiled_graph.invoke(
        Command(resume=review_command),
        config=thread_config,
    )
    st.session_state.interrupted  = False
    st.session_state.pending_recs = []
    st.session_state.graph_result = final_state
    st.rerun()


# ── Step 4: Show the generated image (after resume completes) ────────────────
def render_image_result():
    result = st.session_state.graph_result
    if not result:
        return
    img_path = result.get("recommendations_image_path")
    if img_path:
        st.subheader("🖼️ Recommendations Card")
        st.image(img_path, use_column_width=True)
        with open(img_path, "rb") as fh:
            st.download_button(
                "⬇️ Download PNG",
                data=fh,
                file_name="recommendations_card.png",
                mime="image/png",
            )
    else:
        st.info("No image generated (recommendations were rejected or none were approved).")


# ── Main UI flow ─────────────────────────────────────────────────────────────
# In your existing button handler, replace the pipeline call with:
#
#   if st.button("Run Analysis"):
#       run_pipeline_until_interrupt(images, category, context)
#       st.rerun()
#
# Then in the main layout:
#
#   if st.session_state.interrupted:
#       render_review_ui()
#   elif st.session_state.graph_result:
#       render_image_result()
#       # ... rest of results tabs
"""
