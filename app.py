import io
import os
import markdown
import streamlit as st
from dotenv import load_dotenv
from xhtml2pdf import pisa

load_dotenv()

from workflow import research_graph

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="AI Research Workflow",
    page_icon="🔬",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------

st.markdown(
    """
    <style>
    .step-box {
        padding: 10px 16px;
        border-radius: 8px;
        margin-bottom: 8px;
        font-weight: 500;
        font-size: 15px;
    }
    .step-pending  { background:#f0f0f0; color:#888; }
    .step-active   { background:#fff3cd; color:#856404; border-left: 4px solid #ffc107; }
    .step-done     { background:#d4edda; color:#155724; border-left: 4px solid #28a745; }
    .report-container { background:#fafafa; border-radius:10px; padding:24px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

STEPS = [
    ("planner",    "1. Planner",    "Creates a structured research plan"),
    ("researcher", "2. Researcher", "Searches the web for relevant information"),
    ("analyzer",   "3. Analyzer",   "Extracts key facts and insights"),
    ("editor",     "4. Editor",     "Writes the comprehensive report"),
    ("reviewer",   "5. Reviewer",   "Reviews and approves the final report"),
]

NODE_ORDER = [s[0] for s in STEPS]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def render_steps(current_node: str, completed: set):
    cols = st.columns(len(STEPS))
    for col, (node_id, label, desc) in zip(cols, STEPS):
        if node_id in completed:
            css = "step-done"
            icon = "✅"
        elif node_id == current_node:
            css = "step-active"
            icon = "⏳"
        else:
            css = "step-pending"
            icon = "○"
        col.markdown(
            f'<div class="step-box {css}">{icon} <b>{label}</b><br>'
            f'<small>{desc}</small></div>',
            unsafe_allow_html=True,
        )


def markdown_to_pdf(md_text: str) -> bytes:
    html_body = markdown.markdown(md_text, extensions=["tables", "fenced_code"])
    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  body {{ font-family: Arial, sans-serif; font-size: 12px; margin: 40px; color: #222; }}
  h1 {{ font-size: 22px; color: #1a1a2e; border-bottom: 2px solid #1a1a2e; padding-bottom: 6px; }}
  h2 {{ font-size: 17px; color: #16213e; margin-top: 24px; border-bottom: 1px solid #ccc; }}
  h3 {{ font-size: 14px; color: #0f3460; }}
  p  {{ line-height: 1.6; }}
  ul, ol {{ padding-left: 20px; }}
  li {{ margin-bottom: 4px; }}
  code {{ background:#f4f4f4; padding:2px 5px; border-radius:3px; font-size:11px; }}
  a  {{ color:#0066cc; }}
  table {{ border-collapse: collapse; width: 100%; }}
  th, td {{ border: 1px solid #ccc; padding: 6px 10px; text-align: left; }}
  th {{ background:#f0f0f0; font-weight:bold; }}
</style>
</head>
<body>{html_body}</body>
</html>"""
    pdf_buffer = io.BytesIO()
    pisa.CreatePDF(io.StringIO(html), dest=pdf_buffer)
    return pdf_buffer.getvalue()


# ---------------------------------------------------------------------------
# Session state init
# ---------------------------------------------------------------------------

if "report" not in st.session_state:
    st.session_state.report = None
if "running" not in st.session_state:
    st.session_state.running = False

# ---------------------------------------------------------------------------
# UI Layout
# ---------------------------------------------------------------------------

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/color/96/artificial-intelligence.png", width=72)
    st.title("AI Research Workflow")
    st.caption("Powered by Google Gemini + Tavily")
    st.divider()
    st.subheader("Configuration")
    google_key = st.text_input("Google API Key", value=os.getenv("GOOGLE_API_KEY", ""), type="password")
    tavily_key = st.text_input("Tavily API Key", value=os.getenv("TAVILY_API_KEY", ""), type="password")
    if google_key:
        os.environ["GOOGLE_API_KEY"] = google_key
    if tavily_key:
        os.environ["TAVILY_API_KEY"] = tavily_key
    st.divider()
    st.caption("Max reviewer revision cycles: **3**")
    st.caption("LLM: **Gemini 2.5 Flash**")
    st.caption("Search: **Tavily**")

# Main
st.title("AI Research Workflow")
st.markdown(
    "Enter a research topic below. The AI pipeline will **plan → research → analyze → write → review** "
    "and produce a structured report."
)
st.divider()

topic = st.text_input(
    "Research Topic",
    placeholder="e.g. The impact of artificial intelligence on healthcare",
    disabled=st.session_state.running,
)

start_btn = st.button(
    "Start Research",
    type="primary",
    disabled=st.session_state.running or not topic.strip(),
)

# ---------------------------------------------------------------------------
# Run workflow
# ---------------------------------------------------------------------------

if start_btn and topic.strip():
    st.session_state.running = True
    st.session_state.report = None

    st.divider()
    st.subheader("Pipeline Progress")
    progress_placeholder = st.empty()

    # Intermediate output containers
    plan_expander = st.expander("Research Plan", expanded=False)
    findings_expander = st.expander("Web Research Findings", expanded=False)
    analysis_expander = st.expander("Analysis", expanded=False)
    review_expander = st.expander("Reviewer Feedback", expanded=False)

    completed_nodes: set = set()
    current_node = ""
    final_state = {}

    initial_state = {
        "topic": topic.strip(),
        "plan": "",
        "research_findings": "",
        "analysis": "",
        "report": "",
        "review_feedback": "",
        "revision_count": 0,
        "approved": False,
        "status": "",
    }

    try:
        for chunk in research_graph.stream(initial_state, stream_mode="updates"):
            for node_name, node_state in chunk.items():
                current_node = node_name
                final_state.update(node_state)

                with progress_placeholder.container():
                    render_steps(current_node, completed_nodes)

                # Show intermediate outputs as nodes complete
                if node_name == "planner" and node_state.get("plan"):
                    with plan_expander:
                        st.markdown(node_state["plan"])

                elif node_name == "researcher" and node_state.get("research_findings"):
                    with findings_expander:
                        st.markdown(node_state["research_findings"])

                elif node_name == "analyzer" and node_state.get("analysis"):
                    with analysis_expander:
                        st.markdown(node_state["analysis"])

                elif node_name == "reviewer":
                    rev_count = final_state.get("revision_count", 0)
                    feedback = node_state.get("review_feedback", "")
                    approved = node_state.get("approved", False)
                    with review_expander:
                        if approved:
                            st.success(f"Report approved after {rev_count} revision(s).")
                        else:
                            st.warning(f"Revision {rev_count} requested.")
                            if feedback:
                                st.markdown(feedback)

                completed_nodes.add(node_name)

        # Final progress render (all done)
        with progress_placeholder.container():
            render_steps("", completed_nodes)

        st.session_state.report = final_state.get("report", "")

    except Exception as e:
        st.error(f"Workflow error: {e}")
    finally:
        st.session_state.running = False

# ---------------------------------------------------------------------------
# Display final report
# ---------------------------------------------------------------------------

if st.session_state.report:
    st.divider()
    st.subheader("Final Research Report")

    with st.container():
        st.markdown(
            '<div class="report-container">',
            unsafe_allow_html=True,
        )
        st.markdown(st.session_state.report)
        st.markdown("</div>", unsafe_allow_html=True)

    st.divider()
    col1, col2 = st.columns([1, 3])
    with col1:
        try:
            pdf_bytes = markdown_to_pdf(st.session_state.report)
            safe_topic = topic.strip().replace(" ", "_")[:40] if topic else "report"
            st.download_button(
                label="Download as PDF",
                data=pdf_bytes,
                file_name=f"{safe_topic}_research_report.pdf",
                mime="application/pdf",
                type="primary",
            )
        except Exception as e:
            st.error(f"PDF generation failed: {e}")
