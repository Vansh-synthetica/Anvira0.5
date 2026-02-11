# app.py — Fixed: removed experimental_rerun usage, robust Streamlit chat UI
import os
import time
import html
from typing import Any, Dict, Optional

import streamlit as st

# Try to import pipeline; keep error message for display if import fails
try:
    import pipeline
    _PIPELINE_IMPORT_ERROR = None
except Exception as e:
    pipeline = None
    _PIPELINE_IMPORT_ERROR = str(e)

BASE_DIR = os.path.dirname(__file__)
LOG_DIR = os.path.join(BASE_DIR, "logs")
LOG_FILE = os.path.join(LOG_DIR, "logs.csv")
os.makedirs(LOG_DIR, exist_ok=True)

# Session state initialization
if "conversation" not in st.session_state:
    st.session_state.conversation = []  # list of {"role","text","meta"}
if "input_text" not in st.session_state:
    st.session_state.input_text = ""
if "debug" not in st.session_state:
    st.session_state.debug = False
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "show_raw" not in st.session_state:
    st.session_state.show_raw = False

APP_TITLE = "Anvira — Adaptive Modular Assistant"
WARNING_TEXT = (
    "This is an experimental build. Responses may be incorrect or unsafe. Use with caution."
)

st.set_page_config(page_title=APP_TITLE, layout="wide")

# Minimal chat styling
st.markdown(
    """
    <style>
      .user-bubble { background: linear-gradient(135deg,#2d2b64,#4A00E0); color: white; padding:12px; border-radius:12px; margin:8px 0; max-width:78%; }
      .assistant-bubble { background: #f7f7f8; color: #111; padding:12px; border-radius:12px; margin:8px 0; max-width:78%; }
      .meta { font-size:12px; color:#666; margin-top:6px; }
      .module-tag { display:inline-block; padding:4px 8px; border-radius:8px; color:white; font-size:12px; margin-right:6px; }
    </style>
    """,
    unsafe_allow_html=True,
)

MODULE_COLORS = {
    "general": "#6C5CE7",
    "education": "#00B894",
    "finance": "#0984E3",
    "science": "#FD79A8",
    "medicine": "#E17055",
    "maths": "#6D214F",
    "law": "#2D3436",
    "conversation": "#00CEC9",
    "fallback": "#B2BEC3"
}

# Header + new chat button
col1, col2 = st.columns([4, 1])
with col1:
    st.title(APP_TITLE)
    st.markdown(f"**{WARNING_TEXT}**")
with col2:
    if st.button("New chat"):
        st.session_state.conversation = []
        st.session_state.last_result = None

# Sidebar controls
st.sidebar.title("Controls")
st.session_state.debug = st.sidebar.checkbox("Debug mode", value=st.session_state.debug)
st.session_state.show_raw = st.sidebar.checkbox("Show raw outputs", value=st.session_state.show_raw)
st.sidebar.markdown("---")
st.sidebar.subheader("Last result")
if st.session_state.last_result:
    lr = st.session_state.last_result
    st.sidebar.markdown(f"**Safety:** {lr.get('safety_status','')}")
    st.sidebar.markdown(f"**Modules:** {', '.join(lr.get('modules',[]))}")
    st.sidebar.markdown(f"**Routing:** {lr.get('routing_mode','')}")
    st.sidebar.markdown(f"**Time:** {lr.get('processing_time','')}s")
else:
    st.sidebar.write("_No queries yet_")
st.sidebar.markdown("---")
if st.sidebar.button("Clear chat"):
    st.session_state.conversation = []
if st.sidebar.button("Download logs"):
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, "rb") as f:
            st.sidebar.download_button("Download logs.csv", f.read(), file_name="logs.csv")
    else:
        st.sidebar.warning("No logs found")

# Layout: left chat, right quick prompts
left_col, right_col = st.columns([3, 1])

with left_col:
    st.subheader("Conversation")
    # Render conversation
    for msg in st.session_state.conversation:
        if msg["role"] == "user":
            st.markdown(
                f'<div style="display:flex; justify-content:flex-end;"><div class="user-bubble">{html.escape(msg["text"])}</div></div>',
                unsafe_allow_html=True,
            )
        else:
            meta = msg.get("meta", {})
            tags_html = ""
            for i, m in enumerate(meta.get("modules", []) or []):
                color = MODULE_COLORS.get(m, "#222")
                confs = meta.get("confidences", [])
                conf = confs[i] if i < len(confs) else None
                tag_label = f"{m}{(' ' + str(conf)) if conf is not None else ''}"
                tags_html += f'<span class="module-tag" style="background:{color}">{tag_label}</span>'
            bubble_html = f'<div class="assistant-bubble"><div>{html.escape(msg["text"])}</div>'
            if tags_html:
                bubble_html += f'<div style="margin-top:6px">{tags_html}</div>'
            if st.session_state.debug and meta:
                bubble_html += f'<div class="meta"><pre>{html.escape(str(meta))}</pre></div>'
            bubble_html += "</div>"
            st.markdown(bubble_html, unsafe_allow_html=True)

    # Input form
    with st.form(key="input_form"):
        user_input = st.text_area("You:", value=st.session_state.input_text, key="input_area", height=100)
        submit = st.form_submit_button("Send")

    if submit:
        text = (user_input or "").strip()
        if not text:
            st.warning("Please type a message.")
        else:
            # append user message locally
            st.session_state.conversation.append({"role": "user", "text": text, "meta": {}})
            # reset input field value in session_state
            st.session_state.input_text = ""

            # run pipeline (blocking)
            with st.spinner("Anvira is thinking..."):
                try:
                    if pipeline is None:
                        raise RuntimeError(f"pipeline module not available: {_PIPELINE_IMPORT_ERROR}")
                    result = pipeline.AMA_pipeline(text, conversation_history=st.session_state.conversation)
                    st.session_state.last_result = result

                    # display module-wise responses
                    responses = result.get("responses", {}) or {}
                    modules = result.get("modules", [])
                    confs = result.get("confidence", result.get("confidences", []))

                    for i, m in enumerate(modules):
                        r = responses.get(m) or responses.get(m.lower()) or {}
                        text_out = r.get("text") if isinstance(r, dict) else str(r)
                        meta = {
                            "modules": modules,
                            "confidences": confs,
                            "routing_mode": result.get("routing_mode"),
                            "entities": result.get("entities_detected", []),
                            "safety_status": result.get("safety_status", "")
                        }
                        # append assistant message
                        st.session_state.conversation.append({"role": "assistant", "text": f"({m}) {text_out}", "meta": meta})

                        # show raw chunk if requested
                        if st.session_state.show_raw and isinstance(r, dict):
                            st.code(r.get("raw", "")[:5000])

                    # If no modules/responses, add a fallback assistant message
                    if not modules:
                        st.session_state.conversation.append({"role": "assistant", "text": "I couldn't find a suitable module. Here's a general response.", "meta": {}})

                except Exception as e:
                    # Show the error in UI and append assistant error bubble
                    st.error(f"Pipeline error: {e}")
                    st.session_state.conversation.append({"role": "assistant", "text": f"Error: {e}", "meta": {}})

    # No experimental_rerun — Streamlit will re-run on the next interaction automatically.

with right_col:
    st.markdown("### Quick prompts")
    if st.button("Explain: Photosynthesis"):
        st.session_state.input_text = "Explain photosynthesis in simple terms."
    if st.button("Math: Solve"):
        st.session_state.input_text = "Solve 2x + 5 = 17 step by step."
    if st.button("Finance: Invest"):
        st.session_state.input_text = "How to think about investing in index funds vs crypto?"

st.markdown("---")
st.markdown("Built by Vansh Bukkarwal — LocalHouseLLM (Anvira v0.5).")
