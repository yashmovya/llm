"""
app.py — MOVYA Attendance Intelligence — Streamlit UI
Run: streamlit run app.py
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timedelta

import plotly.graph_objects as go
import streamlit as st

from database import (
    DatabaseManager,
    get_attendance_analytics,
    get_user_statistics,
    test_connection,
)
from rag_engine import RAGEngine

# ── settings helpers ──────────────────────────────────────────────────────────

_SETTINGS_FILE = "settings.json"
_SETTINGS_DEFAULTS = {
    "show_context":    True,
    "use_memory":      True,
    "k_retrieve":      50,
    "k_rerank":        20,
    "use_reranker":    True,
    "max_context_len": 8000,
}


def _load_settings() -> dict:
    cfg = dict(_SETTINGS_DEFAULTS)
    try:
        if os.path.exists(_SETTINGS_FILE):
            with open(_SETTINGS_FILE, "r", encoding="utf-8") as f:
                cfg.update(json.load(f))
    except Exception:
        pass
    return cfg


# ── page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="MOVYA Attendance Intelligence",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 0.8rem;
    }
    .metric-card {
        background: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .stButton > button { width: 100%; }
</style>
""", unsafe_allow_html=True)

# ── session state init ────────────────────────────────────────────────────────

for _k, _v in {
    "messages":          [],
    "rag_engine":        None,
    "db_connected":      False,
    "last_settings_ts":  0.0,
}.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

# Auto-reload settings every 5 s
_now = time.time()
if _now - st.session_state.last_settings_ts > 5:
    st.session_state.app_settings    = _load_settings()
    st.session_state.last_settings_ts = _now
_cfg: dict = st.session_state.get("app_settings", _load_settings())

# ── sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## MOVYA Attendance AI")
    st.markdown("### 🎛️ System Controls")

    if st.button("🔌 Test Database Connection"):
        with st.spinner("Testing…"):
            if test_connection():
                st.success("✅ Database connected!")
                st.session_state.db_connected = True
            else:
                st.error("❌ Connection failed")
                st.session_state.db_connected = False

    st.markdown("### 🤖 RAG Engine")
    if os.path.exists("faiss_index.bin"):
        if st.session_state.rag_engine is None:
            if st.button("🚀 Initialize RAG Engine"):
                with st.spinner("Loading…"):
                    try:
                        st.session_state.rag_engine = RAGEngine()
                        st.success("✅ Engine ready!")
                        stats = st.session_state.rag_engine.get_statistics()
                        st.metric("Documents",     stats["total_documents"])
                        st.metric("Embedding dim", stats["embedding_dimension"])
                        st.metric("Reranking",     "On" if stats["reranking_enabled"] else "Off")
                    except Exception as exc:
                        st.error(f"Init failed: {exc}")
        else:
            st.success("✅ Engine ready")
            st.metric("Documents", st.session_state.rag_engine.get_statistics()["total_documents"])
            if st.button("🔄 Reload Engine"):
                st.session_state.rag_engine = None
                st.rerun()
    else:
        st.warning("⚠️ Index not found")
        st.info("Run `python ingest.py` first.")

    st.markdown("### ⚙️ Settings")
    show_context = st.checkbox("Show Retrieved Context",    value=bool(_cfg.get("show_context", True)))
    show_scores  = st.checkbox("Show Relevance Scores",     value=False)
    use_memory   = st.checkbox(
        "Enable Conversation Memory", value=bool(_cfg.get("use_memory", True)),
        help="Remembers context so 'Who is Abhi?' then 'What is his email?' just works."
    )

    st.markdown("#### 🔍 Retrieval")
    k_retrieve = st.slider("Docs to retrieve",      10, 100, int(_cfg.get("k_retrieve", 50)), 10)
    k_rerank   = st.slider("Docs after reranking",   5,  50, int(_cfg.get("k_rerank",   20)),  5)

    st.markdown("### 📊 Navigation")
    page = st.radio(
        "Page",
        ["💬 Chat Assistant", "📈 Analytics Dashboard", "ℹ️ System Info"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("**MOVYA Attendance LLM** · v2.0")


# ── Chat page ─────────────────────────────────────────────────────────────────

if page == "💬 Chat Assistant":
    st.markdown('<p class="main-header">💬 MOVYA Attendance Assistant</p>', unsafe_allow_html=True)

    col1, col2, col3, col4, col5 = st.columns(5)

    def _push_message(content: str) -> None:
        st.session_state.messages.append({"role": "user", "content": content})
        st.rerun()

    with col1:
        if st.button("📋 Today's Attendance"):
            _push_message("Show me today's attendance summary")
    with col2:
        if st.button("🏖️ Pending Leaves"):
            _push_message("What are all the pending leave requests?")
    with col3:
        if st.button("👥 Active Users"):
            _push_message("List all active users")
    with col4:
        if st.button("🧠 Clear Memory"):
            if st.session_state.rag_engine:
                st.session_state.rag_engine.clear_conversation_history()
                st.success("Memory cleared!")
                st.rerun()
    with col5:
        if st.button("🔄 Clear Chat"):
            st.session_state.messages = []
            if st.session_state.rag_engine:
                st.session_state.rag_engine.clear_conversation_history()
            st.rerun()

    st.markdown("---")

    # Chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and "context" in msg and show_context:
                with st.expander("🔍 Retrieved Context"):
                    for i, doc in enumerate(msg["context"], 1):
                        st.markdown(f"**{i}.** {doc}")

    # Chat input
    if prompt := st.chat_input("Ask about attendance, leaves, or users…"):
        with st.chat_message("user"):
            st.markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        if st.session_state.rag_engine:
            with st.chat_message("assistant"):
                with st.spinner("Thinking…"):
                    try:
                        response, context = st.session_state.rag_engine.query(
                            prompt,
                            k=k_retrieve,
                            rerank_k=k_rerank,
                            use_conversation_context=use_memory,
                        )
                        st.markdown(response)

                        if use_memory and st.session_state.rag_engine.context_entities:
                            with st.expander("🧠 Conversation Memory", expanded=False):
                                person = st.session_state.rag_engine.context_entities.get("last_mentioned_person")
                                if person:
                                    st.info(f"👤 Remembering: {person}")
                                st.caption(
                                    f"History: {len(st.session_state.rag_engine.conversation_history)} messages"
                                )

                        st.session_state.messages.append({
                            "role":    "assistant",
                            "content": response,
                            "context": context,
                        })

                        if show_context and context:
                            with st.expander("🔍 Retrieved Context"):
                                for i, doc in enumerate(context, 1):
                                    st.markdown(f"**{i}.** {doc}")

                    except Exception as exc:
                        err = f"❌ Error: {exc}"
                        st.error(err)
                        st.session_state.messages.append({"role": "assistant", "content": err})
        else:
            st.error("⚠️ RAG Engine not initialised — click **Initialize RAG Engine** in the sidebar.")


# ── Analytics page ────────────────────────────────────────────────────────────

elif page == "📈 Analytics Dashboard":
    st.markdown('<p class="main-header">📈 Analytics Dashboard</p>', unsafe_allow_html=True)

    if not st.session_state.db_connected:
        st.warning("⚠️ Database not connected. Test the connection from the sidebar first.")
        st.stop()

    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input("Start Date", datetime.now() - timedelta(days=30))
    with col2:
        end_date = st.date_input("End Date", datetime.now())

    if st.button("📊 Generate Analytics"):
        with st.spinner("Fetching analytics…"):
            try:
                analytics  = get_attendance_analytics(
                    datetime.combine(start_date, datetime.min.time()),
                    datetime.combine(end_date,   datetime.max.time()),
                )
                user_stats = get_user_statistics()

                st.markdown("### 📊 Key Metrics")
                cols = st.columns(3)
                with cols[0]:
                    st.metric("👥 Total Users", user_stats.get("total_users", 0))

                if analytics.get("attendance_by_status"):
                    st.markdown("### 📅 Attendance Distribution")
                    data = analytics["attendance_by_status"]
                    fig  = go.Figure(go.Pie(
                        labels=[d["_id"]    for d in data],
                        values=[d["count"]  for d in data],
                        hole=0.3,
                    ))
                    fig.update_layout(title="Attendance Status Distribution", height=400)
                    st.plotly_chart(fig, use_container_width=True)

                if analytics.get("leave_statistics"):
                    st.markdown("### 🏖️ Leave Statistics")
                    ldata = analytics["leave_statistics"]
                    fig   = go.Figure(go.Bar(
                        x=[d["_id"]["leaveType"] for d in ldata],
                        y=[d["count"]            for d in ldata],
                        text=[d["_id"]["status"] for d in ldata],
                        textposition="auto",
                    ))
                    fig.update_layout(
                        title="Leave Requests by Type and Status",
                        xaxis_title="Leave Type", yaxis_title="Count", height=400,
                    )
                    st.plotly_chart(fig, use_container_width=True)

                if user_stats.get("users_by_role"):
                    st.markdown("### 👤 Users by Role")
                    rdata = user_stats["users_by_role"]
                    fig   = go.Figure(go.Bar(
                        x=[d["_id"]   for d in rdata],
                        y=[d["count"] for d in rdata],
                        marker_color="lightblue",
                    ))
                    fig.update_layout(
                        title="User Distribution by Role",
                        xaxis_title="Role", yaxis_title="Count", height=400,
                    )
                    st.plotly_chart(fig, use_container_width=True)

            except Exception as exc:
                st.error(f"Error fetching analytics: {exc}")


# ── System Info page ──────────────────────────────────────────────────────────

elif page == "ℹ️ System Info":
    st.markdown('<p class="main-header">ℹ️ System Information</p>', unsafe_allow_html=True)

    st.markdown("### 🔧 Status")
    c1, c2, c3 = st.columns(3)
    with c1:
        if os.path.exists("faiss_index.bin"):
            st.success("✅ Index Available")
        else:
            st.error("❌ Index Missing")
    with c2:
        if st.session_state.db_connected:
            st.success("✅ Database Connected")
        else:
            st.warning("⚠️ Database Not Tested")
    with c3:
        if st.session_state.rag_engine:
            st.success("✅ RAG Engine Ready")
        else:
            st.warning("⚠️ RAG Engine Not Loaded")

    if os.path.exists("ingestion_stats.json"):
        st.markdown("### 📊 Ingestion Statistics")
        with open("ingestion_stats.json") as f:
            stats = json.load(f)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Document Counts")
            st.json({
                "Total":       stats.get("total_documents", 0),
                "Users":       stats.get("users",           0),
                "Attendances": stats.get("attendances",     0),
                "Leaves":      stats.get("leaves",          0),
            })
        with c2:
            st.markdown("#### Ingestion Details")
            st.json({
                "Timestamp":       stats.get("ingestion_timestamp", "N/A"),
                "Duration (s)":    stats.get("duration_seconds",    0),
                "Embedding Model": stats.get("model",               "N/A"),
                "Embedding Dim":   stats.get("embedding_dimension", 0),
            })

    st.markdown("### ⚙️ Stack")
    for k, v in {
        "Embedding Model": "sentence-transformers/all-MiniLM-L6-v2",
        "Reranker Model":  "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "LLM":             "llama3.2:1b (via Ollama)",
        "Vector Store":    "FAISS",
        "Database":        "MongoDB",
    }.items():
        st.markdown(f"**{k}:** {v}")

    st.markdown("### 🔧 Quick Actions")
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.success("Chat history cleared!")
    if st.button("🔄 Reload Application"):
        st.session_state.rag_engine  = None
        st.session_state.db_connected = False
        st.rerun()

    with st.expander("📖 Example Queries"):
        st.markdown("""
**Attendance**
- "Show me today's attendance"
- "Who was absent yesterday?"
- "How many hours did Yash work on 13/02/2026?"

**Leaves**
- "Show all pending leave requests"
- "How many sick leaves has Jane taken this month?"

**Users**
- "Show all active employees"
- "What is the role of John Doe?"

**Follow-up (memory)**
- "Who is Yash Parmar?"  →  "What's his email?"  →  "What's his designation?"
""")

    with st.expander("🛠️ Troubleshooting"):
        st.markdown("""
1. Check `.env` has a valid `MONGO_URI`
2. Test database connection from the sidebar
3. Run `python ingest.py` to create `faiss_index.bin`
4. Ensure Ollama is running: `ollama serve`
5. Pull the model if needed: `ollama pull llama3.2:1b`
""")
