"""
settings.py — MOVYA Settings & Control Panel
Run: streamlit run settings.py --server.port 8502
"""

from __future__ import annotations

import json
import os
import traceback

import streamlit as st

st.set_page_config(
    page_title="MOVYA Settings",
    page_icon="⚙️",
    layout="centered",
    initial_sidebar_state="collapsed",
)

_SETTINGS_FILE = "settings.json"

_DEFAULTS: dict = {
    "show_context":    True,
    "use_memory":      True,
    "k_retrieve":      50,
    "k_rerank":        20,
    "use_reranker":    True,
    "max_context_len": 8000,
    "llm_model":       "llama3.2:1b",
    "temperature":     0.0,
    "num_predict":     500,
    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
    "reranker_model":  "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "batch_size":      32,
}


def _load() -> dict:
    cfg = dict(_DEFAULTS)
    try:
        if os.path.exists(_SETTINGS_FILE):
            with open(_SETTINGS_FILE, "r", encoding="utf-8") as f:
                cfg.update(json.load(f))
    except Exception:
        pass
    return cfg


def _save(d: dict) -> None:
    with open(_SETTINGS_FILE, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=2)


def _index_ok()  -> bool:  return os.path.exists("faiss_index.bin") and os.path.exists("metadata.pkl")
def _index_mb()  -> float:
    try:    return os.path.getsize("faiss_index.bin") / 1_048_576
    except: return 0.0


def _last_stats() -> dict:
    try:
        if os.path.exists("ingestion_stats.json"):
            with open("ingestion_stats.json", "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return {}


if "ingest_done" not in st.session_state:
    st.session_state.ingest_done = False

cfg = _load()

# ── header ────────────────────────────────────────────────────────────────────
st.markdown("# ⚙️ MOVYA Settings")
st.caption("Saved to `settings.json`. The chat app reloads settings automatically every 5 s.")
st.divider()


# ── Section 1: RAG Engine / Ingest ───────────────────────────────────────────
st.markdown("## 🤖 RAG Engine")

stats = _last_stats()
c1, c2, c3 = st.columns(3)
with c1:
    if _index_ok():
        st.success(f"Index ready ({_index_mb():.1f} MB)")
    else:
        st.error("No index found")
with c2:
    st.metric("Docs indexed", stats.get("total_documents", "—"))
with c3:
    ts = str(stats.get("ingestion_timestamp", "Never"))
    st.metric("Last run", ts[:10] if len(ts) >= 10 else ts)

left, right = st.columns([3, 1])
with left:
    force_flag = st.checkbox(
        "Force re-ingest (overwrite existing index)", value=False,
        help="Rebuild the index even if one already exists."
    )
with right:
    do_ingest = st.button("▶ Run Ingest", type="primary", use_container_width=True)

if do_ingest:
    if _index_ok() and not force_flag:
        st.info("Index already exists. Tick **Force re-ingest** to rebuild.")
    else:
        prog    = st.progress(0, text="Starting…")
        log_box = st.empty()
        try:
            prog.progress(5,  text="Importing ingest module…")
            from ingest import ingest_data, DEFAULT_MODEL

            model_name = cfg.get("embedding_model", DEFAULT_MODEL)
            prog.progress(15, text="Connecting to MongoDB…")
            log_box.info(f"Using embedding model: `{model_name}`")
            prog.progress(20, text="Fetching & embedding documents…")
            ingest_data(model_name=model_name)
            prog.progress(100, text="Done!")
            st.success("✅ Ingestion complete! Restart the chat app to load the new index.")
            st.session_state.ingest_done = True
            st.balloons()
        except Exception as exc:
            prog.empty()
            st.error(f"❌ Ingestion failed: {exc}")
            with st.expander("Full traceback"):
                st.code(traceback.format_exc(), language="text")

st.divider()


# ── Section 2: Database ───────────────────────────────────────────────────────
st.markdown("## 🔌 Database")

if st.button("Test MongoDB Connection"):
    with st.spinner("Pinging MongoDB…"):
        try:
            from database import test_connection
            if test_connection():
                st.success("✅ Connection successful!")
            else:
                st.error("❌ Failed — check `MONGO_URI` in `.env`")
        except Exception as exc:
            st.error(f"❌ Error: {exc}")
            with st.expander("Traceback"):
                st.code(traceback.format_exc(), language="text")

st.divider()


# ── Section 3: Chat Behaviour ─────────────────────────────────────────────────
st.markdown("## 💬 Chat Behaviour")

show_context = st.toggle("Show Retrieved Context in chat",  value=bool(cfg.get("show_context", True)))
use_memory   = st.toggle(
    "Enable Conversation Memory", value=bool(cfg.get("use_memory", True)),
    help="Resolves pronouns across turns — 'Who is Abhi?' then 'What's his email?' just works."
)

st.divider()


# ── Section 4: Retrieval ──────────────────────────────────────────────────────
st.markdown("## 🔍 Retrieval")

cr, ck = st.columns(2)
with cr:
    k_retrieve = st.slider("Docs to retrieve (k)", 10, 150, int(cfg.get("k_retrieve", 50)), 10)
with ck:
    k_rerank   = st.slider("Docs kept after re-ranking", 5, 60, int(cfg.get("k_rerank", 20)), 5)

if k_rerank > k_retrieve:
    st.warning("Re-rank count auto-capped to retrieve count.")
    k_rerank = k_retrieve

use_reranker    = st.toggle("Enable cross-encoder re-ranker", value=bool(cfg.get("use_reranker", True)))
max_context_len = int(st.number_input(
    "Max context length sent to LLM (chars)", 2000, 20000,
    value=int(cfg.get("max_context_len", 8000)), step=500,
))

st.divider()


# ── Section 5: LLM ────────────────────────────────────────────────────────────
st.markdown("## 🧠 LLM / Generation")

llm_model = st.text_input(
    "Ollama model name", value=str(cfg.get("llm_model", "llama3.2:1b")),
    help="Run `ollama list` to see models. E.g. llama3.2:3b, mistral"
)

ct, cn = st.columns(2)
with ct:
    temperature = float(st.slider("Temperature", 0.0, 1.0, float(cfg.get("temperature", 0.0)), 0.05))
with cn:
    num_predict = int(st.number_input("Max tokens to generate", 100, 2000, value=int(cfg.get("num_predict", 500)), step=100))

st.divider()


# ── Section 6: Embedding / Ingestion ─────────────────────────────────────────
st.markdown("## 📦 Embedding & Ingestion")
st.caption("⚠️ Changing these requires a full re-ingest.")

embedding_model = st.text_input(
    "Sentence-Transformers model",
    value=str(cfg.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2")),
)
reranker_model  = st.text_input(
    "Cross-encoder re-ranker model",
    value=str(cfg.get("reranker_model", "cross-encoder/ms-marco-MiniLM-L-6-v2")),
)
batch_size = int(st.number_input(
    "Embedding batch size", 8, 256, value=int(cfg.get("batch_size", 32)), step=8,
    help="Reduce if you get OOM errors."
))

st.divider()


# ── Save / Reset ──────────────────────────────────────────────────────────────
new_cfg = {
    "show_context":    show_context,
    "use_memory":      use_memory,
    "k_retrieve":      k_retrieve,
    "k_rerank":        k_rerank,
    "use_reranker":    use_reranker,
    "max_context_len": max_context_len,
    "llm_model":       llm_model.strip(),
    "temperature":     temperature,
    "num_predict":     num_predict,
    "embedding_model": embedding_model.strip(),
    "reranker_model":  reranker_model.strip(),
    "batch_size":      batch_size,
}

sc, rc = st.columns([3, 1])
with sc:
    if st.button("💾 Save Settings", type="primary", use_container_width=True):
        try:
            _save(new_cfg)
            st.success("✅ Saved to `settings.json`. Chat app picks up changes within 5 s.")
        except Exception as exc:
            st.error(f"Could not save: {exc}")
with rc:
    if st.button("↩ Reset", use_container_width=True):
        try:
            _save(_DEFAULTS)
            st.warning("Reset to defaults.")
            st.rerun()
        except Exception as exc:
            st.error(f"Could not reset: {exc}")

with st.expander("Preview settings.json"):
    st.json(new_cfg)
