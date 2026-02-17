"""
rag_engine.py — RAG engine for MOVYA Attendance Intelligence
Handles retrieval, reranking, conversational memory, and LLM generation.
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import re
from datetime import datetime, timedelta
from typing import Optional

import faiss
import numpy as np
import ollama
from sentence_transformers import CrossEncoder, SentenceTransformer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── env defaults (overridden by settings.json at runtime) ─────────────────────
_EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
_RERANKER_MODEL  = os.getenv("RERANKER_MODEL",  "cross-encoder/ms-marco-MiniLM-L-6-v2")
_INDEX_FILE      = os.getenv("INDEX_FILE",       "faiss_index.bin")
_METADATA_FILE   = os.getenv("METADATA_FILE",    "metadata.pkl")
_SETTINGS_FILE   = "settings.json"

_PERSON_PRONOUNS = {"he", "she", "his", "her", "him", "their", "them", "they"}


def _load_settings() -> dict:
    defaults = {
        "llm_model":   os.getenv("LLM_MODEL",    "llama3.2:1b"),
        "temperature": float(os.getenv("TEMPERATURE", "0.0")),
        "top_p":       float(os.getenv("TOP_P",       "0.9")),
        "num_predict": int(os.getenv("NUM_PREDICT",   "500")),
    }
    try:
        if os.path.exists(_SETTINGS_FILE):
            with open(_SETTINGS_FILE, "r", encoding="utf-8") as f:
                defaults.update(json.load(f))
    except Exception:
        pass
    return defaults


# ── query analysis ────────────────────────────────────────────────────────────

class QueryAnalyzer:
    """Lightweight query understanding — date normalization, intent detection, entity extraction."""

    @staticmethod
    def normalize_dates(query: str) -> str:
        """Rewrite DD/MM/YYYY or DD-MM-YYYY → YYYY-MM-DD inside the query string."""
        def _dmy_to_iso(m: re.Match) -> str:
            d, mo, y = m.groups()
            return f"{y}-{mo.zfill(2)}-{d.zfill(2)}"
        return re.sub(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b", _dmy_to_iso, query)

    @staticmethod
    def extract_date_refs(query: str) -> dict:
        today = datetime.now()
        refs: dict = {}
        ql = query.lower()

        if "today"      in ql: refs["today"]      = today.strftime("%Y-%m-%d")
        if "yesterday"  in ql: refs["yesterday"]  = (today - timedelta(days=1)).strftime("%Y-%m-%d")
        if "this week"  in ql: refs["this_week"]  = "current_week"
        if "this month" in ql: refs["this_month"] = "current_month"
        if "last month" in ql: refs["last_month"] = "previous_month"

        explicit = re.findall(r"\b(\d{4}-\d{2}-\d{2})\b", query)
        if explicit:
            refs["explicit_dates"] = explicit
        return refs

    @staticmethod
    def detect_query_type(query: str) -> str:
        ql = query.lower()
        if any(w in ql for w in ("hours", "working hours", "punch", "worked", "late", "early")):
            return "attendance"
        if any(w in ql for w in ("leave", "vacation", "sick", "casual", "off", "holiday")):
            return "leave"
        if any(w in ql for w in ("user", "employee", "staff", "member", "profile", "contact",
                                  "who is", "designation", "role of")):
            return "user"
        if any(w in ql for w in ("most", "least", "average", "total", "count",
                                  "statistics", "report", "summary", "all")):
            return "analytics"
        if any(w in ql for w in ("attendance", "present", "absent", "date", "status")):
            return "attendance"
        return "general"

    @staticmethod
    def extract_user_name(query: str) -> Optional[str]:
        patterns = [
            r"(?:for|of|by)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)",
            r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)'s",
            r"(?:user|employee|person)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)",
        ]
        for p in patterns:
            m = re.search(p, query)
            if m:
                return m.group(1)

        skip = {"Date", "Status", "Employee", "User", "Hours", "Show", "List", "Get",
                "What", "Who", "How", "When", "Where", "Calculate"}
        words = query.split()
        candidates = [
            w for i, w in enumerate(words)
            if i > 0 and w and w[0].isupper() and len(w) > 2 and w not in skip
        ]
        if candidates:
            return " ".join(candidates[:2])
        return None

    @staticmethod
    def extract_metrics(query: str) -> list[str]:
        ql = query.lower()
        metrics = []
        if "hours" in ql or "working hours" in ql:   metrics.append("working_hours")
        if "punch in"  in ql or "check in"  in ql:  metrics.append("punch_in")
        if "punch out" in ql or "check out" in ql:  metrics.append("punch_out")
        if "status"   in ql:                          metrics.append("status")
        if "location" in ql:                          metrics.append("location")
        if "leave"    in ql:                          metrics.append("leave")
        return metrics


# ── RAG engine ────────────────────────────────────────────────────────────────

class RAGEngine:
    """
    Enhanced RAG engine with:
    - Query-type routing
    - Cross-encoder reranking
    - Smart context formatting
    - Conversational memory (pronoun resolution, entity tracking)
    """

    def __init__(self, use_reranker: bool = True) -> None:
        logger.info("Initializing RAG Engine…")

        if not os.path.exists(_INDEX_FILE) or not os.path.exists(_METADATA_FILE):
            raise FileNotFoundError(
                "Index files not found. Run `python ingest.py` first."
            )

        logger.info("Loading embedding model: %s", _EMBEDDING_MODEL)
        self.embedding_model = SentenceTransformer(_EMBEDDING_MODEL)

        self.use_reranker = use_reranker
        self.reranker: CrossEncoder | None = None
        if use_reranker:
            try:
                logger.info("Loading reranker: %s", _RERANKER_MODEL)
                self.reranker = CrossEncoder(_RERANKER_MODEL)
            except Exception as exc:
                logger.warning("Could not load reranker: %s — continuing without.", exc)
                self.use_reranker = False

        logger.info("Loading FAISS index…")
        self.index = faiss.read_index(_INDEX_FILE)

        with open(_METADATA_FILE, "rb") as f:
            self.documents, self.metadatas = pickle.load(f)

        self.analyzer = QueryAnalyzer()

        # Conversational state
        self.conversation_history: list[dict] = []
        self.context_entities:     dict       = {}

        logger.info("RAG Engine ready with %d documents", len(self.documents))

    # ── retrieval ─────────────────────────────────────────────────────────────

    def retrieve(
        self,
        query: str,
        k: int = 50,
        query_type: Optional[str] = None,
    ) -> list[tuple[str, dict, float]]:
        emb = self.embedding_model.encode([query])
        distances, indices = self.index.search(
            np.array(emb).astype("float32"), k
        )
        results = []
        for idx, dist in zip(indices[0], distances[0]):
            if idx != -1 and idx < len(self.documents):
                score = 1.0 / (1.0 + dist)
                results.append((self.documents[idx], self.metadatas[idx], score))

        # Optional source-type filter (keep if it leaves enough docs)
        if query_type and query_type != "general":
            filtered = [
                r for r in results
                if r[1].get("source", "") == query_type
                or r[1].get("doc_type", "").startswith(query_type)
            ]
            if len(filtered) >= k // 2:
                results = filtered

        return results

    def rerank(
        self,
        query: str,
        results: list[tuple[str, dict, float]],
        top_k: int = 20,
    ) -> list[tuple[str, dict, float]]:
        if not self.use_reranker or not self.reranker or not results:
            return results[:top_k]
        try:
            pairs  = [[query, doc] for doc, _, _ in results]
            scores = self.reranker.predict(pairs)
            ranked = [
                (doc, meta, float(s))
                for (doc, meta, _), s in zip(results, scores)
            ]
            ranked.sort(key=lambda x: x[2], reverse=True)
            return ranked[:top_k]
        except Exception as exc:
            logger.warning("Reranking failed: %s — using original order.", exc)
            return results[:top_k]

    @staticmethod
    def deduplicate(
        results: list[tuple[str, dict, float]],
    ) -> list[tuple[str, dict, float]]:
        seen: set[int] = set()
        out  = []
        for doc, meta, score in results:
            h = hash(doc[:100])
            if h not in seen:
                seen.add(h)
                out.append((doc, meta, score))
        return out

    # ── context formatting ────────────────────────────────────────────────────

    def format_context(
        self,
        results: list[tuple[str, dict, float]],
        user_name: Optional[str] = None,
        metrics: list[str] | None = None,
        max_length: int = 8000,
    ) -> str:
        """
        Build context string, placing documents that match user_name or
        requested metrics first so the LLM sees the most relevant chunks early.
        """
        priority, regular = [], []
        for item in results:
            doc = item[0]
            is_priority = (
                (user_name and user_name.lower() in doc.lower())
                or (metrics and any(m.replace("_", " ") in doc.lower() for m in metrics))
            )
            (priority if is_priority else regular).append(item)

        parts: list[str] = []
        total = 0
        for doc, meta, _ in priority + regular:
            if total + len(doc) > max_length:
                break
            src = meta.get("source", "unknown").upper()
            tag = f"[{src} - RELEVANT]" if doc in [d for d, _, _ in priority] else f"[{src}]"
            parts.append(f"{tag} {doc}")
            total += len(doc)

        return "\n\n".join(parts)

    # ── conversational memory ─────────────────────────────────────────────────

    def resolve_pronouns(self, query: str) -> str:
        words = set(query.lower().split())
        if not (words & _PERSON_PRONOUNS):
            return query
        person = self.context_entities.get("last_mentioned_person")
        if not person:
            return query

        replacements = {
            r"\bhe\b":    person,
            r"\bshe\b":   person,
            r"\bhis\b":   f"{person}'s",
            r"\bher\b":   f"{person}'s",
            r"\bhim\b":   person,
            r"\btheir\b": f"{person}'s",
            r"\bthem\b":  person,
            r"\bthey\b":  person,
        }
        resolved = query
        for pat, rep in replacements.items():
            resolved = re.sub(pat, rep, resolved, flags=re.IGNORECASE)
        logger.info("Pronoun resolution: %r → %r", query, resolved)
        return resolved

    def update_context_entities(
        self, query: str, user_name: Optional[str], response: str
    ) -> None:
        if user_name:
            self.context_entities["last_mentioned_person"] = user_name
            self.context_entities["last_query_type"]       = self.analyzer.detect_query_type(query)
        date_refs = self.analyzer.extract_date_refs(query)
        if date_refs:
            self.context_entities["last_date_refs"] = date_refs
        metrics = self.analyzer.extract_metrics(query)
        if metrics:
            self.context_entities["last_metrics"] = metrics

    def add_to_history(self, user_query: str, assistant_response: str) -> None:
        self.conversation_history.extend([
            {"role": "user",      "content": user_query},
            {"role": "assistant", "content": assistant_response},
        ])
        # Keep only the last 3 exchanges (6 messages)
        if len(self.conversation_history) > 6:
            self.conversation_history = self.conversation_history[-6:]

    def build_history_summary(self) -> str:
        if not self.conversation_history:
            return ""
        lines = ["Recent conversation:"]
        for msg in self.conversation_history[-4:]:
            lines.append(f"{msg['role'].capitalize()}: {msg['content'][:150]}")
        return "\n".join(lines)

    def clear_conversation_history(self) -> None:
        self.conversation_history = []
        self.context_entities     = {}
        logger.info("Conversation history cleared")

    # ── prompts ───────────────────────────────────────────────────────────────

    @staticmethod
    def _system_prompt(
        query_type: str,
        current_time: str,
        user_name: Optional[str] = None,
        metrics: list[str] | None = None,
    ) -> str:
        base = f"""You are MOVYA Attendance Assistant — an intelligent, direct AI assistant.
Current date/time: {current_time}

CRITICAL INSTRUCTIONS:
1. ANSWER DIRECTLY — give the specific answer FIRST, no preamble like "From the context…"
2. USE ONLY THE PROVIDED CONTEXT — extract exact information from records
3. DATE FORMATS — treat 2026-02-13 / 13/02/2026 / Feb 13 2026 as the same date
4. EXTRACT SPECIFIC METRICS — look for "Total Working Hours", "Punch In", "Punch Out", "Status"
5. RESPONSE FORMAT:
   - Specific question → direct answer with exact numbers
   - Who/what question → clear description or list
   - How many         → number first, then detail
6. MISSING DATA — only say "not found" after genuinely searching the context"""

        type_hints = {
            "attendance": """
ATTENDANCE GUIDANCE:
- Extract: employee name, date, punch-in/out times, total working hours, status, mode
- Good: "Yash Parmar worked 10h 7m on 2026-02-13. Punch in: 09:01, Punch out: 19:08."
- Bad:  "From the context, it appears that…" """,

            "leave": """
LEAVE GUIDANCE:
- Extract: employee name, leave type, status, start/end dates, reason
- Good: "Yash Parmar has an approved sick leave from 2026-02-10 to 2026-02-12." """,

            "user": """
USER GUIDANCE:
- Extract: name, role, designation, email, phone, account status
- Good: "Yash Parmar is a Senior Developer — email: yash@company.com" """,

            "analytics": """
ANALYTICS GUIDANCE:
- Perform accurate calculations from the context
- Rank or compare as needed; present findings with specific numbers""",
        }

        prompt = base + type_hints.get(query_type, "")
        if user_name:
            prompt += f"\n\nNOTE: Query is specifically about '{user_name}'. Prioritise their records."
        if metrics:
            prompt += f"\n\nNOTE: Requested metrics: {', '.join(metrics)}"
        return prompt

    # ── main query entrypoint ─────────────────────────────────────────────────

    def query(
        self,
        user_query:              str,
        k:                       int  = 50,
        rerank_k:                int  = 20,
        use_conversation_context: bool = True,
    ) -> tuple[str, list[str]]:
        """
        Process a user query end-to-end.

        Returns
        -------
        (answer, context_snippets)
            answer           — LLM response string
            context_snippets — top-10 retrieved documents (for UI display)
        """
        logger.info("Query: %s", user_query[:120])

        # 1. Resolve pronouns from conversation history
        resolved = self.resolve_pronouns(user_query) if use_conversation_context else user_query

        # 2. Normalise dates (DD/MM/YYYY → YYYY-MM-DD)
        normalised = self.analyzer.normalize_dates(resolved)

        # 3. Understand intent
        query_type = self.analyzer.detect_query_type(normalised)
        date_refs  = self.analyzer.extract_date_refs(normalised)
        user_name  = self.analyzer.extract_user_name(resolved)
        metrics    = self.analyzer.extract_metrics(user_query)
        logger.info("type=%s  user=%s  metrics=%s", query_type, user_name, metrics)

        # 4. Build enhanced query for FAISS
        enhanced = normalised
        if user_name:
            enhanced = f"{user_name} {enhanced}"
        for d in date_refs.get("explicit_dates", []):
            enhanced = f"{enhanced} {d}"

        # 5. Retrieve → rerank → deduplicate
        results = self.retrieve(enhanced, k=k, query_type=query_type)
        results = self.rerank(enhanced, results, top_k=rerank_k)
        results = self.deduplicate(results)

        # 6. Format context
        cfg     = _load_settings()
        max_ctx = int(cfg.get("max_context_len", 8000))
        context = self.format_context(results, user_name=user_name, metrics=metrics, max_length=max_ctx)

        # 7. Build messages
        now           = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        system_prompt = self._system_prompt(query_type, now, user_name=user_name, metrics=metrics)

        history_text = ""
        if use_conversation_context and self.conversation_history:
            history_text = f"\n\n{self.build_history_summary()}\n"

        user_prompt = (
            f"Context:\n{context}"
            f"{history_text}"
            f"\nQuestion: {user_query}"
            "\n\nInstructions: answer DIRECTLY using the context. "
            "State exact values found in the records. "
            "If the question refers to someone from the recent conversation, use that context."
        )

        messages: list[dict] = [{"role": "system", "content": system_prompt}]
        if use_conversation_context:
            for msg in self.conversation_history[-4:]:
                messages.append({"role": msg["role"], "content": msg["content"][:500]})
        messages.append({"role": "user", "content": user_prompt})

        # 8. Call LLM
        try:
            resp = ollama.chat(
                model=cfg["llm_model"],
                messages=messages,
                options={
                    "temperature": cfg["temperature"],
                    "top_p":       cfg["top_p"],
                    "num_predict": cfg["num_predict"],
                },
            )
            answer = resp["message"]["content"].strip()
            answer = self._clean_answer(answer)
        except Exception as exc:
            logger.error("Ollama error: %s", exc)
            answer = f"Error processing request: {exc}. Please try again."

        # 9. Update conversational state
        if use_conversation_context:
            self.update_context_entities(user_query, user_name, answer)
            self.add_to_history(user_query, answer)

        context_snippets = [doc for doc, _, _ in results[:10]]
        return answer, context_snippets

    @staticmethod
    def _clean_answer(answer: str) -> str:
        """Strip common hedge phrases from the start of the answer."""
        hedges = [
            r"^To determine[^.]+\.\s*",
            r"^From the (?:given |provided )?context[^.]+\.\s*",
            r"^Based on the (?:provided |given )?(?:context|information)[^.]+\.\s*",
            r"^Looking at the context[^.]+\.\s*",
            r"^According to the (?:provided |given )?(?:context|information)[^.]+\.\s*",
        ]
        for pat in hedges:
            answer = re.sub(pat, "", answer, flags=re.IGNORECASE)
        answer = re.sub(r"(?:it is clear that|it appears that|it seems that)\s+", "", answer, flags=re.IGNORECASE)
        answer = answer.strip()
        if answer and answer[0].islower():
            answer = answer[0].upper() + answer[1:]
        return answer

    # ── stats ─────────────────────────────────────────────────────────────────

    def get_statistics(self) -> dict:
        return {
            "total_documents":   len(self.documents),
            "index_size":        self.index.ntotal,
            "embedding_dimension": self.embedding_model.get_sentence_embedding_dimension(),
            "reranking_enabled": self.use_reranker,
        }


# ── factory ───────────────────────────────────────────────────────────────────

def create_rag_engine() -> RAGEngine:
    return RAGEngine()


if __name__ == "__main__":
    engine = RAGEngine()
    for k, v in engine.get_statistics().items():
        print(f"  {k}: {v}")
