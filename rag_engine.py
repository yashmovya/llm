"""
rag_engine.py — MOVYA Attendance Intelligence RAG Engine
Retrieval-Augmented Generation using TF-IDF similarity search
and a structured answer generator (no external ML dependencies required).
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import re
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_INDEX_FILE    = os.getenv("INDEX_FILE",    "faiss_index.bin")
_METADATA_FILE = os.getenv("METADATA_FILE", "metadata.pkl")
_SETTINGS_FILE = "settings.json"

_PERSON_PRONOUNS = {"he", "she", "his", "her", "him", "their", "them", "they"}


def _load_settings() -> dict:
    defaults = {
        "llm_model":       os.getenv("LLM_MODEL",    "llama3.2:1b"),
        "temperature":     float(os.getenv("TEMPERATURE", "0.0")),
        "top_p":           float(os.getenv("TOP_P",       "0.9")),
        "num_predict":     int(os.getenv("NUM_PREDICT",   "500")),
        "max_context_len": 8000,
    }
    try:
        if os.path.exists(_SETTINGS_FILE):
            with open(_SETTINGS_FILE, "r", encoding="utf-8") as f:
                defaults.update(json.load(f))
    except Exception:
        pass
    return defaults


class QueryAnalyzer:

    @staticmethod
    def normalize_dates(query: str) -> str:
        def _dmy_to_iso(m: re.Match) -> str:
            d, mo, y = m.groups()
            return f"{y}-{mo.zfill(2)}-{d.zfill(2)}"
        return re.sub(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b", _dmy_to_iso, query)

    @staticmethod
    def extract_date_refs(query: str) -> dict:
        today = datetime.now()
        refs: dict = {}
        ql = query.lower()
        if "today"      in ql: refs["today"]     = today.strftime("%Y-%m-%d")
        if "yesterday"  in ql: refs["yesterday"] = (today - timedelta(days=1)).strftime("%Y-%m-%d")
        if "this week"  in ql: refs["this_week"] = "current_week"
        if "this month" in ql: refs["this_month"]= "current_month"
        if "last month" in ql: refs["last_month"]= "previous_month"
        explicit = re.findall(r"\b(\d{4}-\d{2}-\d{2})\b", query)
        if explicit:
            refs["explicit_dates"] = explicit
        return refs

    @staticmethod
    def detect_query_type(query: str) -> str:
        ql = query.lower()
        if any(w in ql for w in ("hours","working hours","punch","worked","late","early","check in","check out")):
            return "attendance"
        if any(w in ql for w in ("leave","vacation","sick","casual","off","holiday","absent")):
            return "leave"
        if any(w in ql for w in ("user","employee","staff","member","profile","contact","who is","designation","role of","email","phone")):
            return "user"
        if any(w in ql for w in ("most","least","average","total","count","statistics","report","summary","all","list")):
            return "analytics"
        if any(w in ql for w in ("attendance","present","absent","date","status")):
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
        skip = {"Date","Status","Employee","User","Hours","Show","List","Get",
                "What","Who","How","When","Where","Calculate","Today","Yesterday"}
        words = query.split()
        candidates = []
        for i, w in enumerate(words):
            w_clean = re.sub(r"[^\w\s]", "", w)
            if i > 0 and w_clean and w_clean[0].isupper() and len(w_clean) > 2 and w_clean not in skip:
                candidates.append(w_clean)
        if candidates:
            return " ".join(candidates[:2])
        return None

    @staticmethod
    def extract_metrics(query: str) -> list[str]:
        ql = query.lower()
        metrics = []
        if "hours" in ql or "working hours" in ql: metrics.append("working_hours")
        if "punch in"  in ql or "check in"  in ql: metrics.append("punch_in")
        if "punch out" in ql or "check out" in ql: metrics.append("punch_out")
        if "status"   in ql: metrics.append("status")
        if "location" in ql: metrics.append("location")
        if "leave"    in ql: metrics.append("leave")
        return metrics


class AnswerGenerator:

    @staticmethod
    def _parse_doc(doc: str) -> dict:
        result = {}
        parts = [p.strip() for p in doc.split(" | ")]
        if parts:
            result["_type"] = parts[0]
        for part in parts[1:]:
            if ": " in part:
                k, v = part.split(": ", 1)
                result[k.strip()] = v.strip()
            elif ":" in part:
                k, v = part.split(":", 1)
                result[k.strip()] = v.strip()
        return result

    @staticmethod
    def _fmt_date(d: str) -> str:
        try:
            dt = datetime.fromisoformat(d.split(" ")[0])
            return dt.strftime("%d %b %Y")
        except Exception:
            return d

    @staticmethod
    def _fmt_hours(hrs) -> str:
        try:
            h = float(hrs)
            hh, mm = int(h), int((h - int(h)) * 60)
            return f"{hh}h {mm}m"
        except Exception:
            return str(hrs)

    def generate(self, query, query_type, results, user_name, metrics, date_refs, context_entities):
        if not results:
            return "I could not find any relevant records. Please check the name or date and try again."

        docs_parsed = [self._parse_doc(doc) for doc, _, _ in results]
        ql = query.lower()

        # ── ANALYTICS first (aggregates override per-record lookups) ──────────
        if any(w in ql for w in ("most","least","average","highest","lowest","top","ranking")) and any(w in ql for w in ("hours","work","leave","leaves")):
            atts   = [d for d in docs_parsed if d.get("_type") == "Attendance Record"]
            leaves = [d for d in docs_parsed if d.get("_type") == "Leave Request"]

            if any(w in ql for w in ("most","highest","top")) and any(w in ql for w in ("hours","work","worked")):
                import pickle as _pickle
                try:
                    with open("metadata.pkl", "rb") as _f:
                        _all_docs, _ = _pickle.load(_f)
                    _all_atts = [self._parse_doc(d) for d in _all_docs if d.startswith("Attendance Record")]
                except Exception:
                    _all_atts = atts
                by_emp: dict[str, float] = {}
                for a in _all_atts:
                    try:
                        emp = a.get("Employee","?")
                        if emp in ("?","Unknown"): continue
                        h = float(a.get("Total Working Hours","0") or 0)
                        by_emp[emp] = by_emp.get(emp, 0) + h
                    except Exception:
                        pass
                if by_emp:
                    ranked = sorted(by_emp.items(), key=lambda x: x[1], reverse=True)[:5]
                    lines  = [f"• {n}: {h:.1f}h total" for n, h in ranked]
                    return "Top 5 employees by total working hours:\n" + "\n".join(lines)

            if "average" in ql and any(w in ql for w in ("hours","work")):
                hours = []
                for a in atts:
                    try:
                        h = float(a.get("Total Working Hours","0") or 0)
                        if h > 0: hours.append(h)
                    except Exception:
                        pass
                if hours:
                    avg = sum(hours) / len(hours)
                    return f"Average working hours across {len(hours)} records: {self._fmt_hours(avg)}."

            if any(w in ql for w in ("most","highest","top","who has")) and any(w in ql for w in ("leave","leaves")):
                import pickle as _pickle
                try:
                    with open("metadata.pkl", "rb") as _f:
                        _all_docs, _ = _pickle.load(_f)
                    _all_leaves = [self._parse_doc(d) for d in _all_docs if d.startswith("Leave Request")]
                except Exception:
                    _all_leaves = leaves
                by_emp2: dict[str, int] = {}
                for lv in _all_leaves:
                    emp = lv.get("Employee","?")
                    if emp in ("?","Unknown"): continue
                    by_emp2[emp] = by_emp2.get(emp, 0) + 1
                if by_emp2:
                    ranked2 = sorted(by_emp2.items(), key=lambda x: x[1], reverse=True)[:5]
                    lines   = [f"• {n}: {c} leave(s)" for n, c in ranked2]
                    return "Top 5 employees by leave count:\n" + "\n".join(lines)

        # Who is / profile
        if any(w in ql for w in ("who is","tell me about","profile","who's")):
            users = [d for d in docs_parsed if d.get("_type") == "User Profile"]
            if user_name:
                matched = [d for d in users if user_name.lower() in d.get("Name","").lower()]
                if matched: users = matched
            if users:
                u = users[0]
                name  = u.get("Name","Unknown")
                role  = u.get("Role","N/A")
                desig = u.get("Designation","N/A")
                email = u.get("Email","N/A")
                phone = u.get("Phone","")
                stat  = u.get("Status","Active")
                parts = [f"{name} is a {stat.lower()} employee."]
                if desig and desig != "N/A": parts.append(f"Designation: {desig}.")
                if role  and role  != "N/A": parts.append(f"Role: {role}.")
                if email and email != "N/A": parts.append(f"Email: {email}.")
                if phone: parts.append(f"Phone: {phone}.")
                return " ".join(parts)

        # Email / phone
        if any(w in ql for w in ("email","phone","contact")):
            users = [d for d in docs_parsed if d.get("_type") == "User Profile"]
            if user_name:
                matched = [d for d in users if user_name.lower() in d.get("Name","").lower()]
                if matched: users = matched
            if users:
                u    = users[0]
                name = u.get("Name", user_name or "This employee")
                if "email" in ql:
                    return f"{name}'s email is {u.get('Email','not available')}."
                if "phone" in ql:
                    return f"{name}'s phone is {u.get('Phone','not available')}."
                return f"{name} — Email: {u.get('Email','N/A')}, Phone: {u.get('Phone','N/A')}."

        # Designation / role
        if any(w in ql for w in ("designation","position","title")) or ("role" in ql and "role of" not in ql and query_type=="user"):
            users = [d for d in docs_parsed if d.get("_type") == "User Profile"]
            if user_name:
                matched = [d for d in users if user_name.lower() in d.get("Name","").lower()]
                if matched: users = matched
            if users:
                u     = users[0]
                name  = u.get("Name", user_name or "This employee")
                desig = u.get("Designation","N/A")
                role  = u.get("Role","N/A")
                if desig and desig != "N/A":
                    return f"{name}'s designation is {desig} (role: {role})."
                return f"{name} has the role of {role}."

        # List all employees
        if any(w in ql for w in ("all user","all employee","all active","list user","list employee","active user","active employee")):
            users = [d for d in docs_parsed if d.get("_type") == "User Profile"]
            if not users: return "No user records found."
            active = [u for u in users if u.get("Status","Active").lower() == "active"]
            target = active if active else users
            lines  = []
            for u in target[:20]:
                name  = u.get("Name","Unknown")
                role  = u.get("Role","N/A")
                desig = u.get("Designation","")
                line  = f"• {name} — {role}"
                if desig and desig != "N/A": line += f" ({desig})"
                lines.append(line)
            hdr = f"Found {len(target)} {'active ' if active else ''}employees"
            if len(target) > 20: hdr += " (showing first 20)"
            return hdr + ":\n" + "\n".join(lines)

        # Working hours
        if "working hours" in ql or ("hours" in ql and ("work" in ql or "how many" in ql)):
            atts = [d for d in docs_parsed if d.get("_type") == "Attendance Record"]
            if user_name:
                m2 = [d for d in atts if user_name.lower() in d.get("Employee","").lower()]
                if m2: atts = m2
            if date_refs.get("explicit_dates"):
                tgt = date_refs["explicit_dates"][0]
                m2  = [d for d in atts if tgt in d.get("Date","")]
                if m2: atts = m2
            for key in ("today","yesterday"):
                if date_refs.get(key):
                    m2 = [d for d in atts if date_refs[key] in d.get("Date","")]
                    if m2: atts = m2; break
            if atts:
                a    = atts[0]
                name = a.get("Employee", user_name or "The employee")
                hrs  = self._fmt_hours(a.get("Total Working Hours","N/A"))
                date = self._fmt_date(a.get("Date",""))
                pin  = a.get("Punch In","N/A")
                pout = a.get("Punch Out","N/A")
                return f"{name} worked {hrs} on {date}. Punch in: {pin}, Punch out: {pout}."
            return "No attendance records found for the specified employee or date."

        # Punch in / out
        if "punch" in ql or "check in" in ql or "check out" in ql:
            atts = [d for d in docs_parsed if d.get("_type") == "Attendance Record"]
            if user_name:
                m2 = [d for d in atts if user_name.lower() in d.get("Employee","").lower()]
                if m2: atts = m2
            if date_refs.get("explicit_dates"):
                tgt = date_refs["explicit_dates"][0]
                m2  = [d for d in atts if tgt in d.get("Date","")]
                if m2: atts = m2
            if atts:
                a    = atts[0]
                name = a.get("Employee", user_name or "The employee")
                date = self._fmt_date(a.get("Date",""))
                pin  = a.get("Punch In","N/A")
                pout = a.get("Punch Out","N/A")
                if "out" in ql:
                    return f"{name} punched out at {pout} on {date}."
                return f"{name} punched in at {pin} on {date}."

        # Attendance records
        if query_type == "attendance" or date_refs.get("explicit_dates") or date_refs.get("today") or date_refs.get("yesterday"):
            atts = [d for d in docs_parsed if d.get("_type") == "Attendance Record"]
            if user_name:
                m2 = [d for d in atts if user_name.lower() in d.get("Employee","").lower()]
                if m2: atts = m2
            date_filter = (date_refs.get("explicit_dates") or [None])[0] or date_refs.get("today") or date_refs.get("yesterday")
            if date_filter:
                m2 = [d for d in atts if date_filter in d.get("Date","")]
                if m2: atts = m2
            if not atts:
                return "No attendance records found for the specified employee or date."
            if len(atts) == 1:
                a    = atts[0]
                name = a.get("Employee", user_name or "Employee")
                date = self._fmt_date(a.get("Date",""))
                stat = a.get("Status","N/A")
                mode = a.get("Mode","Office")
                pin  = a.get("Punch In","N/A")
                pout = a.get("Punch Out","N/A")
                hrs  = self._fmt_hours(a.get("Total Working Hours","N/A"))
                return (f"{name}'s attendance on {date}: {stat}, Mode: {mode}. "
                        f"Punch in: {pin}, Punch out: {pout}, Total: {hrs}.")
            lines = []
            for a in atts[:15]:
                name = a.get("Employee","?")
                date = self._fmt_date(a.get("Date",""))
                stat = a.get("Status","N/A")
                pin  = a.get("Punch In","N/A")
                pout = a.get("Punch Out","N/A")
                hrs  = self._fmt_hours(a.get("Total Working Hours","N/A"))
                lines.append(f"• {name} ({date}): {stat} | In: {pin} | Out: {pout} | {hrs}")
            hdr = f"Attendance records ({len(atts)} found"
            if len(atts) > 15: hdr += ", showing 15"
            return hdr + "):\n" + "\n".join(lines)

        # Leave queries
        if query_type == "leave":
            leaves = [d for d in docs_parsed if d.get("_type") == "Leave Request"]
            if user_name:
                m2 = [d for d in leaves if user_name.lower() in d.get("Employee","").lower()]
                if m2: leaves = m2
            if "pending"  in ql:
                m2 = [d for d in leaves if d.get("Status","").lower() == "pending"]
                if m2: leaves = m2
            elif "approved" in ql:
                m2 = [d for d in leaves if d.get("Status","").lower() == "approved"]
                if m2: leaves = m2
            elif "rejected" in ql:
                m2 = [d for d in leaves if d.get("Status","").lower() == "rejected"]
                if m2: leaves = m2
            if not leaves:
                return "No leave records found for the specified criteria."
            lines = []
            for lv in leaves[:20]:
                name   = lv.get("Employee","?")
                ltype  = lv.get("Leave Type","N/A")
                stat   = lv.get("Status","N/A")
                start  = self._fmt_date(lv.get("Start","N/A"))
                end    = self._fmt_date(lv.get("End","N/A"))
                reason = lv.get("Reason","")
                s      = f"• {name}: {ltype} ({stat}) — {start} to {end}"
                if reason and reason != "Not specified": s += f". Reason: {reason.strip()}"
                lines.append(s)
            hdr = f"Leave records ({len(leaves)} found"
            if len(leaves) > 20: hdr += ", showing 20"
            return hdr + "):\n" + "\n".join(lines)

        # Analytics
        if query_type == "analytics" or any(w in ql for w in ("most","least","average","total","count","summary")):
            atts   = [d for d in docs_parsed if d.get("_type") == "Attendance Record"]
            leaves = [d for d in docs_parsed if d.get("_type") == "Leave Request"]
            users  = [d for d in docs_parsed if d.get("_type") == "User Profile"]

            if ("most" in ql or "highest" in ql) and ("hours" in ql or "work" in ql):
                # Scan all attendance documents for accurate totals
                import pickle as _pickle
                try:
                    with open("metadata.pkl", "rb") as _f:
                        _all_docs, _all_metas = _pickle.load(_f)
                    _all_atts = [self._parse_doc(d) for d in _all_docs if d.startswith("Attendance Record")]
                except Exception:
                    _all_atts = atts
                by_emp: dict[str, float] = {}
                for a in _all_atts:
                    try:
                        emp = a.get("Employee","?")
                        if emp in ("?", "Unknown"): continue
                        h   = float(a.get("Total Working Hours","0") or 0)
                        by_emp[emp] = by_emp.get(emp, 0) + h
                    except Exception:
                        pass
                if by_emp:
                    ranked = sorted(by_emp.items(), key=lambda x: x[1], reverse=True)[:5]
                    lines  = [f"• {n}: {h:.1f}h total" for n, h in ranked]
                    return "Top 5 employees by total working hours:\n" + "\n".join(lines)

            if "average" in ql and ("hours" in ql or "work" in ql):
                hours = []
                for a in atts:
                    try:
                        h = float(a.get("Total Working Hours","0") or 0)
                        if h > 0: hours.append(h)
                    except Exception:
                        pass
                if hours:
                    avg = sum(hours) / len(hours)
                    return f"Average working hours across {len(hours)} records: {self._fmt_hours(avg)}."

            if "leave" in ql and any(w in ql for w in ("most","count","many","total","who has")):
                by_emp2: dict[str, int] = {}
                for lv in leaves:
                    emp = lv.get("Employee","?")
                    by_emp2[emp] = by_emp2.get(emp, 0) + 1
                if by_emp2:
                    ranked2 = sorted(by_emp2.items(), key=lambda x: x[1], reverse=True)[:5]
                    lines   = [f"• {n}: {c} leave(s)" for n, c in ranked2]
                    return "Top 5 employees by leave count:\n" + "\n".join(lines)

            return (f"Summary: {len(users)} user(s), {len(atts)} attendance record(s), "
                    f"{len(leaves)} leave request(s) in retrieved records.")

        # Absent
        if "absent" in ql:
            atts = [d for d in docs_parsed if d.get("_type") == "Attendance Record"
                    and d.get("Status","").lower() in ("absent","leave")]
            if not atts:
                return "No absent employees found in the retrieved records."
            lines = [f"• {a.get('Employee','?')} — {self._fmt_date(a.get('Date',''))}" for a in atts[:10]]
            return f"Absent employees ({len(atts)} found):\n" + "\n".join(lines)

        # Fallback
        top3 = [(d, m) for d, m, _ in results[:3]]
        if not top3: return "No relevant records found."
        parts = ["Here are the most relevant records:"]
        for i, (doc, meta) in enumerate(top3, 1):
            parsed = self._parse_doc(doc)
            t   = parsed.get("_type","Record")
            emp = parsed.get("Employee") or parsed.get("Name","")
            dt  = parsed.get("Date","")
            s   = f"{i}. {t}"
            if emp: s += f" — {emp}"
            if dt:  s += f" ({self._fmt_date(dt)})"
            parts.append(s)
        return "\n".join(parts)


class RAGEngine:

    def __init__(self, use_reranker: bool = True) -> None:
        logger.info("Initialising RAG Engine…")

        if not os.path.exists(_METADATA_FILE):
            raise FileNotFoundError("metadata.pkl not found. Run `python ingest.py` first.")

        logger.info("Loading document metadata…")
        with open(_METADATA_FILE, "rb") as f:
            self.documents, self.metadatas = pickle.load(f)

        # Load pre-built TF-IDF index if available (fast), else build from scratch
        tfidf_file = "tfidf_index.pkl"
        if os.path.exists(tfidf_file):
            logger.info("Loading pre-built TF-IDF index from %s…", tfidf_file)
            with open(tfidf_file, "rb") as f:
                self.vectorizer, self._matrix = pickle.load(f)
            logger.info("TF-IDF index loaded: %s", self._matrix.shape)
        else:
            logger.info("Building TF-IDF index over %d documents…", len(self.documents))
            self.vectorizer = TfidfVectorizer(ngram_range=(1,2), max_features=30000, sublinear_tf=True, min_df=1)
            self._matrix    = self.vectorizer.fit_transform(self.documents)

        self.analyzer  = QueryAnalyzer()
        self.generator = AnswerGenerator()

        self.conversation_history: list[dict] = []
        self.context_entities:     dict       = {}

        logger.info("RAG Engine ready with %d documents", len(self.documents))

    def retrieve(self, query: str, k: int = 50, query_type: Optional[str] = None, force_source: Optional[str] = None) -> list[tuple[str, dict, float]]:
        qv   = self.vectorizer.transform([query])
        sims = cosine_similarity(qv, self._matrix).flatten()
        top  = np.argsort(sims)[::-1][:k]
        results = [(self.documents[i], self.metadatas[i], float(sims[i])) for i in top if sims[i] > 0 and i < len(self.documents)]
        # Force a specific source type when we know exactly what we need
        if force_source:
            forced = [r for r in results if r[1].get("source","") == force_source]
            if forced: return forced
        if query_type and query_type != "general":
            filtered = [r for r in results if r[1].get("source","") == query_type]
            if len(filtered) >= k // 4: results = filtered
        return results

    def rerank(self, query: str, results: list[tuple[str, dict, float]], top_k: int = 20) -> list[tuple[str, dict, float]]:
        if not results: return []
        query_terms = set(re.findall(r"\w+", query.lower())) - {"the","a","an","is","are","was","were","of","in","on","at","to","for","with","and","or"}
        boosted = []
        for doc, meta, score in results:
            doc_lower = doc.lower()
            boost     = sum(1 for t in query_terms if t in doc_lower)
            boosted.append((doc, meta, score + boost * 0.1))
        boosted.sort(key=lambda x: x[2], reverse=True)
        return [(d, m, s) for d, m, s in boosted[:top_k]]

    @staticmethod
    def deduplicate(results: list[tuple[str, dict, float]]) -> list[tuple[str, dict, float]]:
        seen: set[int] = set()
        out  = []
        for doc, meta, score in results:
            h = hash(doc[:100])
            if h not in seen:
                seen.add(h)
                out.append((doc, meta, score))
        return out

    def format_context(self, results, user_name=None, metrics=None, max_length=8000) -> str:
        priority, regular = [], []
        for item in results:
            doc = item[0]
            is_priority = ((user_name and user_name.lower() in doc.lower())
                           or (metrics and any(m.replace("_"," ") in doc.lower() for m in metrics)))
            (priority if is_priority else regular).append(item)
        parts: list[str] = []
        total = 0
        for doc, meta, _ in priority + regular:
            if total + len(doc) > max_length: break
            src = meta.get("source","unknown").upper()
            parts.append(f"[{src}] {doc}")
            total += len(doc)
        return "\n\n".join(parts)

    def resolve_pronouns(self, query: str) -> str:
        words = set(query.lower().split())
        if not (words & _PERSON_PRONOUNS): return query
        person = self.context_entities.get("last_mentioned_person")
        if not person: return query
        replacements = {r"\bhe\b": person, r"\bshe\b": person, r"\bhis\b": f"{person}'s",
                        r"\bher\b": f"{person}'s", r"\bhim\b": person, r"\btheir\b": f"{person}'s",
                        r"\bthem\b": person, r"\bthey\b": person}
        resolved = query
        for pat, rep in replacements.items():
            resolved = re.sub(pat, rep, resolved, flags=re.IGNORECASE)
        logger.info("Pronoun resolution: %r → %r", query, resolved)
        return resolved

    def update_context_entities(self, query: str, user_name: Optional[str], response: str) -> None:
        if user_name:
            self.context_entities["last_mentioned_person"] = user_name
            self.context_entities["last_query_type"]       = self.analyzer.detect_query_type(query)
        date_refs = self.analyzer.extract_date_refs(query)
        if date_refs: self.context_entities["last_date_refs"] = date_refs
        metrics   = self.analyzer.extract_metrics(query)
        if metrics: self.context_entities["last_metrics"] = metrics

    def add_to_history(self, user_query: str, assistant_response: str) -> None:
        self.conversation_history.extend([{"role":"user","content":user_query},{"role":"assistant","content":assistant_response}])
        if len(self.conversation_history) > 6:
            self.conversation_history = self.conversation_history[-6:]

    def build_history_summary(self) -> str:
        if not self.conversation_history: return ""
        lines = ["Recent conversation:"]
        for msg in self.conversation_history[-4:]:
            lines.append(f"{msg['role'].capitalize()}: {msg['content'][:150]}")
        return "\n".join(lines)

    def clear_conversation_history(self) -> None:
        self.conversation_history = []
        self.context_entities     = {}
        logger.info("Conversation history cleared")

    def query(self, user_query: str, k: int = 50, rerank_k: int = 20, use_conversation_context: bool = True) -> tuple[str, list[str]]:
        logger.info("Query: %s", user_query[:120])
        resolved   = self.resolve_pronouns(user_query) if use_conversation_context else user_query
        normalised = self.analyzer.normalize_dates(resolved)
        query_type = self.analyzer.detect_query_type(normalised)
        date_refs  = self.analyzer.extract_date_refs(normalised)
        user_name  = self.analyzer.extract_user_name(resolved)
        metrics    = self.analyzer.extract_metrics(user_query)
        logger.info("type=%s  user=%s  dates=%s", query_type, user_name, date_refs)

        enhanced = normalised
        if user_name: enhanced = f"{user_name} {enhanced}"
        for d in date_refs.get("explicit_dates", []): enhanced = f"{enhanced} {d}"
        if date_refs.get("today"):     enhanced += f" {date_refs['today']}"
        if date_refs.get("yesterday"): enhanced += f" {date_refs['yesterday']}"

        # Determine if we should force a source type
        force_source = None
        ql_lower = normalised.lower()
        if any(w in ql_lower for w in ("who is","who's","tell me about","profile","email","phone","designation")):
            force_source = "user"
        elif any(w in ql_lower for w in ("most hours","average hours","worked most","who worked")):
            force_source = "attendance"
        elif any(w in ql_lower for w in ("most leave","who has leave","leave count")):
            force_source = "leave"

        results = self.retrieve(enhanced, k=k, query_type=query_type, force_source=force_source)
        results = self.rerank(enhanced, results, top_k=rerank_k)
        results = self.deduplicate(results)

        answer  = self.generator.generate(
            query=normalised, query_type=query_type, results=results,
            user_name=user_name, metrics=metrics, date_refs=date_refs,
            context_entities=self.context_entities,
        )
        if use_conversation_context:
            self.update_context_entities(user_query, user_name, answer)
            self.add_to_history(user_query, answer)

        context_snippets = [doc for doc, _, _ in results[:10]]
        return answer, context_snippets

    def get_statistics(self) -> dict:
        return {
            "total_documents":     len(self.documents),
            "index_size":          len(self.documents),
            "embedding_dimension": self._matrix.shape[1],
            "reranking_enabled":   True,
        }


def create_rag_engine() -> RAGEngine:
    return RAGEngine()


if __name__ == "__main__":
    engine = RAGEngine()
    for k, v in engine.get_statistics().items():
        print(f"  {k}: {v}")
    answer, ctx = engine.query("Who is Yash Parmar?")
    print(f"\nTest — Who is Yash Parmar?\n{answer}")