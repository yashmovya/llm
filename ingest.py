"""
ingest.py — Fetch from MongoDB, embed, build FAISS index.
Usage:
    python ingest.py
    python main.py --ingest
"""

from __future__ import annotations

import json
import logging
import os
import pickle
from datetime import datetime
from typing import Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

INDEX_FILE    = os.getenv("INDEX_FILE",       "faiss_index.bin")
METADATA_FILE = os.getenv("METADATA_FILE",    "metadata.pkl")
STATS_FILE    = os.getenv("STATS_FILE",       "ingestion_stats.json")
DEFAULT_MODEL = os.getenv("EMBEDDING_MODEL",  "sentence-transformers/all-MiniLM-L6-v2")
BATCH_SIZE    = int(os.getenv("BATCH_SIZE",   "32"))


# ── type coercion helpers ─────────────────────────────────────────────────────

def _sid(obj: Any) -> str:
    """ObjectId / {'$oid': ...} / str / None → plain string."""
    if obj is None:
        return ""
    if type(obj).__name__ == "ObjectId":
        return str(obj)
    if isinstance(obj, dict):
        return str(obj.get("$oid", ""))
    return str(obj)


def _sdate(obj: Any) -> str:
    """Any date representation → 'YYYY-MM-DD HH:MM:SS' string."""
    if obj is None:
        return "N/A"
    if isinstance(obj, datetime):
        return obj.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(obj, dict):
        raw = obj.get("$date")
        if raw is None:
            return str(obj)
        if isinstance(raw, str):
            try:
                return datetime.fromisoformat(raw.replace("Z", "+00:00")).strftime("%Y-%m-%d %H:%M:%S")
            except ValueError:
                return str(raw)
        if isinstance(raw, (int, float)):
            try:
                return datetime.fromtimestamp(raw / 1000).strftime("%Y-%m-%d %H:%M:%S")
            except Exception:
                return str(raw)
    if isinstance(obj, (int, float)):
        try:
            return datetime.fromtimestamp(obj / 1000).strftime("%Y-%m-%d %H:%M:%S")
        except Exception:
            return str(obj)
    return str(obj)


# ── ingestion engine ──────────────────────────────────────────────────────────

class DataIngestionEngine:
    def __init__(self) -> None:
        self.model:     SentenceTransformer | None = None
        self.documents: list[str]                  = []
        self.metadatas: list[dict]                 = []
        self.user_map:  dict[str, dict]            = {}

    # ── helpers ───────────────────────────────────────────────────────────────

    def _load_model(self, name: str) -> None:
        log.info("Loading embedding model: %s", name)
        self.model = SentenceTransformer(name)

    def _build_user_map(self, users: list[dict]) -> None:
        self.user_map = {}
        for u in users:
            uid = _sid(u.get("_id"))
            if uid:
                self.user_map[uid] = {
                    "name":        u.get("name",        "Unknown"),
                    "email":       u.get("email",       "N/A"),
                    "role":        u.get("role",        "N/A"),
                    "designation": u.get("designation", "N/A"),
                }

    # ── document processors ───────────────────────────────────────────────────

    def _proc_users(self, users: list[dict]) -> tuple[list[str], list[dict]]:
        docs, metas = [], []
        log.info("Processing %d users…", len(users))
        for u in tqdm(users, desc="Users", ncols=80):
            uid    = _sid(u.get("_id"))
            name   = u.get("name",        "Unknown")
            email  = u.get("email",       "N/A")
            role   = u.get("role",        "N/A")
            desig  = u.get("designation", "N/A")
            status = "Disabled" if u.get("isDisabled") else "Active"

            parts = [
                "User Profile",
                f"Name: {name}",
                f"Email: {email}",
                f"Role: {role}",
                f"Designation: {desig}",
                f"Status: {status}",
            ]
            if u.get("phone"):
                parts.append(f"Phone: {u['phone']}")
            if u.get("dateOfJoining"):
                parts.append(f"Joining: {u['dateOfJoining']}")

            safe_data = {k: str(v) for k, v in u.items() if k not in ("password", "_id")}
            docs.append(" | ".join(parts))
            metas.append({
                "source":    "user",
                "user_id":   uid,
                "user_name": name,
                "data":      safe_data,
            })
        return docs, metas

    def _proc_attendances(self, records: list[dict]) -> tuple[list[str], list[dict]]:
        docs, metas = [], []
        log.info("Processing %d attendances…", len(records))
        for a in tqdm(records, desc="Attendances", ncols=80):
            uid      = _sid(a.get("userId"))
            uname    = self.user_map.get(uid, {}).get("name", "Unknown")
            date     = _sdate(a.get("date"))
            pin      = a.get("punchIn",            "N/A")
            pout     = a.get("punchOut")            or "Not punched out"
            wh       = a.get("totalWorkingHours",  "N/A")
            status   = a.get("status",             "Unknown")
            mode     = "Work From Home" if a.get("isWorkFromHome") else "Office"
            loc_type = "N/A"
            try:
                loc_type = (a.get("punchInLocation") or {}).get("type", "N/A")
            except Exception:
                pass

            parts = [
                "Attendance Record",
                f"Employee: {uname}",
                f"Date: {date}",
                f"Status: {status}",
                f"Mode: {mode}",
                f"Punch In: {pin}",
                f"Punch Out: {pout}",
                f"Total Working Hours: {wh}",
                f"Location Type: {loc_type}",
            ]
            safe_data = {k: str(v) for k, v in a.items() if k != "_id"}
            docs.append(" | ".join(parts))
            metas.append({
                "source":    "attendance",
                "user_id":   uid,
                "user_name": uname,
                "date":      date,
                "status":    status,
                "data":      safe_data,
            })
        return docs, metas

    def _proc_leaves(self, leaves: list[dict]) -> tuple[list[str], list[dict]]:
        docs, metas = [], []
        log.info("Processing %d leaves…", len(leaves))
        for lv in tqdm(leaves, desc="Leaves", ncols=80):
            uid        = _sid(lv.get("userId"))
            uname      = self.user_map.get(uid, {}).get("name", "Unknown")
            start      = _sdate(lv.get("startDate"))
            end        = _sdate(lv.get("endDate"))
            leave_type = lv.get("leaveType", "Unknown")
            status     = lv.get("status",    "Unknown")
            reason     = lv.get("reason",    "Not specified")

            parts = [
                "Leave Request",
                f"Employee: {uname}",
                f"Leave Type: {leave_type}",
                f"Status: {status}",
                f"Start: {start}",
                f"End: {end}",
                f"Reason: {reason}",
            ]
            if lv.get("halfDay"):
                parts.append(f"Half Day: {lv['halfDay']}")
            if lv.get("comment"):
                parts.append(f"Comment: {lv['comment']}")

            safe_data = {k: str(v) for k, v in lv.items() if k != "_id"}
            docs.append(" | ".join(parts))
            metas.append({
                "source":     "leave",
                "user_id":    uid,
                "user_name":  uname,
                "leave_type": leave_type,
                "status":     status,
                "start_date": start,
                "end_date":   end,
                "data":       safe_data,
            })
        return docs, metas

    # ── FAISS ─────────────────────────────────────────────────────────────────

    @staticmethod
    def _build_index(emb: np.ndarray) -> faiss.Index:
        dim = emb.shape[1]
        if len(emb) > 100_000:
            quantiser = faiss.IndexFlatL2(dim)
            nlist     = min(int(np.sqrt(len(emb))), 100)
            idx       = faiss.IndexIVFFlat(quantiser, dim, nlist)
            idx.train(emb.astype("float32"))
        else:
            idx = faiss.IndexFlatL2(dim)
        idx.add(emb.astype("float32"))
        return idx

    # ── main entry point ──────────────────────────────────────────────────────

    def ingest(self, model_name: str = DEFAULT_MODEL) -> None:
        t0 = datetime.now()

        log.info("Connecting to MongoDB…")
        try:
            from database import fetch_all_documents
        except Exception as exc:
            raise RuntimeError(f"Cannot import database module: {exc}") from exc

        log.info("Fetching documents…")
        try:
            data = fetch_all_documents()
        except Exception as exc:
            raise RuntimeError(f"MongoDB fetch failed: {exc}") from exc

        users       = data.get("users",       [])
        attendances = data.get("attendances", [])
        leaves      = data.get("leaves",      [])

        log.info("Fetched  users=%d  attendances=%d  leaves=%d",
                 len(users), len(attendances), len(leaves))

        if not any([users, attendances, leaves]):
            raise RuntimeError(
                "No documents returned from MongoDB. "
                "Check DB connection and collection names."
            )

        self._build_user_map(users)
        u_docs,  u_meta  = self._proc_users(users)
        a_docs,  a_meta  = self._proc_attendances(attendances)
        lv_docs, lv_meta = self._proc_leaves(leaves)

        self.documents = u_docs + a_docs + lv_docs
        self.metadatas = u_meta + a_meta + lv_meta

        if not self.documents:
            raise RuntimeError("Zero documents to index after processing.")

        log.info("Total documents: %d", len(self.documents))

        self._load_model(model_name)
        log.info("Encoding documents…")
        assert self.model is not None
        emb = self.model.encode(
            self.documents,
            show_progress_bar=True,
            batch_size=BATCH_SIZE,
            convert_to_numpy=True,
        )
        emb = np.array(emb, dtype="float32")

        log.info("Building FAISS index…")
        index = self._build_index(emb)

        log.info("Saving index to %s…", INDEX_FILE)
        faiss.write_index(index, INDEX_FILE)
        with open(METADATA_FILE, "wb") as f:
            pickle.dump((self.documents, self.metadatas), f)

        dur   = (datetime.now() - t0).total_seconds()
        stats = {
            "ingestion_timestamp": datetime.now().isoformat(),
            "duration_seconds":    round(dur, 2),
            "total_documents":     len(self.documents),
            "users":               len(u_docs),
            "attendances":         len(a_docs),
            "leaves":              len(lv_docs),
            "embedding_dimension": int(emb.shape[1]),
            "model":               model_name,
        }
        with open(STATS_FILE, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)

        log.info("Done!  %d docs indexed in %.1fs", len(self.documents), dur)


# ── public API ────────────────────────────────────────────────────────────────

def ingest_data(model_name: str = DEFAULT_MODEL) -> None:
    DataIngestionEngine().ingest(model_name=model_name)


if __name__ == "__main__":
    ingest_data()
