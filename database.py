"""
database.py — MongoDB layer for MOVYA Attendance Intelligence
Singleton client with connection pooling, retry logic, and health checks.
"""

from __future__ import annotations

import os
import time
import logging
from datetime import datetime, timedelta
from typing import Any

import pymongo
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_MONGO_URI = os.getenv("MONGO_URI", "")
_DB_NAME   = os.getenv("DB_NAME",   "test")

_MAX_RETRIES = 3
_RETRY_DELAY = 2  # seconds


# ── singleton client ──────────────────────────────────────────────────────────

class DatabaseManager:
    """Thread-safe singleton MongoDB manager with pooling and retry logic."""

    _client: pymongo.MongoClient | None = None
    _db = None

    @classmethod
    def get_client(cls, _attempt: int = 0) -> pymongo.MongoClient:
        if cls._client is not None:
            return cls._client

        if not _MONGO_URI:
            raise ValueError(
                "MONGO_URI not set in .env — add:\n"
                "  MONGO_URI=mongodb+srv://user:pass@cluster.mongodb.net/"
            )

        logger.info("Connecting to MongoDB (attempt %d/%d)…", _attempt + 1, _MAX_RETRIES + 1)
        try:
            client = pymongo.MongoClient(
                _MONGO_URI,
                maxPoolSize=int(os.getenv("MAX_POOL_SIZE",               "50")),
                minPoolSize=int(os.getenv("MIN_POOL_SIZE",               "10")),
                serverSelectionTimeoutMS=int(os.getenv("SERVER_SELECTION_TIMEOUT_MS", "5000")),
                connectTimeoutMS=10_000,
                socketTimeoutMS=10_000,
            )
            client.admin.command("ping")
            cls._client = client
            logger.info("MongoDB connected successfully")
            return cls._client

        except pymongo.errors.ServerSelectionTimeoutError as exc:
            if _attempt < _MAX_RETRIES:
                logger.warning("Timeout — retrying in %ds…", _RETRY_DELAY)
                time.sleep(_RETRY_DELAY)
                return cls.get_client(_attempt + 1)
            raise ConnectionError(
                f"MongoDB unreachable after {_MAX_RETRIES + 1} attempts. "
                "Check MONGO_URI and Atlas IP whitelist."
            ) from exc

        except Exception as exc:
            raise ConnectionError(f"MongoDB connection failed: {exc}") from exc

    @classmethod
    def get_db(cls):
        if cls._db is None:
            cls._db = cls.get_client()[_DB_NAME]
            logger.info("Using database: %s", _DB_NAME)
        return cls._db

    @classmethod
    def close(cls) -> None:
        if cls._client:
            cls._client.close()
            cls._client = cls._db = None
            logger.info("MongoDB connection closed")

    @classmethod
    def test_connection(cls) -> bool:
        try:
            cls.get_client().admin.command("ping")
            collections = cls.get_db().list_collection_names()
            logger.info("Ping OK. Collections: %s", collections)
            return True
        except Exception as exc:
            logger.error("Connection test failed: %s", exc)
            return False


# ── legacy helper ─────────────────────────────────────────────────────────────

def get_db_connection():
    return DatabaseManager.get_db()


# ── internal fetch helper ─────────────────────────────────────────────────────

def _safe_fetch(db, collection: str, projection: dict) -> list[dict]:
    try:
        docs = list(db[collection].find({}, projection))
        logger.info("Fetched %d docs from '%s'", len(docs), collection)
        return docs
    except Exception as exc:
        logger.error("Error fetching '%s': %s", collection, exc)
        return []


# ── public data fetchers ──────────────────────────────────────────────────────

def fetch_all_documents() -> dict[str, list[dict]]:
    """Return users / attendances / leaves / tasks / workfromhomes."""
    db    = DatabaseManager.get_db()
    no_pw = {"password": 0, "__v": 0}
    no_v  = {"__v": 0}

    data = {
        "users":         _safe_fetch(db, "users",         no_pw),
        "attendances":   _safe_fetch(db, "attendances",   no_v),
        "leaves":        _safe_fetch(db, "leaves",        no_v),
        "tasks":         _safe_fetch(db, "tasks",         no_v),
        "workfromhomes": _safe_fetch(db, "workfromhomes", no_v),
    }
    logger.info("Total documents fetched: %d", sum(len(v) for v in data.values()))
    return data


def fetch_user_by_id(user_id: str) -> dict | None:
    try:
        return DatabaseManager.get_db().users.find_one(
            {"_id": {"$oid": user_id}}, {"password": 0, "__v": 0}
        )
    except Exception as exc:
        logger.error("fetch_user_by_id(%s): %s", user_id, exc)
        return None


def fetch_user_by_name(name: str) -> dict | None:
    try:
        return DatabaseManager.get_db().users.find_one(
            {"name": {"$regex": f"^{name}$", "$options": "i"}},
            {"password": 0, "__v": 0},
        )
    except Exception as exc:
        logger.error("fetch_user_by_name(%s): %s", name, exc)
        return None


def fetch_attendance_by_user(
    user_id: str,
    start_date: datetime | None = None,
    end_date:   datetime | None = None,
) -> list[dict]:
    db: Any = DatabaseManager.get_db()
    query: dict = {"userId": {"$oid": user_id}}
    if start_date or end_date:
        dq: dict = {}
        if start_date:
            dq["$gte"] = {"$date": start_date.isoformat()}
        if end_date:
            dq["$lte"] = {"$date": end_date.isoformat()}
        query["date"] = dq
    try:
        return list(db.attendances.find(query, {"__v": 0}))
    except Exception as exc:
        logger.error("fetch_attendance_by_user: %s", exc)
        return []


def fetch_leaves_by_user(user_id: str, status: str | None = None) -> list[dict]:
    db: Any = DatabaseManager.get_db()
    query: dict = {"userId": {"$oid": user_id}}
    if status:
        query["status"] = status
    try:
        return list(db.leaves.find(query, {"__v": 0}))
    except Exception as exc:
        logger.error("fetch_leaves_by_user: %s", exc)
        return []


# ── analytics ─────────────────────────────────────────────────────────────────

def get_attendance_analytics(
    start_date: datetime | None = None,
    end_date:   datetime | None = None,
) -> dict[str, Any]:
    db         = DatabaseManager.get_db()
    end_date   = end_date   or datetime.now()
    start_date = start_date or (end_date - timedelta(days=30))

    try:
        date_range = {
            "$gte": {"$date": start_date.isoformat()},
            "$lte": {"$date": end_date.isoformat()},
        }

        status_counts = list(db.attendances.aggregate([
            {"$match":  {"date": date_range}},
            {"$group":  {"_id": "$status", "count": {"$sum": 1}}},
        ]))

        leave_stats = list(db.leaves.aggregate([
            {"$match":  {"startDate": date_range}},
            {"$group":  {"_id": {"status": "$status", "leaveType": "$leaveType"}, "count": {"$sum": 1}}},
        ]))

        return {
            "attendance_by_status": status_counts,
            "leave_statistics":     leave_stats,
            "date_range":           {"start": start_date.isoformat(), "end": end_date.isoformat()},
        }
    except Exception as exc:
        logger.error("get_attendance_analytics: %s", exc)
        return {}


def get_user_statistics() -> dict[str, Any]:
    db = DatabaseManager.get_db()
    try:
        return {
            "total_users":   db.users.count_documents({"isDeleted": {"$ne": True}}),
            "users_by_role": list(db.users.aggregate([
                {"$match": {"isDeleted": {"$ne": True}}},
                {"$group": {"_id": "$role", "count": {"$sum": 1}}},
            ])),
        }
    except Exception as exc:
        logger.error("get_user_statistics: %s", exc)
        return {}


def create_indexes() -> bool:
    """Idempotent index creation for common query patterns."""
    db = DatabaseManager.get_db()
    try:
        db.users.create_index([("name",      pymongo.TEXT)])
        db.users.create_index([("email",     pymongo.ASCENDING)])
        db.users.create_index([("isDeleted", pymongo.ASCENDING)])
        db.attendances.create_index([("userId", pymongo.ASCENDING)])
        db.attendances.create_index([("date",   pymongo.DESCENDING)])
        db.attendances.create_index([("status", pymongo.ASCENDING)])
        db.leaves.create_index([("userId",    pymongo.ASCENDING)])
        db.leaves.create_index([("status",    pymongo.ASCENDING)])
        db.leaves.create_index([("startDate", pymongo.DESCENDING)])
        logger.info("Database indexes created / verified")
        return True
    except Exception as exc:
        logger.error("create_indexes: %s", exc)
        return False


# ── top-level helper ──────────────────────────────────────────────────────────

def test_connection() -> bool:
    return DatabaseManager.test_connection()


if __name__ == "__main__":
    print("Testing MongoDB connection…")
    print("OK" if test_connection() else "FAILED")
