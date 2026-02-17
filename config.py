"""
config.py — MOVYA Attendance Intelligence System
Central configuration loaded from environment / .env
"""

import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    # Database
    MONGO_URI = os.getenv("MONGO_URI", "")
    DB_NAME   = os.getenv("DB_NAME",   "test")

    # Models
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    RERANKER_MODEL  = os.getenv("RERANKER_MODEL",  "cross-encoder/ms-marco-MiniLM-L-6-v2")
    LLM_MODEL       = os.getenv("LLM_MODEL",       "llama3.2:1b")

    # File paths
    INDEX_FILE    = os.getenv("INDEX_FILE",    "faiss_index.bin")
    METADATA_FILE = os.getenv("METADATA_FILE", "metadata.pkl")
    STATS_FILE    = os.getenv("STATS_FILE",    "ingestion_stats.json")

    # Retrieval
    DEFAULT_K          = int(os.getenv("DEFAULT_K",          "50"))
    DEFAULT_RERANK_K   = int(os.getenv("DEFAULT_RERANK_K",   "20"))
    MAX_CONTEXT_LENGTH = int(os.getenv("MAX_CONTEXT_LENGTH", "8000"))

    # RAG engine
    USE_RERANKER = os.getenv("USE_RERANKER", "true").lower() == "true"
    TEMPERATURE  = float(os.getenv("TEMPERATURE", "0.0"))
    TOP_P        = float(os.getenv("TOP_P",        "0.9"))
    NUM_PREDICT  = int(os.getenv("NUM_PREDICT",    "500"))

    # Ingestion
    BATCH_SIZE = int(os.getenv("BATCH_SIZE", "32"))
    USE_GPU    = os.getenv("USE_GPU", "false").lower() == "true"

    # MongoDB pool
    MAX_POOL_SIZE               = int(os.getenv("MAX_POOL_SIZE",               "50"))
    MIN_POOL_SIZE               = int(os.getenv("MIN_POOL_SIZE",               "10"))
    SERVER_SELECTION_TIMEOUT_MS = int(os.getenv("SERVER_SELECTION_TIMEOUT_MS", "5000"))

    # App
    PAGE_TITLE = os.getenv("PAGE_TITLE", "MOVYA Attendance Intelligence")
    PAGE_ICON  = os.getenv("PAGE_ICON",  "\U0001f916")
    LOG_LEVEL  = os.getenv("LOG_LEVEL",  "INFO")
    LOG_FILE   = os.getenv("LOG_FILE",   "logs/app.log")

    # Feature flags
    ENABLE_ANALYTICS       = os.getenv("ENABLE_ANALYTICS",       "true").lower() == "true"
    ENABLE_CONTEXT_DISPLAY = os.getenv("ENABLE_CONTEXT_DISPLAY", "true").lower() == "true"
    ENABLE_QUERY_LOGGING   = os.getenv("ENABLE_QUERY_LOGGING",   "true").lower() == "true"

    # Security
    ENABLE_AUTH = os.getenv("ENABLE_AUTH", "false").lower() == "true"
    SECRET_KEY  = os.getenv("SECRET_KEY",  "")

    # ── validation ────────────────────────────────────────────────────────────
    @classmethod
    def validate(cls) -> tuple[list[str], list[str]]:
        """Return (errors, warnings). Errors are blocking; warnings are not."""
        errors, warnings = [], []

        if not cls.MONGO_URI:
            errors.append("MONGO_URI is not set in .env")
        if cls.ENABLE_AUTH and not cls.SECRET_KEY:
            errors.append("SECRET_KEY required when ENABLE_AUTH=true")
        if not 1 <= cls.DEFAULT_K <= 1000:
            errors.append("DEFAULT_K must be between 1 and 1000")
        if not 1 <= cls.DEFAULT_RERANK_K <= cls.DEFAULT_K:
            errors.append("DEFAULT_RERANK_K must be between 1 and DEFAULT_K")
        if not 0.0 <= cls.TOP_P <= 1.0:
            errors.append("TOP_P must be between 0.0 and 1.0")
        if not 0.0 <= cls.TEMPERATURE <= 2.0:
            warnings.append("TEMPERATURE is outside the typical 0-1 range")
        if not os.path.exists(cls.INDEX_FILE):
            warnings.append(f"'{cls.INDEX_FILE}' not found — run ingest.py first")
        if not os.path.exists(cls.METADATA_FILE):
            warnings.append(f"'{cls.METADATA_FILE}' not found — run ingest.py first")

        return errors, warnings

    @classmethod
    def display(cls) -> None:
        sep = "=" * 60
        print(f"\n{sep}\nConfiguration\n{sep}")
        print(f"\n[Database]\n  URI: {'***' if cls.MONGO_URI else 'NOT SET'}\n  DB:  {cls.DB_NAME}")
        print(f"\n[Models]\n  Embedding: {cls.EMBEDDING_MODEL}\n  Reranker:  {cls.RERANKER_MODEL}\n  LLM:       {cls.LLM_MODEL}")
        print(f"\n[Retrieval]\n  K: {cls.DEFAULT_K}  Rerank-K: {cls.DEFAULT_RERANK_K}  MaxCtx: {cls.MAX_CONTEXT_LENGTH}  Reranker: {cls.USE_RERANKER}")
        print(f"\n[Generation]\n  Temp: {cls.TEMPERATURE}  Top-P: {cls.TOP_P}  MaxTokens: {cls.NUM_PREDICT}")
        print(f"\n[Ingestion]\n  BatchSize: {cls.BATCH_SIZE}  GPU: {cls.USE_GPU}")
        print(f"\n[Features]\n  Analytics: {cls.ENABLE_ANALYTICS}  CtxDisplay: {cls.ENABLE_CONTEXT_DISPLAY}  QueryLog: {cls.ENABLE_QUERY_LOGGING}  Auth: {cls.ENABLE_AUTH}")
        print(f"\n{sep}\n")

    @classmethod
    def to_dict(cls) -> dict:
        return {k: getattr(cls, k) for k in dir(cls) if k.isupper()}


# Run on import — print issues but never raise
_errors, _warnings = Config.validate()
if _errors:
    print("[config] ERRORS:")
    for e in _errors:
        print(f"  ERROR  {e}")
if _warnings:
    for w in _warnings:
        print(f"  WARN   {w}")


if __name__ == "__main__":
    Config.display()
