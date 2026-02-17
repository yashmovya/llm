"""
loggers.py — Logging setup for MOVYA Attendance Intelligence
"""

from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler

_LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
_LOG_FILE  = os.getenv("LOG_FILE",  "logs/app.log")


def setup_logging() -> None:
    os.makedirs(os.path.dirname(_LOG_FILE), exist_ok=True)

    fmt = logging.Formatter(
        "%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root = logging.getLogger()
    root.setLevel(getattr(logging, _LOG_LEVEL.upper(), logging.INFO))

    if not root.handlers:
        ch = logging.StreamHandler()
        ch.setFormatter(fmt)
        root.addHandler(ch)

    try:
        fh = RotatingFileHandler(_LOG_FILE, maxBytes=5_000_000, backupCount=3)
        fh.setFormatter(fmt)
        root.addHandler(fh)
    except Exception:
        pass


setup_logging()
