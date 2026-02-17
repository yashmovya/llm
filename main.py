"""
main.py — MOVYA Attendance Intelligence System entry point
Usage:
    python main.py               # interactive menu
    python main.py --ingest      # run ingestion only
    python main.py --launch      # launch Streamlit only
    python main.py --full        # ingest then launch
    python main.py --check       # environment check
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys

from database import test_connection
from ingest   import ingest_data

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

_BANNER = """
╔══════════════════════════════════════════════════════════╗
║                                                          ║
║        MOVYA ATTENDANCE INTELLIGENCE SYSTEM             ║
║                   Version 2.0                           ║
║                                                          ║
║   AI-Powered Attendance & Leave Management with RAG     ║
║                                                          ║
╚══════════════════════════════════════════════════════════╝
"""


# ── helpers ───────────────────────────────────────────────────────────────────

def _print_banner() -> None:
    print(_BANNER)


def _check_environment() -> list[str]:
    """Return a list of issue strings (empty = all good)."""
    issues: list[str] = []

    if not os.path.exists(".env"):
        issues.append("❌  .env file not found")
    else:
        logger.info("✅  .env file found")

    if test_connection():
        logger.info("✅  Database connection OK")
    else:
        issues.append("❌  Database connection failed — check MONGO_URI")

    for fname, label in [("faiss_index.bin", "FAISS index"), ("metadata.pkl", "Metadata file")]:
        if not os.path.exists(fname):
            issues.append(f"⚠️   {label} missing — run ingestion first")
        else:
            logger.info("✅  %s found", label)

    return issues


def _run_ingestion(force: bool = False) -> bool:
    if os.path.exists("faiss_index.bin") and not force:
        logger.info("Index files already exist.")
        choice = input("Re-ingest? This overwrites the existing index. (y/n): ").strip().lower()
        if choice != "y":
            logger.info("Skipping ingestion.")
            return True

    logger.info("Starting ingestion…")
    try:
        ingest_data()
        logger.info("✅  Ingestion complete!")
        return True
    except Exception as exc:
        logger.error("❌  Ingestion failed: %s", exc)
        return False


def _launch_streamlit() -> None:
    logger.info("Launching Streamlit UI…")
    try:
        subprocess.run(["streamlit", "run", "app.py"], check=True)
    except KeyboardInterrupt:
        logger.info("Shutting down…")
    except FileNotFoundError:
        logger.error("Streamlit not found — run: pip install streamlit")
    except Exception as exc:
        logger.error("Launch error: %s", exc)


def _show_status() -> None:
    print("\n📊 SYSTEM STATUS")
    print("=" * 60)
    issues = _check_environment()
    if not issues:
        print("✅  All systems operational!")
    else:
        for issue in issues:
            print(f"  {issue}")

    if os.path.exists("faiss_index.bin"):
        size_mb = os.path.getsize("faiss_index.bin") / (1024 * 1024)
        print(f"\n📦 Index size: {size_mb:.2f} MB")

    if os.path.exists("ingestion_stats.json"):
        with open("ingestion_stats.json") as f:
            stats = json.load(f)
        print(f"📚 Total documents: {stats.get('total_documents', 'N/A')}")
        print(f"⏱️  Last ingestion:  {stats.get('ingestion_timestamp', 'N/A')}")
    print("=" * 60)


# ── interactive mode ──────────────────────────────────────────────────────────

def _interactive() -> None:
    _print_banner()

    print("\n🔍 Checking environment…")
    issues = _check_environment()
    if issues:
        print("\n⚠️  Issues detected:")
        for issue in issues:
            print(f"  {issue}")

    while True:
        print("\n" + "=" * 60)
        print("MAIN MENU")
        print("=" * 60)
        print("1.  🔄 Run Data Ingestion")
        print("2.  🚀 Launch Streamlit Application")
        print("3.  🔧 Ingest & Launch")
        print("4.  🔍 Test Database Connection")
        print("5.  📊 View System Status")
        print("6.  🚪 Exit")
        print("=" * 60)

        choice = input("\nChoice (1-6): ").strip()

        if choice == "1":
            _run_ingestion()

        elif choice == "2":
            if not os.path.exists("faiss_index.bin"):
                print("\n❌  Index not found. Run ingestion first (option 1 or 3).")
            else:
                _launch_streamlit()
                break

        elif choice == "3":
            if _run_ingestion():
                _launch_streamlit()
                break

        elif choice == "4":
            print("\n🔍 Testing database connection…")
            print("✅  OK!" if test_connection() else "❌  Failed!")

        elif choice == "5":
            _show_status()

        elif choice == "6":
            print("\n👋 Goodbye!")
            break

        else:
            print("\n❌  Invalid choice — enter 1-6.")


# ── CLI entrypoint ────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="MOVYA Attendance Intelligence System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--ingest", action="store_true", help="Run data ingestion")
    parser.add_argument("--launch", action="store_true", help="Launch Streamlit app")
    parser.add_argument("--full",   action="store_true", help="Ingest then launch")
    parser.add_argument("--check",  action="store_true", help="Check environment")
    parser.add_argument("--force",  action="store_true", help="Force re-ingest without prompt")
    args = parser.parse_args()

    if args.check:
        _print_banner()
        issues = _check_environment()
        if not issues:
            print("\n✅  All systems operational!")
        else:
            print("\n⚠️  Issues:")
            for issue in issues:
                print(f"  {issue}")
        return

    if args.ingest:
        _print_banner()
        _run_ingestion(force=args.force)
        return

    if args.launch:
        _print_banner()
        if not os.path.exists("faiss_index.bin"):
            logger.error("Index not found. Run: python main.py --ingest")
            return
        _launch_streamlit()
        return

    if args.full:
        _print_banner()
        if _run_ingestion(force=args.force):
            _launch_streamlit()
        return

    _interactive()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 Interrupted. Goodbye!")
        sys.exit(0)
    except Exception as exc:
        logger.error("Unexpected error: %s", exc)
        sys.exit(1)
