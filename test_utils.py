"""
test_utils.py — Test and benchmark suite for MOVYA Attendance Intelligence
Usage:
    python test_utils.py               # full suite
    python test_utils.py --db-only     # database tests only
    python test_utils.py --rag-only    # RAG engine init only
    python test_utils.py --benchmark   # query benchmark
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime

from database    import fetch_all_documents, test_connection
from rag_engine  import RAGEngine

_SEP = "=" * 60


def _header(title: str) -> None:
    print(f"\n{_SEP}\n{title}\n{_SEP}")


# ── individual tests ──────────────────────────────────────────────────────────

def test_database_connection() -> bool:
    _header("Database Connection")
    t0     = time.time()
    result = test_connection()
    elapsed = time.time() - t0
    status  = "✅ OK" if result else "❌ FAILED"
    print(f"{status}  ({elapsed:.2f}s)")
    return result


def test_data_fetch() -> bool:
    _header("Data Fetch")
    try:
        t0      = time.time()
        data    = fetch_all_documents()
        elapsed = time.time() - t0
        print(f"✅ Fetched in {elapsed:.2f}s")
        for key, docs in data.items():
            print(f"   {key}: {len(docs)}")
        return True
    except Exception as exc:
        print(f"❌ Failed: {exc}")
        return False


def test_rag_engine() -> RAGEngine | None:
    _header("RAG Engine")
    try:
        t0      = time.time()
        engine  = RAGEngine()
        elapsed = time.time() - t0
        stats   = engine.get_statistics()
        print(f"✅ Initialized in {elapsed:.2f}s")
        for k, v in stats.items():
            print(f"   {k}: {v}")
        return engine
    except Exception as exc:
        print(f"❌ Failed: {exc}")
        return None


def benchmark_queries(engine: RAGEngine, queries: list[str]) -> list[dict]:
    _header("Query Benchmark")
    results: list[dict] = []

    for i, q in enumerate(queries, 1):
        print(f"\nQ{i}: {q}")
        try:
            t0            = time.time()
            response, ctx = engine.query(q)
            elapsed       = time.time() - t0
            results.append({
                "query":           q,
                "response_time":   elapsed,
                "context_count":   len(ctx),
                "response_length": len(response),
                "success":         True,
            })
            print(f"   ⏱  {elapsed:.2f}s  |  docs: {len(ctx)}  |  chars: {len(response)}")
        except Exception as exc:
            results.append({"query": q, "error": str(exc), "success": False})
            print(f"   ❌ {exc}")

    # Summary
    ok  = [r for r in results if r["success"]]
    _header("Benchmark Summary")
    print(f"Successful: {len(ok)}/{len(queries)}")
    if ok:
        avg_t   = sum(r["response_time"]  for r in ok) / len(ok)
        avg_ctx = sum(r["context_count"]  for r in ok) / len(ok)
        print(f"Avg time:   {avg_t:.2f}s")
        print(f"Avg ctx:    {avg_ctx:.1f} docs")

    return results


def save_results(results: list[dict], filename: str = "benchmark_results.json") -> None:
    output = {
        "timestamp": datetime.now().isoformat(),
        "results":   results,
        "summary": {
            "total":      len(results),
            "successful": sum(1 for r in results if r.get("success")),
            "failed":     sum(1 for r in results if not r.get("success")),
        },
    }
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"\n📊 Results saved to {filename}")


# ── full suite ────────────────────────────────────────────────────────────────

_DEFAULT_QUERIES = [
    "Show me today's attendance",
    "Who was absent yesterday?",
    "List all pending leave requests",
    "What is the role of the first user?",
    "Calculate total working hours this week",
    "Show all active employees",
    "Who has the most leaves?",
]


def run_full_suite() -> None:
    print("\n╔══════════════════════════════════════════════════════════╗")
    print("║          MOVYA ATTENDANCE LLM — TEST SUITE              ║")
    print("╚══════════════════════════════════════════════════════════╝")

    if not test_database_connection():
        print("\n❌ Database unreachable — aborting.")
        return
    if not test_data_fetch():
        print("\n❌ Data fetch failed — aborting.")
        return

    engine = test_rag_engine()
    if not engine:
        print("\n❌ RAG Engine init failed — aborting.")
        return

    results = benchmark_queries(engine, _DEFAULT_QUERIES)
    save_results(results)
    print(f"\n{_SEP}\n✅ All tests complete!\n{_SEP}")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MOVYA test & benchmark suite")
    parser.add_argument("--db-only",   action="store_true", help="DB tests only")
    parser.add_argument("--rag-only",  action="store_true", help="RAG engine init only")
    parser.add_argument("--benchmark", action="store_true", help="Query benchmark")
    args = parser.parse_args()

    if args.db_only:
        test_database_connection()
        test_data_fetch()
    elif args.rag_only:
        test_rag_engine()
    elif args.benchmark:
        eng = test_rag_engine()
        if eng:
            save_results(benchmark_queries(eng, _DEFAULT_QUERIES[:3]))
    else:
        run_full_suite()
