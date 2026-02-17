"""
demo_memory.py — Demonstrate conversational memory in the RAG engine
Run after initialising the index: python demo_memory.py
"""

from __future__ import annotations

from rag_engine import RAGEngine

_SEP = "=" * 70


def _ask(engine: RAGEngine, query: str, label: str, use_memory: bool = True) -> None:
    print(f"\n[{label}] {query}")
    response, _ = engine.query(query, use_conversation_context=use_memory)
    print(f"       {response[:220]}{'…' if len(response) > 220 else ''}")
    person = engine.context_entities.get("last_mentioned_person")
    if person:
        print(f"       💭 Remembering: {person}")


def demo() -> None:
    print(f"\n{_SEP}\nCONVERSATION MEMORY DEMO\n{_SEP}\n")

    print("Initialising RAG Engine…")
    engine = RAGEngine()
    print("✅ Ready!\n")

    # ── Test 1: Pronoun resolution ────────────────────────────────────────────
    print(f"\n{_SEP}\nTEST 1: Pronoun Resolution\n{_SEP}")
    for i, q in enumerate([
        "Who is Yash Parmar?",
        "What's his email?",
        "What's his designation?",
        "How many hours did he work on 13/02/2026?",
    ], 1):
        _ask(engine, q, f"Q{i}")

    engine.clear_conversation_history()

    # ── Test 2: Follow-up questions ───────────────────────────────────────────
    print(f"\n{_SEP}\nTEST 2: Follow-up Questions\n{_SEP}")
    for i, q in enumerate([
        "Show me Abhi's attendance for 13/02/2026",
        "What about the punch out time?",
        "Calculate total working hours",
    ], 1):
        _ask(engine, q, f"Q{i}")

    engine.clear_conversation_history()

    # ── Test 3: Context switching ─────────────────────────────────────────────
    print(f"\n{_SEP}\nTEST 3: Context Switching\n{_SEP}")
    for i, q in enumerate([
        "Who is Yash Parmar?",
        "Who is Abhi?",
        "What's his role?",   # should resolve to Abhi (most recent)
    ], 1):
        _ask(engine, q, f"Q{i}")

    # ── Test 4: Without memory (comparison) ───────────────────────────────────
    print(f"\n{_SEP}\nTEST 4: Without Memory (comparison)\n{_SEP}")
    _ask(engine, "Who is Yash Parmar?",   "Q1", use_memory=False)
    _ask(engine, "What's his email?",     "Q2", use_memory=False)
    print("       ⚠️  Without memory, 'his' cannot be resolved.")

    print(f"\n{_SEP}\nDEMO COMPLETE\n{_SEP}")
    print("""
Summary:
  ✅ With memory — pronouns resolve correctly across turns
  ✅ Context switches to the most recently mentioned person
  ❌ Without memory — pronouns cannot be resolved
    """)


if __name__ == "__main__":
    try:
        demo()
    except Exception as exc:
        print(f"\n❌ Demo error: {exc}")
        print("\nEnsure:")
        print("  1. ingest.py has been run (faiss_index.bin exists)")
        print("  2. Ollama is running with llama3.2:1b")
        print("  3. MongoDB connection is available")
