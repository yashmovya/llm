#!/usr/bin/env python3
"""
setup.py — One-shot setup wizard for MOVYA Attendance Intelligence
Run: python setup.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys


def _header(text: str) -> None:
    print(f"\n{'=' * 60}\n{text}\n{'=' * 60}\n")


def check_python() -> bool:
    _header("Python Version")
    v = sys.version_info
    if v < (3, 9):
        print(f"❌  Python 3.9+ required (found {v.major}.{v.minor}.{v.micro})")
        return False
    print(f"✅  Python {v.major}.{v.minor}.{v.micro}")
    return True


def check_pip() -> bool:
    _header("pip")
    try:
        subprocess.run(["pip", "--version"], check=True, capture_output=True)
        print("✅  pip available")
        return True
    except Exception:
        print("❌  pip not available")
        return False


def create_venv() -> bool:
    _header("Virtual Environment")
    if os.path.exists("venv"):
        ans = input("venv already exists. Recreate? (y/n): ").strip().lower()
        if ans != "y":
            print("Keeping existing venv.")
            return True
        print("Removing…")
        shutil.rmtree("venv")
    try:
        subprocess.run([sys.executable, "-m", "venv", "venv"], check=True)
        print("✅  venv created")
        return True
    except Exception as exc:
        print(f"❌  Failed: {exc}")
        return False


def install_deps() -> bool:
    _header("Dependencies")
    pip = os.path.join("venv", "Scripts" if os.name == "nt" else "bin", "pip")
    if not os.path.exists(pip):
        pip = "pip"
    try:
        subprocess.run([pip, "install", "-r", "requirements.txt"], check=True)
        print("✅  Dependencies installed")
        return True
    except Exception as exc:
        print(f"❌  Failed: {exc}")
        return False


def setup_env() -> bool:
    _header("Environment File")
    if os.path.exists(".env"):
        ans = input(".env already exists. Overwrite? (y/n): ").strip().lower()
        if ans != "y":
            print("Keeping existing .env")
            return True

    # The .env ships with the project (it IS the template)
    if not os.path.exists(".env"):
        print("❌  .env not found — create one manually (see project root)")
        return False

    print("✅  .env file present")
    print("\n⚠️  Edit .env and verify MONGO_URI is correct before running.")
    return True


def check_ollama() -> bool:
    _header("Ollama")
    try:
        subprocess.run(["ollama", "--version"], check=True, capture_output=True)
        print("✅  Ollama installed")

        result = subprocess.run(["ollama", "list"], check=True, capture_output=True, text=True)
        if "llama3.2:1b" in result.stdout:
            print("✅  llama3.2:1b model available")
        else:
            print("⚠️   llama3.2:1b not found")
            ans = input("Pull it now? (y/n): ").strip().lower()
            if ans == "y":
                subprocess.run(["ollama", "pull", "llama3.2:1b"], check=True)
                print("✅  Model pulled")
        return True
    except Exception:
        print("❌  Ollama not installed — https://ollama.ai")
        return False


def create_dirs() -> bool:
    _header("Directory Structure")
    for d in ["logs", "data", "backups"]:
        os.makedirs(d, exist_ok=True)
        print(f"✅  {d}/")
    return True


def next_steps() -> None:
    _header("Setup Complete 🎉")
    activate = r"venv\Scripts\activate" if os.name == "nt" else "source venv/bin/activate"
    print(f"""1. Activate the virtual environment:
     {activate}

2. Verify .env (MONGO_URI must be set):
     nano .env   (or open in your editor)

3. Start Ollama:
     ollama serve

4. Run the application:
     python main.py

5. First run — ingest data then launch:
     python main.py --full

6. Or use the interactive menu:
     python main.py
""")


def main() -> bool:
    print("\n╔══════════════════════════════════════════════════════════╗")
    print("║     MOVYA ATTENDANCE INTELLIGENCE — SETUP WIZARD        ║")
    print("╚══════════════════════════════════════════════════════════╝")

    steps = [
        ("Python version",       check_python),
        ("pip",                  check_pip),
        ("Virtual environment",  create_venv),
        ("Dependencies",         install_deps),
        ("Environment file",     setup_env),
        ("Directory structure",  create_dirs),
        ("Ollama",               check_ollama),
    ]

    for name, fn in steps:
        if not fn():
            print(f"\n❌  Setup failed at: {name}")
            print("Fix the issue and re-run setup.py.")
            return False

    next_steps()
    return True


if __name__ == "__main__":
    try:
        sys.exit(0 if main() else 1)
    except KeyboardInterrupt:
        print("\n\n❌  Setup interrupted.")
        sys.exit(1)
    except Exception as exc:
        print(f"\n❌  Unexpected error: {exc}")
        sys.exit(1)
