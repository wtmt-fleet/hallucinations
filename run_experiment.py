#!/usr/bin/env python3
"""
Legacy wrapper.

Use the stage scripts directly:
  - step1_generate_corpus.py
  - step2_generate_summaries.py
  - step3_overseer_verify.py (or step3a_overseer_llm.py then step3b_overseer_summarize.py)
"""

import subprocess
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent
    scripts = [
        "step1_generate_corpus.py",
        "step2_generate_summaries.py",
        "step3_overseer_verify.py",
    ]
    for script in scripts:
        print(f"[run_experiment] running {script}")
        subprocess.run([sys.executable, str(root / script)], check=True)
    print("[run_experiment] complete")


if __name__ == "__main__":
    main()
