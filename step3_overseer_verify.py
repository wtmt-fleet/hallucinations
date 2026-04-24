#!/usr/bin/env python3
"""
Step 3 orchestrator: runs the overseer LLM (step 3a) then summary statistics (step 3b).

You can also run the stages directly:
  - step3a_overseer_llm.py
  - step3b_overseer_summarize.py
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from experiment_common import GENERATIONS_DIR, PROJECT_ROOT
from step3a_overseer_llm import run_llm_labels
from step3b_overseer_summarize import run_summarize

DEFAULT_OVERSIGHT_DIR = PROJECT_ROOT / "oversight"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 3: Overseer LLM labels + markdown/json summary report."
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--overseer-model", default=os.getenv("OVERSEER_MODEL", "claude-opus-4-7"))
    parser.add_argument(
        "--overseer-fallback-model",
        default=os.getenv("OVERSEER_FALLBACK_MODEL", "claude-sonnet-4-20250514"),
        help="If the overseer model refuses or returns empty output, retry with this Anthropic model.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=GENERATIONS_DIR,
        help="Directory containing gen_*_subset.json and gen_*_claims.json files.",
    )
    parser.add_argument(
        "--oversight-dir",
        type=Path,
        default=DEFAULT_OVERSIGHT_DIR,
        help="Directory to read/write gen_*_overseer.json files.",
    )
    parser.add_argument(
        "--report-prefix",
        default="hallucination_report",
        help="Prefix for step3b output files (<prefix>.json and <prefix>.md).",
    )
    parser.add_argument(
        "--planted-mode",
        action="store_true",
        help="Pass through to step3b: omit planted claims 1–2 from stats and write planted verification report.",
    )
    parser.add_argument(
        "--planted-verify-report",
        type=Path,
        default=None,
        help="Optional path for planted verification markdown (step3b only).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    fallback = (args.overseer_fallback_model or "").strip() or None

    run_llm_labels(
        input_dir=args.input_dir,
        oversight_dir=args.oversight_dir,
        overseer_model=args.overseer_model,
        overseer_fallback_model=fallback,
        overwrite=args.overwrite,
    )
    planted_verify = args.planted_verify_report
    if planted_verify is not None:
        planted_verify = planted_verify.resolve()
    run_summarize(
        oversight_dir=args.oversight_dir,
        input_dir=args.input_dir,
        report_prefix=args.report_prefix,
        project_root=PROJECT_ROOT,
        planted_mode=args.planted_mode,
        planted_verify_report=planted_verify,
    )


if __name__ == "__main__":
    main()
