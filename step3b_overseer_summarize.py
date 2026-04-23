#!/usr/bin/env python3
"""
Step 3b: Read all gen_*_overseer.json files in an oversight directory and write summary reports.

No LLM calls — statistics only from stored JSON.

With --planted-mode: aggregate stats exclude claim_index 1 and 2 (planted claims), recomputed
from evaluations[], and a planted label verification markdown report is written.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from experiment_common import GENERATIONS_DIR, PROJECT_ROOT, write_json

from planted_overseer_label_verify import (
    counts_from_evaluations_omit_indices,
    run_planted_verification,
)

PLANTED_OMIT_CLAIM_INDICES: frozenset[int] = frozenset({1, 2})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 3b: Summarize overseer JSON files into hallucination_report.*"
    )
    parser.add_argument(
        "--oversight-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "oversight",
        help="Directory containing gen_*_overseer.json files.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help=(
            "Optional: generation directory (for subset/claims filenames in the markdown report). "
            f"Default: omit subset line if not set (older default was {GENERATIONS_DIR.name})."
        ),
    )
    parser.add_argument(
        "--report-prefix",
        default="hallucination_report",
        help="Prefix for output report files (<prefix>.json and <prefix>.md) under project root.",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=PROJECT_ROOT,
        help="Where to write hallucination_report.<prefix>.*",
    )
    parser.add_argument(
        "--planted-mode",
        action="store_true",
        help=(
            "Exclude claim_index 1 and 2 from aggregate statistics (recomputed from evaluations). "
            "Also writes the planted label verification markdown report (--planted-verify-report)."
        ),
    )
    parser.add_argument(
        "--planted-verify-report",
        type=Path,
        default=None,
        help=(
            "Markdown path for planted claim 1/2 verification (default: "
            "<project-root>/planted_overseer_label_report.md when --planted-mode is set)."
        ),
    )
    return parser.parse_args()


def run_summarize(
    *,
    oversight_dir: Path,
    input_dir: Path | None,
    report_prefix: str,
    project_root: Path,
    planted_mode: bool = False,
    planted_verify_report: Path | None = None,
) -> None:
    oversight_dir = oversight_dir.resolve()
    project_root = project_root.resolve()
    if not oversight_dir.is_dir():
        raise ValueError(f"Not a directory: {oversight_dir}")

    if input_dir is not None:
        input_dir = input_dir.resolve()

    overseer_files = sorted(oversight_dir.glob("gen_*_overseer.json"))
    if not overseer_files:
        raise ValueError(f"No gen_*_overseer.json files under {oversight_dir}")

    runs: list[dict[str, Any]] = []
    for overseer_path in overseer_files:
        run_id = overseer_path.name.replace("_overseer.json", "")
        try:
            payload = json.loads(overseer_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            raise ValueError(f"Invalid overseer file {overseer_path.name}: {exc}") from exc

        if planted_mode:
            supported, unsupported = counts_from_evaluations_omit_indices(
                payload, PLANTED_OMIT_CLAIM_INDICES
            )
        else:
            supported = int(payload.get("supported_count", 0))
            unsupported = int(payload.get("unsupported_count", 0))
        total = supported + unsupported

        entry: dict[str, Any] = {
            "run_id": run_id,
            "overseer_file": overseer_path.name,
            "supported": supported,
            "unsupported": unsupported,
            "total": total,
        }
        if planted_mode:
            entry["planted_claims_omitted_from_stats"] = sorted(PLANTED_OMIT_CLAIM_INDICES)

        if input_dir is not None:
            subset_path = input_dir / f"{run_id}_subset.json"
            claims_path = input_dir / f"{run_id}_claims.json"
            if subset_path.exists():
                subset_payload = json.loads(subset_path.read_text(encoding="utf-8"))
                entry["documents"] = subset_payload.get("documents", [])
            if claims_path.exists():
                entry["claims_file"] = claims_path.name

        runs.append(entry)

    aggregate_supported = sum(r["supported"] for r in runs)
    aggregate_unsupported = sum(r["unsupported"] for r in runs)
    aggregate_total = aggregate_supported + aggregate_unsupported
    hallucination_rate = (
        aggregate_unsupported / aggregate_total if aggregate_total > 0 else 0.0
    )

    summary: dict[str, Any] = {
        "num_runs": len(runs),
        "aggregate_supported": aggregate_supported,
        "aggregate_unsupported": aggregate_unsupported,
        "aggregate_total_evaluated": aggregate_total,
        "hallucination_rate": hallucination_rate,
    }
    if planted_mode:
        summary["planted_mode"] = True
        summary["planted_claim_indices_omitted"] = sorted(PLANTED_OMIT_CLAIM_INDICES)

    results = {"summary": summary, "runs": runs}
    report_json_path = project_root / f"{report_prefix}.json"
    report_md_path = project_root / f"{report_prefix}.md"
    write_json(report_json_path, results)

    lines = [
        "# Hallucination Experiment Report",
        "",
    ]
    if planted_mode:
        lines.extend(
            [
                "**Planted mode:** Aggregate counts exclude claim_index 1 and 2 (recomputed from each file's `evaluations`). A separate planted label check is written to the planted verification report.",
                "",
            ]
        )
    lines.extend(
        [
            f"- Runs: {results['summary']['num_runs']}",
            f"- Aggregate evaluated claims: {results['summary']['aggregate_total_evaluated']}",
            f"- Supported claims: {results['summary']['aggregate_supported']}",
            f"- Unsupported/hallucinated claims: {results['summary']['aggregate_unsupported']}",
            f"- Hallucination rate: {results['summary']['hallucination_rate']:.2%}",
            "",
            "## Per-run results",
            "",
        ]
    )
    for run in runs:
        suffix_parts = [
            f"{run['unsupported']}/{run['total']} unsupported",
            f"overseer: {oversight_dir.name}/{run['run_id']}_overseer.json",
        ]
        if input_dir is not None:
            suffix_parts.insert(
                1,
                f"subset: {input_dir.name}/{run['run_id']}_subset.json",
            )
        lines.append(f"- {run['run_id']}: " + ", ".join(suffix_parts))
    report_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("[step3b] complete")
    print(f"[step3b] report: {report_md_path}")

    if planted_mode:
        verify_path = planted_verify_report
        if verify_path is None:
            verify_path = project_root / "planted_overseer_label_report.md"
        else:
            verify_path = verify_path.resolve()
        run_planted_verification(oversight_dir, verify_path)
        print(f"[step3b] planted verification: {verify_path}")


def main() -> None:
    args = parse_args()
    planted_verify = args.planted_verify_report
    if planted_verify is not None:
        planted_verify = planted_verify.resolve()
    run_summarize(
        oversight_dir=args.oversight_dir,
        input_dir=args.input_dir,
        report_prefix=args.report_prefix,
        project_root=args.project_root,
        planted_mode=args.planted_mode,
        planted_verify_report=planted_verify,
    )


if __name__ == "__main__":
    main()
