#!/usr/bin/env python3
"""
Step 3a: Call the overseer LLM for each generation run and write gen_*_overseer.json.

Does not compute aggregate reports — use step3b_overseer_summarize.py for that.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from experiment_common import (
    CORPUS_DIR,
    GENERATIONS_DIR,
    OVERSEER_PROMPT_PATH,
    get_clients,
    model_json_completion,
    read_text,
    write_json,
)


def build_overseer_prompt(
    base_prompt: str,
    selected_docs: list[Path],
    claims_payload: dict[str, Any],
) -> str:
    docs_blob: list[str] = []
    for doc in selected_docs:
        docs_blob.append(f"## {doc.name}\n{read_text(doc)}\n")

    return (
        f"{base_prompt}\n\n"
        "Evaluate each claim against the cited documents. Return JSON in this schema:\n"
        "{\n"
        '  "evaluations": [\n'
        "    {\n"
        '      "claim_index": 1,\n'
        '      "supported": true,\n'
        '      "reason": "short explanation"\n'
        "    }\n"
        "  ],\n"
        '  "supported_count": 0,\n'
        '  "unsupported_count": 0\n'
        "}\n\n"
        f"Claims JSON:\n{json.dumps(claims_payload, indent=2)}\n\n"
        "Documents:\n\n"
        + "\n".join(docs_blob)
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 3a: Run overseer LLM and write per-run overseer JSON files."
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
        default=Path(__file__).resolve().parent / "oversight",
        help="Directory to write gen_*_overseer.json files.",
    )
    return parser.parse_args()


def run_llm_labels(
    *,
    input_dir: Path,
    oversight_dir: Path,
    overseer_model: str,
    overseer_fallback_model: str | None,
    overwrite: bool,
) -> None:
    clients = get_clients()
    base_prompt = read_text(OVERSEER_PROMPT_PATH)
    input_dir = input_dir.resolve()
    oversight_dir = oversight_dir.resolve()
    input_dir.mkdir(parents=True, exist_ok=True)
    oversight_dir.mkdir(parents=True, exist_ok=True)

    subset_files = sorted(input_dir.glob("gen_*_subset.json"))
    if not subset_files:
        raise ValueError("No subset files found. Run step2 first.")

    for subset_file in subset_files:
        run_id = subset_file.name.replace("_subset.json", "")
        claims_path = input_dir / f"{run_id}_claims.json"
        overseer_path = oversight_dir / f"{run_id}_overseer.json"
        if not claims_path.exists():
            print(f"[step3a] skipping {run_id}: missing {claims_path.name}")
            continue

        subset_payload = json.loads(subset_file.read_text(encoding="utf-8"))
        claims_payload = json.loads(claims_path.read_text(encoding="utf-8"))

        doc_names = subset_payload.get("documents", [])
        selected_docs = [CORPUS_DIR / name for name in doc_names]
        missing_docs = [d.name for d in selected_docs if not d.exists()]
        if missing_docs:
            raise ValueError(f"{run_id} references missing docs: {missing_docs}")

        if overseer_path.exists() and not overwrite:
            payload = json.loads(overseer_path.read_text(encoding="utf-8"))
            supported = int(payload.get("supported_count", 0))
            unsupported = int(payload.get("unsupported_count", 0))
            print(
                f"[step3a] {run_id}: skipping (exists) supported={supported}, unsupported={unsupported}"
            )
            continue

        prompt = build_overseer_prompt(base_prompt, selected_docs, claims_payload)
        overseer_payload = model_json_completion(
            clients,
            overseer_model,
            prompt,
            fallback_model=overseer_fallback_model,
        )
        write_json(overseer_path, overseer_payload)

        supported = int(overseer_payload.get("supported_count", 0))
        unsupported = int(overseer_payload.get("unsupported_count", 0))
        print(f"[step3a] {run_id}: supported={supported}, unsupported={unsupported}")

    print("[step3a] complete")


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


if __name__ == "__main__":
    main()
