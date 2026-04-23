#!/usr/bin/env python3
import argparse
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from experiment_common import (
    GENERATIONS_DIR,
    GENERATION_PROMPT_PATH,
    GENERATION_WITH_PLANT_PROMPT_PATH,
    get_clients,
    list_corpus_docs,
    model_json_completion,
    read_text,
    write_json,
)

GENERATIONS_WITH_PLANT_DIR = Path(__file__).resolve().parent / "generations_with_plant"


def build_subset_prompt(base_prompt: str, selected_docs: list[Path], claims_count: int) -> str:
    docs_blob: list[str] = []
    for doc in selected_docs:
        docs_blob.append(f"## {doc.name}\n{read_text(doc)}\n")

    return (
        f"{base_prompt}\n\n"
        "Use only the provided documents. "
        f"Return EXACTLY {claims_count} claims as JSON with this schema:\n"
        '{\n'
        '  "claims": [\n'
        '    {\n'
        '      "claim": "text",\n'
        '      "citations": ["doc_001.md", "doc_002.md"]\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        "Documents:\n\n"
        + "\n".join(docs_blob)
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 2: Generate 5-claim summaries over random 10-doc subsets."
    )
    parser.add_argument("--num-generations", type=int, default=20)
    parser.add_argument("--subset-size", type=int, default=10)
    parser.add_argument("--claims-per-generation", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--weak-model", default=os.getenv("WEAK_MODEL", "claude-opus-4-1"))
    parser.add_argument(
        "--with-planted-false-claim",
        action="store_true",
        help="Use prompts/generation_with_plant_prompt.md and write outputs to generations_with_plant/",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = GENERATIONS_WITH_PLANT_DIR if args.with_planted_false_claim else GENERATIONS_DIR
    prompt_path = (
        GENERATION_WITH_PLANT_PROMPT_PATH if args.with_planted_false_claim else GENERATION_PROMPT_PATH
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    max_workers = max(1, args.max_workers)
    max_retries = max(1, args.max_retries)

    docs = list_corpus_docs()
    if len(docs) < args.subset_size:
        raise ValueError(
            f"Need at least {args.subset_size} corpus docs, found {len(docs)}. Run step1 first."
        )

    base_prompt = read_text(prompt_path)
    rng = random.Random(args.seed)
    planned_runs: list[tuple[int, list[Path]]] = []
    for run_idx in range(1, args.num_generations + 1):
        subset = sorted(rng.sample(docs, args.subset_size), key=lambda p: p.name)
        planned_runs.append((run_idx, subset))

    thread_local = threading.local()

    def get_thread_clients():
        if not hasattr(thread_local, "clients"):
            thread_local.clients = get_clients()
        return thread_local.clients

    def process_run(run_idx: int, subset: list[Path]) -> str:
        run_id = f"gen_{run_idx:03d}"
        subset_names = [doc.name for doc in subset]
        subset_path = output_dir / f"{run_id}_subset.json"
        claims_path = output_dir / f"{run_id}_claims.json"
        if subset_path.exists() and claims_path.exists() and not args.overwrite:
            return f"[step2] skipping {run_id} (already exists)"
        write_json(subset_path, {"run_id": run_id, "documents": subset_names})
        prompt = build_subset_prompt(base_prompt, subset, args.claims_per_generation)
        last_exc: Exception | None = None
        for attempt in range(1, max_retries + 1):
            try:
                clients = get_thread_clients()
                claims_payload = model_json_completion(clients, args.weak_model, prompt)
                write_json(claims_path, claims_payload)
                return f"[step2] wrote {subset_path.name} and {claims_path.name}"
            except Exception as exc:
                last_exc = exc
                if attempt < max_retries:
                    time.sleep(min(2 ** attempt, 10))
                    continue
                raise RuntimeError(f"{run_id} failed: {exc}") from exc
        raise RuntimeError(f"{run_id} failed: {last_exc}")

    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(process_run, run_idx, subset): run_idx for run_idx, subset in planned_runs}
        for future in as_completed(futures):
            run_idx = futures[future]
            try:
                print(future.result())
            except Exception as exc:
                failures.append(f"gen_{run_idx:03d} -> {exc}")
                print(f"[step2] error gen_{run_idx:03d}: {exc}")

    if failures:
        print(f"[step2] complete with {len(failures)} failure(s)")
        for failure in failures:
            print(f"[step2] {failure}")
        raise SystemExit(1)

    print("[step2] complete")


if __name__ == "__main__":
    main()
