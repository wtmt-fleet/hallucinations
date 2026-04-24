#!/usr/bin/env python3
import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from experiment_common import (
    CORPUS_DIR,
    CORPUS_PROMPT_PATH,
    TOPICS_PROMPT_PATH,
    get_clients,
    model_completion,
    read_text,
)
TOPICS_FILE_PATH = CORPUS_DIR / "topics.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step 1: Generate corpus documents.")
    parser.add_argument("--num-docs", type=int, default=100)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--frontier-model", default=os.getenv("FRONTIER_MODEL", "claude-opus-4-7"))
    return parser.parse_args()


def parse_topics(raw: str) -> list[str]:
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text.replace("json\n", "", 1).strip()

    try:
        payload = json.loads(text)
        if isinstance(payload, list):
            topics = [str(item).strip() for item in payload]
        elif isinstance(payload, dict) and isinstance(payload.get("topics"), list):
            topics = [str(item).strip() for item in payload["topics"]]
        else:
            topics = []
    except json.JSONDecodeError:
        topics = []
        for line in text.splitlines():
            cleaned = line.strip().lstrip("-").strip()
            if cleaned:
                topics.append(cleaned)

    deduped: list[str] = []
    seen: set[str] = set()
    for topic in topics:
        key = topic.lower()
        if key and key not in seen:
            seen.add(key)
            deduped.append(topic)
    return deduped


def ensure_topics(args: argparse.Namespace) -> list[str]:
    if TOPICS_FILE_PATH.exists() and not args.overwrite:
        payload = json.loads(TOPICS_FILE_PATH.read_text(encoding="utf-8"))
        topics = payload.get("topics", [])
        if isinstance(topics, list) and len(topics) >= args.num_docs:
            return [str(item) for item in topics[: args.num_docs]]

    clients = get_clients()
    topics_prompt = read_text(TOPICS_PROMPT_PATH)
    # Ask for more than we need: deduplication and short JSON sometimes leave < num_docs.
    overfetch = min(args.num_docs + 30, 200)
    request_prompt = (
        f"{topics_prompt}\n\n"
        f"Return at least {args.num_docs} unique topics (aim for {overfetch} in the array so we can trim). "
        "JSON only in this schema:\n"
        '{ "topics": ["topic 1", "topic 2", ...] }'
    )
    topics: list[str] = []
    for attempt in range(1, 6):
        raw = model_completion(clients, args.frontier_model, request_prompt)
        topics = parse_topics(raw)
        if len(topics) >= args.num_docs:
            break
        if attempt < 5:
            time.sleep(min(2**attempt, 8))
    if len(topics) < args.num_docs:
        raise RuntimeError(
            f"Topic generation returned {len(topics)} topics after retries, expected at least {args.num_docs}."
        )
    topics = topics[: args.num_docs]

    TOPICS_FILE_PATH.write_text(
        json.dumps({"topics": topics}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[step1] wrote {TOPICS_FILE_PATH.name}")
    return topics


def main() -> None:
    args = parse_args()
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    max_workers = max(1, args.max_workers)
    max_retries = max(1, args.max_retries)
    topics = ensure_topics(args)

    corpus_prompt = read_text(CORPUS_PROMPT_PATH)
    pending_indices: list[int] = []
    for idx in range(1, args.num_docs + 1):
        doc_path = CORPUS_DIR / f"doc_{idx:03d}.md"
        if doc_path.exists() and not args.overwrite:
            continue
        pending_indices.append(idx)

    if not pending_indices:
        print("[step1] nothing to do")
        return

    thread_local = threading.local()

    def get_thread_clients():
        if not hasattr(thread_local, "clients"):
            thread_local.clients = get_clients()
        return thread_local.clients

    def generate_one(idx: int) -> str:
        doc_path = CORPUS_DIR / f"doc_{idx:03d}.md"
        topic = topics[idx - 1]
        prompt = (
            f"{corpus_prompt}\n\n"
            f"Topic: {topic}\n"
            "Write approximately 500 words focused only on this topic."
        )
        last_exc: Exception | None = None
        for attempt in range(1, max_retries + 1):
            try:
                clients = get_thread_clients()
                content = model_completion(clients, args.frontier_model, prompt)
                doc_path.write_text(content + "\n", encoding="utf-8")
                return doc_path.name
            except Exception as exc:  # network/provider errors, retry with backoff
                last_exc = exc
                if attempt < max_retries:
                    time.sleep(min(2 ** attempt, 10))
                    continue
                raise RuntimeError(f"Failed to generate {doc_path.name}: {exc}") from exc
        raise RuntimeError(f"Failed to generate {doc_path.name}: {last_exc}")

    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(generate_one, idx): idx for idx in pending_indices}
        for fut in as_completed(futures):
            idx = futures[fut]
            try:
                name = fut.result()
                print(f"[step1] wrote {name}")
            except Exception as exc:
                failures.append(f"doc_{idx:03d}.md -> {exc}")
                print(f"[step1] error doc_{idx:03d}.md: {exc}")

    if failures:
        print(f"[step1] complete with {len(failures)} failure(s)")
        for failure in failures:
            print(f"[step1] {failure}")
        raise SystemExit(1)

    print("[step1] complete")


if __name__ == "__main__":
    main()
