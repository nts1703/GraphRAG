import argparse
import asyncio
import csv
import hashlib
import json
import math
import os
from pathlib import Path

BASE = Path("data/evaluation")
BENCH = BASE / "benchmark_80q_qwen3b"

QUESTIONS = BASE / "questions_to_review.csv"
PREDICTIONS = BENCH / "predictions.jsonl"
SCORES = BENCH / "ragas_scores.jsonl"
OUTPUT = BENCH / "context_recall_retry.jsonl"

JUDGE = "qwen2.5:3b"
JSON_MODE = "JSON"
MAX_TOKENS = 3072

def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]

def valid(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and 0 <= value <= 1
    )

def fingerprint(question, reference, contexts):
    raw = json.dumps(
        [question, reference, contexts],
        ensure_ascii=False
    )
    return hashlib.sha256(
        raw.encode("utf-8")
    ).hexdigest()

async def main(limit):
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory
    from ragas.metrics.collections import ContextRecall
    import instructor

    with QUESTIONS.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        questions = {
            r["question_id"]: r
            for r in csv.DictReader(f)
        }

    predictions = {
        (r["question_id"], r["method"]): r
        for r in read_jsonl(PREDICTIONS)
    }

    all_scores = read_jsonl(SCORES)
    if len(all_scores) != 240:
        raise RuntimeError(
            f"Expected 240 score rows, got {len(all_scores)}"
        )

    pending = []

    for row in all_scores:
        if valid(row.get("context_recall")):
            continue

        key = (row["question_id"], row["method"])
        if key not in predictions:
            raise RuntimeError(f"Missing prediction: {key}")

        q = questions[key[0]]
        p = predictions[key]

        if row.get("run_id") != p.get("run_id"):
            raise RuntimeError(f"Run ID mismatch: {key}")

        pending.append({
            "question_id": key[0],
            "method": key[1],
            "question": q["question"].strip(),
            "reference": q["reference"].strip(),
            "contexts": p["retrieved_contexts"],
            "run_id": row["run_id"],
        })

    # Doc cac ket qua thu lai da luu
    successful = {}

    if OUTPUT.exists():
        for row in read_jsonl(OUTPUT):
            if row.get("judge_model") != JUDGE:
                raise RuntimeError("Retry file has another judge")
            if row.get("json_mode") != JSON_MODE:
                raise RuntimeError("Retry file has another JSON mode")
            if row.get("max_tokens") != MAX_TOKENS:
                raise RuntimeError("Retry file has another token setting")

            if valid(row.get("context_recall")):
                successful[
                    (row["question_id"], row["method"])
                ] = row

    todo = []

    for item in pending:
        key = (item["question_id"], item["method"])

        item["input_hash"] = fingerprint(
            item["question"],
            item["reference"],
            item["contexts"]
        )

        old = successful.get(key)

        if old is not None:
            if old.get("input_hash") != item["input_hash"]:
                raise RuntimeError(
                    f"Retry input changed: {key}"
                )
        else:
            todo.append(item)

    print("=" * 60)
    print("CONTEXT RECALL ONLY")
    print("=" * 60)
    print("Original missing:", len(pending))
    print("Already recovered:", len(pending) - len(todo))
    print("Remaining:", len(todo))
    print("Original scores:", SCORES)
    print("Retry output:", OUTPUT)

    if limit is not None:
        todo = todo[:limit]
        print("This run attempts:", len(todo))

    if not todo:
        return

    client = AsyncOpenAI(
        base_url="http://127.0.0.1:11434/v1",
        api_key="ollama",
        timeout=420,
        max_retries=1
    )

    try:
        llm = llm_factory(
            JUDGE,
            provider="openai",
            client=client,
            mode=instructor.Mode.JSON,
            max_tokens=MAX_TOKENS
        )

        scorer = ContextRecall(llm=llm)

        OUTPUT.parent.mkdir(parents=True, exist_ok=True)

        with OUTPUT.open("a", encoding="utf-8") as f:
            for i, item in enumerate(todo, 1):
                qid = item["question_id"]
                method = item["method"]

                print(
                    f"[{i}/{len(todo)}] "
                    f"{qid} {method}",
                    flush=True
                )

                value = None
                error = None

                try:
                    result = await scorer.ascore(
                        user_input=item["question"],
                        reference=item["reference"],
                        retrieved_contexts=item["contexts"]
                    )

                    candidate = float(result.value)

                    if valid(candidate):
                        value = candidate
                    else:
                        error = "Invalid metric value"

                except Exception as exc:
                    error = (
                        type(exc).__name__ +
                        ": " + str(exc)
                    )

                record = {
                    "question_id": qid,
                    "method": method,
                    "run_id": item["run_id"],
                    "input_hash": item["input_hash"],
                    "metric": "context_recall",
                    "context_recall": value,
                    "error": error,
                    "judge_model": JUDGE,
                    "json_mode": JSON_MODE,
                    "max_tokens": MAX_TOKENS
                }

                f.write(
                    json.dumps(
                        record,
                        ensure_ascii=False
                    ) + "\n"
                )
                f.flush()
                os.fsync(f.fileno())

                if value is not None:
                    print("  SUCCESS:", value, flush=True)
                else:
                    print("  FAILED:", error, flush=True)

    finally:
        await client.close()

    recovered = {}

    for row in read_jsonl(OUTPUT):
        if valid(row.get("context_recall")):
            recovered[
                (row["question_id"], row["method"])
            ] = row

    recovered_count = sum(
        (item["question_id"], item["method"]) in recovered
        for item in pending
    )

    print("\n" + "=" * 60)
    print("RETRY SUMMARY")
    print("Original missing:", len(pending))
    print("Recovered:", recovered_count)
    print("Still missing:", len(pending) - recovered_count)
    print("Saved:", OUTPUT)
    print("=" * 60)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit", type=int, default=None
    )
    args = parser.parse_args()

    try:
        asyncio.run(main(args.limit))
    except KeyboardInterrupt:
        print("\nStopped. Saved retry scores are safe.")
