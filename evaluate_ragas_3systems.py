
"""
RAGAS 0.4 collections API.
Verified references only.
Scores resume per metric.
"""

import argparse
import asyncio
import math
import json

from importlib.metadata import version
from pathlib import Path

from run_3systems import (
    METHODS,
    read_questions,
    read_jsonl,
    digest,
    save_jsonl,
    atomic_text,
)


# ==========================================================
# 1. METRICS
# ==========================================================

METRICS = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "factual_correctness",
)


# ==========================================================
# 2. KIEM TRA GROUND TRUTH
# ==========================================================

def verified(row):
    return (
        str(row.get("verified", "")).strip().lower()
        in ("yes", "true", "1")
        and row.get("review_status", "") != "REPLACE_REQUIRED"
    )


def fingerprint(q, p):
    return digest([
        q["question"].strip(),
        q["reference"].strip(),
        p["response"],
        p["retrieved_contexts"],
        p["run_id"],
    ])


def validate(questions, predictions, limit):

    qs = {
        k: v
        for k, v in questions.items()
        if verified(v)
    }

    if not qs:
        raise ValueError(
            "No verified questions. "
            "Review and export ground truth first."
        )

    keys = list(qs)[:limit]
    missing = []

    for qid in keys:

        if not qs[qid].get("reference", "").strip():
            raise ValueError(
                f"Empty reference: {qid}"
            )

        for method in METHODS:

            p = predictions.get((qid, method))

            if p is None:
                missing.append((qid, method))
                continue

            if p.get("question_hash") != digest(
                qs[qid]["question"].strip()
            ):
                raise ValueError(
                    f"Question changed: {qid}; "
                    "regenerate predictions"
                )

            if (
                not isinstance(p.get("response"), str)
                or not p["response"].strip()
            ):
                raise ValueError(
                    f"Invalid response: {qid} {method}"
                )

            if (
                not isinstance(
                    p.get("retrieved_contexts"), list
                )
                or not all(
                    isinstance(c, str)
                    for c in p["retrieved_contexts"]
                )
            ):
                raise ValueError(
                    f"Invalid contexts: {qid} {method}"
                )

    if missing:
        raise ValueError(
            f"Missing {len(missing)} predictions: "
            f"{missing[:8]}"
        )

    return qs, [
        (qid, method)
        for qid in keys
        for method in METHODS
    ]


# ==========================================================
# 3. DANH GIA RAGAS
# ==========================================================

async def evaluate(args, qs, preds, keys):

    from openai import AsyncOpenAI
    import instructor

    from ragas.llms import llm_factory
    from ragas.embeddings import OpenAIEmbeddings

    from ragas.metrics.collections import (
        Faithfulness,
        AnswerRelevancy,
        ContextPrecision,
        ContextRecall,
        FactualCorrectness,
    )

    # ------------------------------------------------------
    # 3.1. GIU NGUYEN CAU HINH THUC NGHIEM
    # ------------------------------------------------------

    cfg = {
        "judge_model": args.judge_model,
        "embed_model": args.embed_model,
        "base_url": args.base_url,
        "ragas_version": version("ragas"),
        "judge_temperature": 0.0,
        "fact_mode": "f1",
        "json_mode": args.json_mode,
    }

    cfg_hash = digest(cfg)

    args.out.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    config_file = args.out.with_name(
        "evaluation_config.json"
    )

    if config_file.exists():

        old_config = json.loads(
            config_file.read_text(
                encoding="utf-8"
            )
        )

        if old_config != cfg:
            raise ValueError(
                "Judge config changed; use a "
                "separate output filename/directory."
            )

    atomic_text(
        config_file,
        json.dumps(cfg, indent=2)
    )

    # ------------------------------------------------------
    # 3.2. DOC CAC DIEM DA CHAM
    # ------------------------------------------------------

    old = read_jsonl(args.out)

    rows = {
        (r["question_id"], r["method"]): r
        for r in old
    }

    if len(rows) != len(old):
        raise ValueError("Duplicate scores")

    # ------------------------------------------------------
    # 3.3. KHOI TAO ASYNC CLIENT
    # ------------------------------------------------------

    async_client = AsyncOpenAI(
        base_url=args.base_url,
        api_key="ollama",
        timeout=420,
        max_retries=1,
    )

    try:

        # --------------------------------------------------
        # 3.4. KHOI TAO LLM
        # --------------------------------------------------

        print(">>> Initializing RAGAS judge...")

        llm = llm_factory(
            args.judge_model,
            provider="openai",
            client=async_client,
            temperature=0.0,
            mode=getattr(
                instructor.Mode,
                args.json_mode
            ),
            max_tokens=3072,
        )

        # --------------------------------------------------
        # 3.5. KHOI TAO EMBEDDING
        # FIX: SU DUNG ASYNC CLIENT
        # --------------------------------------------------

        print(">>> Initializing async embedding...")

        emb = OpenAIEmbeddings(
            model=args.embed_model,
            client=async_client,
        )

        print(">>> Judge model:", args.judge_model)
        print(">>> Embedding model:", args.embed_model)
        print(">>> RAGAS version:", version("ragas"))

        # --------------------------------------------------
        # 3.6. KHOI TAO 5 METRICS
        # --------------------------------------------------

        scorers = {
            "faithfulness": Faithfulness(
                llm=llm
            ),

            "answer_relevancy": AnswerRelevancy(
                llm=llm,
                embeddings=emb,
            ),

            "context_precision": ContextPrecision(
                llm=llm
            ),

            "context_recall": ContextRecall(
                llm=llm
            ),

            "factual_correctness": FactualCorrectness(
                llm=llm,
                mode="f1",
            ),
        }

        # --------------------------------------------------
        # 3.7. THONG KE TIEN DO CU
        # --------------------------------------------------

        total_metrics = len(keys) * len(METRICS)

        existing_metrics = 0

        for key in keys:

            qid, method = key

            r = rows.get(key, {})

            same = (
                r.get("fingerprint")
                == fingerprint(qs[qid], preds[key])
                and r.get("evaluation_config_hash")
                == cfg_hash
            )

            if same:
                existing_metrics += sum(
                    r.get(m) is not None
                    for m in METRICS
                )

        print("\n" + "=" * 65)
        print("RAGAS EVALUATION")
        print("=" * 65)

        print(
            f"Question-method pairs: {len(keys)}"
        )

        print(
            f"Total metrics: {total_metrics}"
        )

        print(
            f"Existing metrics: {existing_metrics}"
        )

        print(
            f"Pending metrics: "
            f"{total_metrics - existing_metrics}"
        )

        print("=" * 65 + "\n")

        # --------------------------------------------------
        # 3.8. BAT DAU DANH GIA
        # --------------------------------------------------

        for i, key in enumerate(keys, 1):

            qid, method = key

            q = qs[qid]
            p = preds[key]

            fp = fingerprint(q, p)

            r = rows.get(key, {})

            same = (
                r.get("fingerprint") == fp
                and r.get("evaluation_config_hash")
                == cfg_hash
            )

            if not same:

                r = dict(
                    question_id=qid,
                    method=method,
                    question_type=q.get(
                        "question_type", ""
                    ),
                    fingerprint=fp,
                    evaluation_config_hash=cfg_hash,
                    run_id=p["run_id"],
                    judge_model=args.judge_model,
                    embed_model=args.embed_model,
                    errors={},
                )

            if not isinstance(r.get("errors"), dict):
                r["errors"] = {}

            question = q["question"].strip()

            ref = q["reference"].strip()

            response = p["response"]

            contexts = p["retrieved_contexts"]

            # ----------------------------------------------
            # 3.9. DU LIEU DAU VAO CHO TUNG METRIC
            # ----------------------------------------------

            kw = {

                "faithfulness": dict(
                    user_input=question,
                    response=response,
                    retrieved_contexts=contexts,
                ),

                "answer_relevancy": dict(
                    user_input=question,
                    response=response,
                ),

                "context_precision": dict(
                    user_input=question,
                    reference=ref,
                    retrieved_contexts=contexts,
                ),

                "context_recall": dict(
                    user_input=question,
                    reference=ref,
                    retrieved_contexts=contexts,
                ),

                "factual_correctness": dict(
                    response=response,
                    reference=ref,
                ),
            }

            # ----------------------------------------------
            # 3.10. DANH GIA TUNG METRIC
            # ----------------------------------------------

            for name, scorer in scorers.items():

                # Giu nguyen cac diem da cham thanh cong
                if r.get(name) is not None:

                    print(
                        f"[{i}/{len(keys)}] "
                        f"{qid} {method} {name}: "
                        f"{r[name]} [SKIP]",
                        flush=True
                    )

                    continue

                try:

                    result = await scorer.ascore(
                        **kw[name]
                    )

                    score = float(result.value)

                    if not math.isfinite(score):
                        raise ValueError(
                            "Non-finite score"
                        )

                    r[name] = score

                    r["errors"].pop(name, None)

                except Exception as exc:

                    r[name] = None

                    r["errors"][name] = (
                        f"{type(exc).__name__}: {exc}"
                    )

                # Luu ngay sau moi metric
                rows[key] = r

                save_jsonl(
                    args.out,
                    rows.values()
                )

                print(
                    f"[{i}/{len(keys)}] "
                    f"{qid} {method} {name}: "
                    f"{r[name]}",
                    r["errors"].get(name, ""),
                    flush=True,
                )

        # --------------------------------------------------
        # 3.11. TONG KET
        # --------------------------------------------------

        done = sum(
            rows.get(k, {}).get(m) is not None
            for k in keys
            for m in METRICS
        )

        pending = total_metrics - done

        print("\n" + "=" * 65)
        print("EVALUATION SUMMARY")
        print("=" * 65)

        print(
            f"Valid metric values: "
            f"{done}/{total_metrics}"
        )

        print("Pending metrics:", pending)

        for metric in METRICS:

            valid = sum(
                rows.get(k, {}).get(metric) is not None
                for k in keys
            )

            print(
                f"{metric}: {valid}/{len(keys)}"
            )

        print("\nSaved scores:", args.out)

        if pending:
            print(
                "Some scores are missing. "
                "Rerun to retry failed metrics."
            )
        else:
            print(
                "All selected evaluations completed!"
            )

        print("=" * 65)

    finally:

        await async_client.close()


# ==========================================================
# 4. MAIN
# ==========================================================

def main():

    a = argparse.ArgumentParser()

    a.add_argument(
        "--questions",
        type=Path,
        default=Path(
            "data/evaluation/test_questions.csv"
        ),
    )

    a.add_argument(
        "--predictions",
        type=Path,
        default=Path(
            "data/evaluation/benchmark/predictions.jsonl"
        ),
    )

    a.add_argument(
        "--out",
        type=Path,
        default=Path(
            "data/evaluation/benchmark/ragas_scores.jsonl"
        ),
    )

    a.add_argument(
        "--max-questions",
        type=int,
    )

    a.add_argument(
        "--check-only",
        action="store_true",
    )

    a.add_argument(
        "--base-url",
        default="http://127.0.0.1:11434/v1",
    )

    a.add_argument(
        "--judge-model",
        default="qwen2.5:7b",
    )

    a.add_argument(
        "--embed-model",
        default="bge-m3",
    )

    a.add_argument(
        "--json-mode",
        choices=[
            "JSON",
            "MD_JSON",
            "JSON_SCHEMA",
        ],
        default="JSON",
    )

    args = a.parse_args()

    if (
        args.max_questions is not None
        and args.max_questions < 1
    ):
        a.error(
            "Positive --max-questions required"
        )

    q = read_questions(args.questions)

    records = read_jsonl(args.predictions)

    pred = {
        (r["question_id"], r["method"]): r
        for r in records
    }

    if (
        len(pred) != len(records)
        or len({
            r.get("run_id")
            for r in records
        }) != 1
    ):
        raise ValueError(
            "Duplicate or mixed prediction runs"
        )

    qs, keys = validate(
        q,
        pred,
        args.max_questions,
    )

    print(
        f"Ready: {len(keys) // len(METHODS)} "
        f"verified questions x {len(METHODS)} methods"
    )

    if not args.check_only:

        asyncio.run(
            evaluate(
                args,
                qs,
                pred,
                keys,
            )
        )


if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:

        print(
            "\nEvaluation stopped. "
            "Saved scores are preserved."
        )
