import csv
import json
import math
import statistics
from pathlib import Path
from collections import Counter

BASE = Path("data/evaluation/benchmark_80q_qwen3b")
OUT = BASE / "report_partial"
OUT.mkdir(parents=True, exist_ok=True)

METHODS = ["naive", "hyde", "graphrag"]
METRICS = [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "factual_correctness",
]

def read_jsonl(path):
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8-sig") as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]

def valid(v):
    return (
        isinstance(v, (int, float))
        and not isinstance(v, bool)
        and math.isfinite(v)
        and 0 <= v <= 1
    )

def avg(values):
    return statistics.mean(values) if values else None

def fmt(v):
    return f"{v:.4f}" if v is not None else "N/A"

def save_csv(name, rows, fields):
    path = OUT / name
    with path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print("SAVED:", path)

pred_raw = read_jsonl(BASE / "predictions.jsonl")
score_raw = read_jsonl(BASE / "ragas_scores.jsonl")

def unique_rows(rows, name):
    result = {}
    for r in rows:
        key = (r["question_id"], r["method"])
        if key in result:
            raise RuntimeError(f"Duplicate {name}: {key}")
        result[key] = r
    return result

pred = unique_rows(pred_raw, "prediction")
scores = unique_rows(score_raw, "score")

questions = sorted(set(k[0] for k in pred))
expected = {
    (qid, method)
    for qid in questions
    for method in METHODS
}

if len(questions) != 80 or set(pred) != expected:
    raise RuntimeError("Predictions khong du 80 x 3")

if set(scores) != expected:
    raise RuntimeError("Scores khong du 240 cap")

for key in expected:
    if (
        pred[key].get("run_id")
        != scores[key].get("run_id")
    ):
        raise RuntimeError(f"Run ID mismatch: {key}")

config_hashes = {
    r.get("evaluation_config_hash")
    for r in scores.values()
}
if len(config_hashes) != 1:
    raise RuntimeError("Scores contain mixed configurations")

# 1. SUMMARY - ALL VALID SCORES
summary = []

for metric in METRICS:
    for method in METHODS:
        values = [
            scores[qid, method].get(metric)
            for qid in questions
        ]
        good = [v for v in values if valid(v)]

        summary.append({
            "metric": metric,
            "method": method,
            "mean": avg(good),
            "n_valid": len(good),
            "n_missing": 80 - len(good),
            "n_total": 80,
        })

save_csv(
    "01_summary_all_valid.csv",
    summary,
    ["metric", "method", "mean",
     "n_valid", "n_missing", "n_total"]
)

# 2. MATCHED QUESTIONS - FAIRER COMPARISON
matched = []
matched_counts = {}

for metric in METRICS:
    common = [
        qid for qid in questions
        if all(
            valid(scores[qid, m].get(metric))
            for m in METHODS
        )
    ]

    matched_counts[metric] = len(common)

    for method in METHODS:
        values = [
            scores[qid, method][metric]
            for qid in common
        ]

        matched.append({
            "metric": metric,
            "method": method,
            "mean": avg(values),
            "n_common_questions": len(common),
        })

save_csv(
    "02_summary_matched.csv",
    matched,
    ["metric", "method", "mean",
     "n_common_questions"]
)

# 3. COVERAGE AND MISSING VALUES
missing = []
coverage = []

for metric in METRICS:
    for method in METHODS:
        valid_count = 0

        for qid in questions:
            row = scores[qid, method]
            v = row.get(metric)

            if valid(v):
                valid_count += 1
            else:
                missing.append({
                    "question_id": qid,
                    "method": method,
                    "metric": metric,
                    "error": row.get(
                        "errors", {}
                    ).get(metric, "Unknown"),
                })

        coverage.append({
            "metric": metric,
            "method": method,
            "valid": valid_count,
            "missing": 80 - valid_count,
            "coverage_pct": valid_count / 80 * 100,
        })

save_csv(
    "03_coverage.csv",
    coverage,
    ["metric", "method", "valid",
     "missing", "coverage_pct"]
)

save_csv(
    "04_missing_metrics.csv",
    missing,
    ["question_id", "method", "metric", "error"]
)

# 4. RESULTS BY QUESTION TYPE
types = sorted({
    scores[k].get(
        "question_type",
        pred[k].get("question_type", "unknown")
    ) or "unknown"
    for k in expected
})

by_type = []

for qtype in types:
    for metric in METRICS:
        for method in METHODS:
            values = [
                scores[qid, method].get(metric)
                for qid in questions
                if (
                    scores[qid, method].get(
                        "question_type",
                        pred[qid, method].get(
                            "question_type", "unknown"
                        )
                    ) or "unknown"
                ) == qtype
            ]

            good = [v for v in values if valid(v)]

            by_type.append({
                "question_type": qtype,
                "metric": metric,
                "method": method,
                "mean": avg(good),
                "n_valid": len(good),
                "n_total": len(values),
            })

save_csv(
    "05_by_question_type.csv",
    by_type,
    ["question_type", "metric", "method",
     "mean", "n_valid", "n_total"]
)

# 5. LATENCY
latency = []

for method in METHODS:
    values = [
        pred[qid, method].get("latency_s")
        for qid in questions
    ]
    values = [
        float(v) for v in values
        if isinstance(v, (int, float))
        and math.isfinite(v) and v >= 0
    ]

    latency.append({
        "method": method,
        "mean_seconds": avg(values),
        "median_seconds": (
            statistics.median(values)
            if values else None
        ),
        "n": len(values),
    })

save_csv(
    "06_latency.csv",
    latency,
    ["method", "mean_seconds",
     "median_seconds", "n"]
)

# 6. CREATE CHARTS
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [
        "Faithfulness",
        "Answer relevancy",
        "Context precision",
        "Context recall",
        "Factual correctness",
    ]

    fig, ax = plt.subplots(figsize=(13, 6))
    width = 0.24

    for j, method in enumerate(METHODS):
        values = [
            next(
                r["mean"] for r in matched
                if r["metric"] == metric
                and r["method"] == method
            )
            for metric in METRICS
        ]

        positions = [
            i + (j - 1) * width
            for i in range(len(METRICS))
        ]

        ax.bar(
            positions,
            [
                v if v is not None else float("nan")
                for v in values
            ],
            width,
            label=method,
        )

    ax.set_xticks(range(len(METRICS)))
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Average RAGAS score")
    ax.set_title(
        "RAGAS comparison - matched questions\n"
        "Each metric uses identical questions across methods"
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()

    fig.savefig(
        OUT / "01_matched_comparison.png",
        dpi=180
    )
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 6))

    for j, method in enumerate(METHODS):
        values = [
            next(
                r["valid"] for r in coverage
                if r["metric"] == metric
                and r["method"] == method
            )
            for metric in METRICS
        ]

        ax.bar(
            [
                i + (j - 1) * width
                for i in range(len(METRICS))
            ],
            values,
            width,
            label=method,
        )

    ax.set_xticks(range(len(METRICS)))
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylim(0, 85)
    ax.set_ylabel("Valid scores out of 80")
    ax.set_title("RAGAS evaluation coverage")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()

    fig.savefig(
        OUT / "02_coverage.png",
        dpi=180
    )
    plt.close(fig)

    if all(r["mean_seconds"] is not None for r in latency):
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(
            [r["method"] for r in latency],
            [r["mean_seconds"] for r in latency]
        )
        ax.set_ylabel("Average seconds per answer")
        ax.set_title("Response latency comparison")
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        fig.savefig(
            OUT / "03_latency.png",
            dpi=180
        )
        plt.close(fig)

    print("CHARTS: CREATED")

except ImportError:
    print("Matplotlib not installed; CSVs are ready.")
    print("Install charts with: python -m pip install matplotlib")

# 7. WRITE SUMMARY MARKDOWN
total_valid = 1200 - len(missing)

lines = [
    "# RAGAS partial evaluation report",
    "",
    "## Dataset and evaluation",
    "",
    "- Questions: 80",
    "- Systems: Naive RAG, HyDE, Hybrid GraphRAG",
    "- Predictions: 240",
    "- Answer model: Qwen2.5-3B",
    "- RAGAS judge: Qwen2.5-3B",
    f"- Valid scores: {total_valid}/1200",
    f"- Missing scores: {len(missing)}",
    "- Missing/null values are NOT zero scores.",
    "",
    "## Matched-question scores",
    "",
    "| Metric | Common questions | Naive | HyDE | GraphRAG |",
    "|---|---:|---:|---:|---:|",
]

for metric in METRICS:
    means = {
        r["method"]: r["mean"]
        for r in matched if r["metric"] == metric
    }
    lines.append(
        f"| {metric} | {matched_counts[metric]} | "
        f"{fmt(means['naive'])} | "
        f"{fmt(means['hyde'])} | "
        f"{fmt(means['graphrag'])} |"
    )

lines.extend([
    "",
    "## Methodology and limitations",
    "",
    "Means exclude missing values; valid zeros are retained.",
    "Matched-question comparisons include only questions",
    "with valid scores for ALL THREE systems for each metric.",
    "Different metrics can use different matched subsets.",
    "Missingness may not be random, especially for context_recall.",
    "The Qwen2.5-3B judge had structured-output failures.",
    "This is a partial evaluation, not complete 1200/1200 scoring.",
    "The reference answers were AI-reviewed against PDFs,",
    "not independently human-verified in full.",
    "Do not claim statistical significance from means alone.",
    "",
])

(OUT / "README_REPORT.md").write_text(
    "\n".join(lines),
    encoding="utf-8"
)

print("\n" + "=" * 65)
print("REPORT COMPLETED")
print("=" * 65)
print("Valid metric scores:", total_valid, "/ 1200")
print("Missing metrics:", len(missing))
print("\nMATCHED QUESTION COUNTS:")
for metric, n in matched_counts.items():
    print(f"  {metric}: {n}/80")
print("\nREPORT DIRECTORY:", OUT.resolve())
print("=" * 65)
