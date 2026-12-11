"""Evaluate one configuration over one split (contract-adjacent to C6).

Runs every question of a split through the chosen configuration, writes one
result row per question (as soon as it is done), and prints one summary block
and one summary table row: hit@5, answer-support@5, refusal accuracy (team
metric), false-refusal and correct-refusal rates, citations_valid rate,
latency, and, when a judge model is given, RAGAS faithfulness and context
precision.

No tuning happens here: this only measures. The configurations (B0, B1, C1,
C2, C3) are defined in experiment_configs.py:
    B0  no retrieval, no gate     (generate.generate_plain)
    B1  dense retrieval, gate off
    C1  dense retrieval, gate on
    C2  hybrid retrieval, gate on          (needs retrieve(mode="hybrid"))
    C3  hybrid_rerank retrieval, gate on   (needs retrieve(mode="hybrid_rerank"))

Command line (from 03_CODE/):
    python src/evaluate.py --config C1 --split dev
    python src/evaluate.py --config C1 --split test
    python src/evaluate.py --config C1 --split test --judge-model gpt-4o-mini
    python src/evaluate.py --config B1 --split dev --limit 3      (smoke test)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import config
import generate as generate_module
import pipeline as pipeline_module
from experiment_configs import CONFIGS  # B0, B1, C1, C2, C3 definitions

# Throwaway question used once before timing, so model loading is not counted.
WARMUP_QUESTION = "What is the target HbA1c for most adults with type 2 diabetes?"

# --------------------------------------------------------------------------- #
# Fact matching (answer-support@5): copied from the dev retrieval check so that
# dev and test use exactly the same definition. Do not change it after the
# test set is frozen.
# --------------------------------------------------------------------------- #
_OP = {
    "≥": ">=", "≤": "<=", "⩾": ">=", "⩽": "<=",
    "at least": ">=", "no less than": ">=", "at most": "<=",
    "greater than or equal to": ">=", "less than or equal to": "<=",
}
_NUMWORD = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
}


def norm(text: str) -> str:
    """Normalise text so that equivalent wordings of a fact compare equal."""
    text = text.lower()
    for old, new in _OP.items():
        text = text.replace(old, new)
    for word, digit in _NUMWORD.items():
        text = re.sub(rf"\b{word}\b", digit, text)
    text = text.replace("–", "-").replace("—", "-").replace("−", "-")
    text = re.sub(r"(?<=[a-z])-(?=[a-z])", "", text)
    text = re.sub(r"(\d)\s*(mmhg|mg|ml|%)", r"\1\2", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def fact_in_text(fact_text: str, chunk_text: str) -> bool:
    """True when the normalised fact occurs in the normalised chunk text."""
    return norm(fact_text) in norm(chunk_text)


def answer_support(required_facts: list[dict[str, Any]], sources: list[dict[str, Any]]) -> tuple[bool, int | None]:
    """Return (supported, first_rank): one single retrieved chunk holds ALL required facts."""
    for rank, source in enumerate(sources, start=1):
        text = source.get("text", "") or ""
        if all(fact_in_text(fact["text"], text) for fact in required_facts):
            return True, rank
    return False, None


# --------------------------------------------------------------------------- #
# Data loading and checks
# --------------------------------------------------------------------------- #
def load_split(split: str) -> tuple[list[dict[str, Any]], Path]:
    """Load dev.jsonl or test.jsonl, validate it, and return (items, path)."""
    path = config.EVAL_DIR / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"split file not found: {path}")
    items = []
    with open(path, encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip():
                items.append(json.loads(line))
    if not items:
        raise ValueError(f"{path} contains no questions")
    ids = [item["id"] for item in items]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path} has duplicate ids")
    for item in items:
        if item["answerable"] and (not item.get("gold_source") or item.get("gold_page") is None):
            raise ValueError(f"{item['id']}: answerable question without gold_source/gold_page")
    return items, path


def file_sha256(path: Path) -> str:
    """Hash of the split file, stored in the metadata to prove which questions were used."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit() -> str | None:
    """Current git commit hash, or None when git is not available."""
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


# --------------------------------------------------------------------------- #
# One question
# --------------------------------------------------------------------------- #
def run_one(item: dict[str, Any], config_name: str, model: str, k: int, tau: float) -> dict[str, Any]:
    """Run a single question through the given config and return a result row."""
    question = item["question"]
    gate_on = bool(CONFIGS[config_name]["use_refusal_gate"])
    start = time.perf_counter()

    if config_name == "B0":
        answer_text = generate_module.generate_plain(question, model=model)
        # B0 has no refusal gate and no structured refusal prompt, so a bare
        # `False` here would silently claim "B0 never refuses" even when the
        # model spontaneously declines in its own words. We do not guess with
        # a keyword heuristic (team decision, Nov 28): `refused` stays
        # unclassified and the raw text is kept for manual inspection.
        refused = None
        sources: list[dict[str, Any]] = []
        top_score = None
    else:
        run_config = {
            "model": model,
            "retrieval": CONFIGS[config_name]["retrieval"],
            "k": k,
            "tau": tau,
            "use_refusal_gate": gate_on,
        }
        result = pipeline_module.answer(question, run_config)
        answer_text = result["answer"]
        refused = bool(result["refused"])
        sources = result["sources"]
        top_score = result["top_score"]

    latency_s = time.perf_counter() - start

    # Who refused: the gate (no LLM call), the model itself, or — for B0 only —
    # not classified at all (see note above `refused = None` in the B0 branch).
    if config_name == "B0":
        refusal_source = "unclassified"
    elif not refused:
        refusal_source = None
    elif gate_on and (not sources or top_score is None or top_score < tau):
        refusal_source = "gate"
    else:
        refusal_source = "llm"

    # citations_valid: only meaningful for answers that were actually given.
    if config_name != "B0" and not refused:
        citations_valid: bool | None = generate_module.check_citations(answer_text, sources)
    else:
        citations_valid = None

    hit = None
    support = None
    support_rank = None
    if item["answerable"] and config_name != "B0":
        # hit@5: exact gold document and page among the retrieved chunks.
        hit = any(
            s["source"].lower() == item["gold_source"].lower() and s["page"] == item["gold_page"]
            for s in sources
        )
        facts = item.get("required_facts") or []
        if facts:
            support, support_rank = answer_support(facts, sources)

    return {
        "id": item["id"],
        "question": question,
        "answerable": item["answerable"],
        "answer": answer_text,
        "refused": refused,
        "refusal_source": refusal_source,
        "citations_valid": citations_valid,
        "hit_at_5": hit,
        "answer_support_at_5": support,
        "answer_support_rank": support_rank,
        "top_score": top_score,
        "sources": sources,
        "latency_s": latency_s,
        "error": None,
    }


def error_row(item: dict[str, Any], error: Exception) -> dict[str, Any]:
    """Row recorded when a question crashed; excluded from metrics but counted."""
    return {
        "id": item["id"], "question": item["question"], "answerable": item["answerable"],
        "answer": None, "refused": None, "refusal_source": None, "citations_valid": None,
        "hit_at_5": None, "answer_support_at_5": None, "answer_support_rank": None,
        "top_score": None, "sources": [], "latency_s": None, "error": f"{type(error).__name__}: {error}",
    }


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #
def summarize(rows: list[dict[str, Any]], config_name: str) -> dict[str, Any]:
    """Compute every metric with its numerator and denominator."""
    ok = [r for r in rows if r["error"] is None]
    answerable = [r for r in ok if r["answerable"]]
    unanswerable = [r for r in ok if not r["answerable"]]

    hit_rows = [r for r in answerable if r["hit_at_5"] is not None]
    sup_rows = [r for r in answerable if r["answer_support_at_5"] is not None]
    answered = [r for r in ok if r["refused"] is False]
    cit_rows = [r for r in answered if r["citations_valid"] is not None]
    latencies = [r["latency_s"] for r in ok]

    # B0's `refused` is intentionally None (unclassified, see run_one()).
    # Filtering on truthiness would silently fold None into "not refused",
    # reporting a fabricated 0% refusal rate. For B0 we skip these metrics
    # entirely rather than print a number nobody actually measured.
    if config_name == "B0":
        refusal_accuracy: tuple[int, int] | None = None
        false_refusals: tuple[int, int] | None = None
        correct_refusals: tuple[int, int] | None = None
        false_refusals_gate = false_refusals_llm = None
        correct_refusals_gate = correct_refusals_llm = None
    else:
        false_ref = [r for r in answerable if r["refused"]]
        correct_ref = [r for r in unanswerable if r["refused"]]
        # Team metric: answerable questions NOT refused + unanswerable questions refused.
        refusal_accuracy = (
            (len(answerable) - len(false_ref)) + len(correct_ref),
            len(answerable) + len(unanswerable),
        )
        false_refusals = (len(false_ref), len(answerable))
        correct_refusals = (len(correct_ref), len(unanswerable))
        false_refusals_gate = sum(r["refusal_source"] == "gate" for r in false_ref)
        false_refusals_llm = sum(r["refusal_source"] == "llm" for r in false_ref)
        correct_refusals_gate = sum(r["refusal_source"] == "gate" for r in correct_ref)
        correct_refusals_llm = sum(r["refusal_source"] == "llm" for r in correct_ref)

    return {
        "n_total": len(rows),
        "n_errors": len(rows) - len(ok),
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "hit_at_5": (sum(r["hit_at_5"] for r in hit_rows), len(hit_rows)),
        "answer_support_at_5": (sum(r["answer_support_at_5"] for r in sup_rows), len(sup_rows)),
        "refusal_accuracy": refusal_accuracy,
        "false_refusals": false_refusals,
        "false_refusals_gate": false_refusals_gate,
        "false_refusals_llm": false_refusals_llm,
        "correct_refusals": correct_refusals,
        "correct_refusals_gate": correct_refusals_gate,
        "correct_refusals_llm": correct_refusals_llm,
        "citations_valid": (sum(r["citations_valid"] for r in cit_rows), len(cit_rows)),
        "latency_mean": statistics.mean(latencies) if latencies else None,
        "latency_median": statistics.median(latencies) if latencies else None,
    }


def try_ragas(rows: list[dict[str, Any]], items_by_id: dict[str, Any], judge_model: str) -> dict[str, Any] | None:
    """RAGAS faithfulness + context precision on answered, answerable rows."""

    try:
        from ragas import EvaluationDataset, SingleTurnSample
        from ragas import evaluate as ragas_evaluate
        from ragas.llms import LangchainLLMWrapper
        from ragas.run_config import RunConfig
        from ragas.metrics import ContextPrecision, Faithfulness
    except ImportError as error:
        print(f"\n[RAGAS skipped] packages missing ({error}). Run: "
              "pip install ragas datasets langchain-openai langchain-community", file=sys.stderr)
        return None

    eligible = [
        r for r in rows
        if r["error"] is None
        and r["answerable"]
        and not r["refused"]
        and r["sources"]
    ]

    if not eligible:
        print("\n[RAGAS skipped] no answered, answerable questions with sources.", file=sys.stderr)
        return None

    if judge_model.startswith("gpt-"):
        from langchain_openai import ChatOpenAI
        judge = ChatOpenAI(model=judge_model, temperature=config.LLM_TEMPERATURE)
    else:
        from langchain_ollama import ChatOllama
        judge = ChatOllama(model=judge_model, temperature=0, num_ctx=8192, num_predict=1024)

    samples = [
        SingleTurnSample(
            user_input=r["question"],
            response=re.sub(r"\s*\[[^\]]*\.pdf[^\]]*\]", "", generate_module._strip_disclaimer(r["answer"])),
            retrieved_contexts=[s["text"] for s in r["sources"]],
            reference=items_by_id[r["id"]]["gold_answer"],
        )
        for r in eligible
    ]

    faithfulness = Faithfulness()
    context_precision = ContextPrecision()

    result = ragas_evaluate(
        EvaluationDataset(samples=samples),
        metrics=[faithfulness, context_precision],
        llm=LangchainLLMWrapper(judge),
        run_config=RunConfig(timeout=900, max_workers=1, max_retries=3),
        raise_exceptions=False,
    )

    table = result.to_pandas()

    def valid_score(value: Any) -> float | None:
        """Return the score as a float, or None if it is missing, not a number, NaN or infinite."""
        try:
            value = float(value)
            return value if math.isfinite(value) else None
        except (TypeError, ValueError):
            return None

    def mean_valid(column: str) -> tuple[float | None, int]:
        """Return the mean of the valid scores in a RAGAS column and how many scores were valid."""
        values = [
            score for raw_value in table[column].tolist()
            if (score := valid_score(raw_value)) is not None
        ]

        return (
            statistics.mean(values) if values else None,
            len(values)
        )

    # Individual scores, matched to the original question IDs.
    per_question = []

    for i, r in enumerate(eligible):
        evaluated = table.iloc[i]

        per_question.append({
            "id": r["id"],
            "faithfulness": valid_score(evaluated[faithfulness.name]),
            "context_precision": valid_score(evaluated[context_precision.name]),
        })

    faith, n_faith = mean_valid(faithfulness.name)
    prec, n_prec = mean_valid(context_precision.name)

    return {
        "faithfulness": faith,
        "n_faithfulness": n_faith,
        "context_precision": prec,
        "n_context_precision": n_prec,
        "n_eligible": len(eligible),
        "per_question": per_question,
    }

# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def fmt_rate(pair: tuple[int, int] | None) -> str:
    """Format (numerator, denominator) as 'k/n = x.x%'. None means not measured (not 0%)."""
    if pair is None:
        return "not classified"
    k, n = pair
    return "N/A (n=0)" if n == 0 else f"{k}/{n} = {100.0 * k / n:.1f}%"


def cell(pair: tuple[int, int] | None) -> str:
    """Short percentage for the summary table row."""
    if pair is None:
        return "not classified"
    k, n = pair
    return "N/A" if n == 0 else f"{100.0 * k / n:.1f}%"


def main() -> None:
    """Parse the command line, run one configuration on one split, then save the results and print the summary."""
    parser = argparse.ArgumentParser(description="Evaluate one config over one split.")
    parser.add_argument("--config", required=True, choices=list(CONFIGS.keys()))
    parser.add_argument("--split", required=True, choices=["dev", "test"])
    parser.add_argument("--model", default=None,
                        help="override the model of experiment_configs.py (default: the registry value)")
    parser.add_argument("--judge-model", default=None,
                        help="LLM used as RAGAS judge (e.g. gpt-4o-mini). Without it RAGAS is not run.")
    parser.add_argument("--k", type=int, default=None,
                        help="override k of experiment_configs.py (default: the registry value)")
    parser.add_argument("--tau", type=float, default=config.TAU)
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions (smoke test)")
    parser.add_argument("--no-warmup", action="store_true", help="skip the untimed warm-up call")
    parser.add_argument("--force", action="store_true", help="overwrite an existing results file")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    registry = CONFIGS[args.config]
    args.model = args.model or registry["model"]
    args.k = args.k if args.k is not None else registry["k"]

    items, split_path = load_split(args.split)
    if args.limit:
        items = items[: args.limit]
    items_by_id = {item["id"]: item for item in items}

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    model_suffix = f"_{args.model}" if args.model and args.model != registry["model"] else ""
    stem = f"{args.config}_{args.split}{model_suffix}" + ("_smoke" if args.limit else "")
    out_path = config.RESULTS_DIR / f"{stem}.jsonl"
    meta_path = config.RESULTS_DIR / f"{stem}.meta.json"
    if out_path.exists() and not args.force:
        sys.exit(f"{out_path} already exists. Use --force to overwrite it (the old results are lost).")

    meta = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "config": args.config, "split": args.split, "n_questions": len(items),
        "model": args.model, "judge_model": args.judge_model, "k": args.k, "tau": args.tau,
        "split_file": str(split_path), "split_sha256": file_sha256(split_path),
        "git_commit": git_commit(), "python": sys.version.split()[0],
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"Running config={args.config} split={args.split} model={args.model} "
          f"tau={args.tau} on {len(items)} questions...", file=sys.stderr)

    if not args.no_warmup:
        print("Warm-up call (not timed, not saved)...", file=sys.stderr)
        try:
            run_one({"id": "warmup", "question": WARMUP_QUESTION, "answerable": False},
                    args.config, args.model, args.k, args.tau)
        except Exception as error:  # noqa: BLE001 - a failing warm-up is reported, the run continues
            print(f"  warm-up failed: {error}", file=sys.stderr)

    rows: list[dict[str, Any]] = []
    with open(out_path, "w", encoding="utf-8") as handle:
        for i, item in enumerate(items, start=1):
            try:
                row = run_one(item, args.config, args.model, args.k, args.tau)
            except Exception as error:  # noqa: BLE001 - one bad question must not lose the run
                row = error_row(item, error)
            rows.append(row)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            if row["error"]:
                status = "ERROR " + row["error"]
            elif row["refused"] is None:
                status = "answered (B0, refusal not classified)"
            elif row["refused"]:
                status = "REFUSED/" + str(row["refusal_source"])
            else:
                status = "answered"
            latency = f"{row['latency_s']:.1f}s" if row["latency_s"] is not None else "-"
            print(f"  [{i}/{len(items)}] {row['id']}: {status} ({latency})", file=sys.stderr)

    summary = summarize(rows, args.config)
    ragas_scores = try_ragas(rows, items_by_id, args.judge_model) if args.judge_model else None
    if args.judge_model and args.judge_model == args.model:
        print("WARNING: the judge is the same model as the generator (self-evaluation bias).", file=sys.stderr)

    print("\n" + "=" * 72)
    print(f"config={args.config} split={args.split} model={args.model} tau={args.tau} "
          f"questions={summary['n_total']} (answerable {summary['n_answerable']}, "
          f"unanswerable {summary['n_unanswerable']}, errors {summary['n_errors']})")
    if summary["n_errors"]:
        print(f"  WARNING: {summary['n_errors']} question(s) crashed; metrics cover the others only.")
    print(f"  hit@5 (exact doc+page, answerable):    {fmt_rate(summary['hit_at_5'])}")
    print(f"  answer-support@5 (required facts):     {fmt_rate(summary['answer_support_at_5'])}")
    if summary["refusal_accuracy"] is None:
        print("  refusal accuracy (team metric):        not classified (B0, see note below)")
        print("  false refusals (answerable refused):   not classified (B0, see note below)")
        print("  correct refusals (unanswerable):       not classified (B0, see note below)")
    else:
        print(f"  refusal accuracy (team metric):        {fmt_rate(summary['refusal_accuracy'])}")
        print(f"  false refusals (answerable refused):   {fmt_rate(summary['false_refusals'])}"
              f"  [gate {summary['false_refusals_gate']}, llm {summary['false_refusals_llm']}]")
        print(f"  correct refusals (unanswerable):       {fmt_rate(summary['correct_refusals'])}"
              f"  [gate {summary['correct_refusals_gate']}, llm {summary['correct_refusals_llm']}]")
    print(f"  citations_valid (answered only):       {fmt_rate(summary['citations_valid'])}")
    if summary["latency_mean"] is not None:
        print(f"  latency: mean {summary['latency_mean']:.2f}s, median {summary['latency_median']:.2f}s")
    if ragas_scores:
        f_val, p_val = ragas_scores["faithfulness"], ragas_scores["context_precision"]
        print(f"  RAGAS faithfulness:       {'N/A' if f_val is None else f'{f_val:.3f}'} "
              f"(valid {ragas_scores['n_faithfulness']}/{ragas_scores['n_eligible']})")
        print(f"  RAGAS context precision:  {'N/A' if p_val is None else f'{p_val:.3f}'} "
              f"(valid {ragas_scores['n_context_precision']}/{ragas_scores['n_eligible']})")
    else:
        print("  RAGAS: not run (pass --judge-model) or skipped, see messages above")
    if args.config == "B0":
        print(f"  note: B0 has no retrieval, so hit@5 and answer-support do not apply. B0 may still\n"
              f"        refuse in its own words with no retrieval gate behind it — this is NOT "
              f"auto-detected.\n"
              f"        Read the 'answer' field of each row in {out_path.name} and judge manually.")
    print("=" * 72)

    # One summary table row per configuration (team orders).
    faith_cell = "N/A" if not ragas_scores or ragas_scores["faithfulness"] is None else f"{ragas_scores['faithfulness']:.3f}"
    prec_cell = "N/A" if not ragas_scores or ragas_scores["context_precision"] is None else f"{ragas_scores['context_precision']:.3f}"
    latency_cell = "N/A" if summary["latency_mean"] is None else f"{summary['latency_mean']:.2f}s"
    print("| config | split | n | hit@5 | refusal acc | citations_valid | mean latency | faithfulness | context precision |")
    print("|---|---|---|---|---|---|---|---|---|")
    print(f"| {args.config} | {args.split} | {summary['n_total']} | {cell(summary['hit_at_5'])} | "
          f"{cell(summary['refusal_accuracy'])} | {cell(summary['citations_valid'])} | {latency_cell} | "
          f"{faith_cell} | {prec_cell} |")

    print(f"Per-question results: {out_path}\nRun metadata:         {meta_path}")
    meta["summary"] = {k: v for k, v in summary.items()}
    meta["ragas"] = ragas_scores
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
