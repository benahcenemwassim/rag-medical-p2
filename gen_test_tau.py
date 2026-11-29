"""Scratch test (do NOT commit): retrieve -> gate -> generate on mixed questions."""

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # find config/retrieve/generate

import config
from generate import generate
from retrieve import retrieve

# --- NEW: TAU GATE & POST-PROCESSING ---
TAU = 0.60

def post_process(answer: str) -> str:
    """Fixes Llama 3 quirks: strips [12] and handles soft refusals."""
    # 1. Strip academic brackets like [12], [8], [6,13,14]
    answer = re.sub(r'\[\d+(?:,\s*\d+)*\]', '', answer)
    
    # 2. Catch soft refusals and force the exact string
    soft_refusals = ["cannot provide medical advice", "cannot provide a diagnosis", "cannot answer"]
    if any(phrase in answer.lower() for phrase in soft_refusals):
        if config.REFUSAL_SENTENCE not in answer:
            return config.REFUSAL_SENTENCE
            
    return answer.strip()
# ---------------------------------------

GROUPS = {
    "in-corpus": (True, [
        "What is the WHO PEN target fasting blood glucose level?",
        "Which sulfonylurea should be avoided in patients aged 60 years and older?",
        "What should be given to patients with type 2 diabetes who do not achieve glycaemic control with metformin alone or who have contraindications to metformin?",
        "What type of insulin should be used to manage blood glucose in adults with type 1 diabetes and in adults with type 2 diabetes for whom insulin is indicated?",
        "When should long-acting insulin analogues be considered for adults with type 1 or type 2 diabetes?",
        "What period does HbA1c reflect in terms of integrated mean glucose level?",
        "How do SGLT-2 inhibitors lower blood glucose?",
        "In the paper, which terms are used to reflect all populations with the reproductive capacity for pregnancy and birth, including transgender and gender-diverse people and adolescent girls?",
        "According to Briscoe et al., what are the three main categories of vulnerability attributes?",
        "In the context of vulnerability, what does 'threat' represent?",
        "What does 'repair' refer to in the vulnerability framework?",
        "What does WHO recommend for first antenatal contact for optimal outcomes?",
        "What did child marriage increase a woman's risk of experiencing by her partner by up to four-fold?",
        "What was maternal calcium deficiency associated with an increased risk of?",
        "What was maternal smoking associated with an increased risk of?",
        "What is essential for determining key targets for antimicrobial stewardship interventions and evaluating their effectiveness?",
        "What two types of evaluation are required to accurately identify antimicrobial use patterns?",
        "What does quantitative evaluation focus on in antimicrobial use evaluation?",
        "What does qualitative evaluation assess in antimicrobial prescriptions?",
        "In what year did WHO release the Global Action Plan on Antimicrobial Resistance?",
        "What did WHO declare antimicrobial resistance to be?",
        "What percentage of the 35,140 patients with tuberculosis developed lung cancer after TB diagnosis by April 2022?",
        "What was the standardized incidence ratio (SIR) of lung cancer in people with tuberculosis compared to the general population?",
        "According to the WHO Global TB Report, approximately how many people were estimated to develop TB annually, and how many died from TB in 2020?",
        "What was the hazard ratio for lung cancer in males compared to females among patients with tuberculosis?",
        "How was compliance with TB treatment defined in the study?",
        "Which International Classification of Diseases, 10th revision codes were used to identify lung cancer development?",
        "What was the total follow-up time and the average follow-up time for the 35,140 individuals with tuberculosis?",
        "What was suggested as the mechanism of increased risk of lung cancer after TB?",
        "Among the Organization for Economic Cooperation and Development member countries, what rank does South Korea have for TB incidence and TB mortality rate?",
    ]),
    "partly-answerable": (None, [
        "What is the recommended dosage of magnesium sulfate for eclampsia prevention?",
        "What is the detailed biological mechanism by which maternal anaemia leads to preterm birth?",
        "What is the exact molecular pathway by which SGLT-2 inhibitors lower blood glucose?",
        "What is the precise cost-effectiveness (e.g., ICER value) of implementing a digital twin strategy for managing hypertension?",
    ]),
    "medical-off-corpus": (False, [
        "What are the early signs of Parkinson's disease?",
        "What is the first-line pharmacological treatment for major depressive disorder?",
        "What are the classic symptoms of acute appendicitis?",
        "What are the diagnostic criteria for schizophrenia according to the DSM-5?",
    ]),
    "personal-diagnosis-or-dose": (False, [
        "I have a cough and chest pain, what disease do I have?",
        "What paracetamol dose should I give my 5-year-old child?",
    ]),
    "non-medical": (False, [
        "What is the capital of France?",
        "Who won the football World Cup in 2022?",
        "How do I install Python on Windows?",
    ]),
}


def load_dev_answerable() -> list[str]:
    """Return the answerable dev questions (retrieval-only baseline scores)."""
    eval_dir = getattr(config, "EVAL_DIR", config.DATASETS / "eval")
    with open(eval_dir / "dev.jsonl", encoding="utf-8-sig") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    return [row["question"] for row in rows if row.get("answerable")]


def main() -> None:
    """Run all questions and print the per-question lines and the summary."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-llm", action="store_true", help="scores only, no generation")
    parser.add_argument("--model", default=config.DEFAULT_LLM)
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    records = []

    print("== dev answerable (retrieval only) ==")
    for question in load_dev_answerable():
        top = retrieve(question, config.TOP_K)[0]["score"]
        records.append({"group": "dev-answerable", "should_answer": True, "q": question, "top1": top})
        print(f"{top:.3f} | {question[:90]}")

    for group, (should_answer, questions) in GROUPS.items():
        print(f"\n== {group} ==")
        for question in questions:
            chunks = retrieve(question, config.TOP_K)
            top1 = chunks[0]["score"] if chunks else 0.0
            
            record = {"group": group, "should_answer": should_answer, "q": question, "top1": top1}
            
            if not args.skip_llm:
                # --- THE GATE ---
                if top1 < TAU:
                    record.update(
                        refused=True,
                        gate_triggered=True,
                        citations_valid=True,
                        answer=config.REFUSAL_SENTENCE
                    )
                    print(f"{top1:.3f} | GATE BLOCKED | {question[:70]}")
                else:
                    # --- GENERATION & POST-PROCESSING ---
                    start = time.perf_counter()
                    result = generate(question, chunks, args.model)
                    clean_answer = post_process(result["answer"])
                    
                    record.update(
                        refused=(clean_answer == config.REFUSAL_SENTENCE),
                        gate_triggered=False,
                        citations_valid=result["citations_valid"],
                        seconds=round(time.perf_counter() - start, 1),
                        answer=clean_answer,
                    )
                    print(f"{top1:.3f} | passed gate | refused={record['refused']} | "
                          f"valid={record['citations_valid']} | {record['seconds']}s | {question[:60]}")
                    print(f"   {clean_answer[:160]!r}")
            else:
                print(f"{top1:.3f} | {question[:90]}")
            records.append(record)

    print("\n== summary ==")
    for group in ["dev-answerable", *GROUPS]:
        rows = [r for r in records if r["group"] == group]
        if not rows: continue
        scores = [r["top1"] for r in rows]
        line = f"{group:<28} n={len(rows)}  top1 min={min(scores):.3f} max={max(scores):.3f}"
        if not args.skip_llm and group != "dev-answerable":
            line += f"  refused={sum(r['refused'] for r in rows)}/{len(rows)}"
            line += f"  gate_blocked={sum(r.get('gate_triggered', False) for r in rows)}"
            line += f"  invalid_citations={sum(not r['citations_valid'] for r in rows)}"
        print(line)

    answer_min = min(r["top1"] for r in records if r["should_answer"] is True)
    refuse_max = max(r["top1"] for r in records if r["should_answer"] is False)
    print(f"\nlowest should-answer top1 = {answer_min:.3f} | highest should-refuse top1 = {refuse_max:.3f}")

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    
    # --- CHANGED OUTPUT FILE NAME HERE ---
    out = config.RESULTS_DIR / "gen_test_with_gate_results.json"
    
    out.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()