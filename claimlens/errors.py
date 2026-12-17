"""Error analysis of the clean end-to-end run. Run: python -m claimlens.errors

1. Take every test claim (DISPUTED left out) that the tuned rule gets wrong.
2. Draw a seeded sample of 50 and give each one a mechanical stage: did retrieval find gold
   evidence or not. This part needs no judgment.
3. Join the hand-assigned causes in docs/error_labels.csv and count them.

Writes results/error_sample.jsonl (everything a labeler needs to see) and results/error_causes.json.
"""

import csv
import json
import random
from collections import Counter
from pathlib import Path

from claimlens.data import RAW_PATH, download, load_climate_fever, select_split
from claimlens.e2e import judge_all, predict, scored
from claimlens.evaluate import RESULTS_DIR
from claimlens.schema import Claim, Judgment, Verdict
from claimlens.verify import RULE

SAMPLE_SIZE = 50
SAMPLE_SEED = 0
OUTVOTED_ENTAILMENT = 0.5
LABELS_PATH = Path(__file__).resolve().parent.parent / "docs" / "error_labels.csv"

# Stage, from the data alone.
STAGES = {
    "retrieval_miss": "The claim has gold evidence, and none of it is in the top 5.",
    "no_gold_evidence": "Annotators found no sentence that supports or refutes the claim.",
    "verdict_miss": "Gold evidence is in the top 5, and the verdict is still wrong.",
}
# Cause, assigned by reading the claim and the five passages. One cause per failure: the first
# step of the pipeline that went wrong.
CAUSES = {
    "no_relevant_passage": "None of the five passages bears on the claim.",
    "nli_missed_support": "A passage supports the claim, and NLI gives it entailment under the threshold.",
    "nli_missed_refute": "A passage refutes the claim, and NLI gives it contradiction under the threshold.",
    "nli_false_support": "No passage supports the claim, and a topical passage passes the low entailment threshold.",
    "nli_false_refute": "No passage refutes the claim, and a related passage passes the contradiction threshold.",
    "needs_reasoning": "The answer needs numbers, several passages together, or background knowledge.",
    "questionable_gold": "The gold label is doubtful, or the claim is an opinion or too vague to check.",
}


def evidence_labels(path: Path = RAW_PATH) -> dict[tuple[str, str], str]:
    """(claim id, evidence id) -> the annotators' label for that sentence."""
    labels = {}
    with open(download(path), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                for ev in row["evidences"]:
                    labels[(row["claim_id"], ev["evidence_id"])] = ev["evidence_label"]
    return labels


def stage(claim: Claim, retrieved: list[str]) -> str:
    if not claim.evidence_ids:
        return "no_gold_evidence"
    return "verdict_miss" if set(retrieved) & set(claim.evidence_ids) else "retrieval_miss"


def failures(claims: list[Claim], predicted: list[Verdict]) -> list[tuple[Claim, Verdict]]:
    return [(c, p) for c, p in zip(claims, predicted) if p is not c.label]


def sample(rows: list, n: int = SAMPLE_SIZE, seed: int = SAMPLE_SEED) -> list:
    """A seeded uniform sample, kept in input order so the output is easy to diff."""
    picked = set(random.Random(seed).sample(range(len(rows)), min(n, len(rows))))
    return [r for i, r in enumerate(rows) if i in picked]


def record(claim: Claim, pred: Verdict, judgments: list[Judgment], texts: dict, ev_labels: dict) -> dict:
    retrieved = [j.hit.evidence.id for j in judgments]
    return {
        "id": claim.id, "claim": claim.text, "gold": claim.label.value, "predicted": pred.value,
        "stage": stage(claim, retrieved),
        "passages": [{
            "id": j.hit.evidence.id, "text": texts[j.hit.evidence.id],
            "annotated": ev_labels.get((claim.id, j.hit.evidence.id)),
            "entailment": round(j.entailment, 4), "contradiction": round(j.contradiction, 4),
        } for j in judgments],
    }


def read_labels(path: Path = LABELS_PATH) -> dict[str, str]:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8", newline="") as f:
        return {row["id"]: row["cause"] for row in csv.DictReader(f)}


def main() -> None:
    claims, corpus = load_climate_fever()
    test = scored(select_split(claims, "test"))
    judgments = judge_all(select_split(claims, "test"), "test")
    wrong = failures(test, predict(test, judgments, RULE))
    texts, ev_labels = {e.id: e.text for e in corpus}, evidence_labels()

    picked = [record(c, p, judgments[c.id], texts, ev_labels) for c, p in sample(wrong)]
    with open(RESULTS_DIR / "error_sample.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in picked)

    all_stages = Counter(stage(c, [j.hit.evidence.id for j in judgments[c.id]]) for c, _ in wrong)
    # The rule lets the single most confident passage win, so a stray contradiction can beat a strong support.
    outvoted = sum(p is Verdict.REFUTES and max(j.entailment for j in judgments[c.id]) >= OUTVOTED_ENTAILMENT
                   for c, p in wrong)
    labels = read_labels()
    unknown = {cid: cause for cid, cause in labels.items() if cause not in CAUSES}
    if unknown:
        raise ValueError(f"Unknown causes in {LABELS_PATH}: {unknown}")
    missing = [r["id"] for r in picked if r["id"] not in labels]
    result = {
        "split": "test", "claims": len(test), "failures": len(wrong), "sample": len(picked),
        "sample_seed": SAMPLE_SEED, "rule": vars(RULE),
        "stage_all_failures": dict(all_stages.most_common()),
        f"refutes_despite_entailment_ge_{OUTVOTED_ENTAILMENT}": outvoted,
        "stage_sample": dict(Counter(r["stage"] for r in picked).most_common()),
        "cause_sample": dict(Counter(labels[r["id"]] for r in picked if r["id"] in labels).most_common()),
        "cause_by_stage": {s: dict(Counter(labels[r["id"]] for r in picked
                                           if r["stage"] == s and r["id"] in labels).most_common())
                           for s in STAGES},
        "unlabeled": missing,
    }
    (RESULTS_DIR / "error_causes.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
