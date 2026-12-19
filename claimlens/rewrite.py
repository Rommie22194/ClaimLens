"""Model normalizer: a seq2seq correction model applied after the rule normalizer.

The rule normalizer removes links, mentions and emojis, splits hashtags and expands slang, but it
cannot fix typos. A T5 model fine-tuned for grammar and spelling correction (on JFLEG) runs on its
output. It was chosen on dev over Flan-T5, which mostly copied the input back.
Run the dev comparison: python -m claimlens.rewrite
"""

import json
import random
import time

from claimlens.normalize import normalize_post

REWRITER_MODEL = "vennify/t5-base-grammar-correction"  # license: CC BY-NC-SA 4.0 (non-commercial)
REWRITER_REVISION = "9e4a09d21dca1072a69302df9261289d03c3ed78"
REWRITER_PREFIX = "grammar: "

# (model, prompt template). The prompts were the best of two tried per Flan-T5 size.
CANDIDATES = (
    ("google/flan-t5-small", "Fix the spelling and remove hashtags, emojis and slang from this text: {}"),
    ("google/flan-t5-base", "Fix the spelling and remove hashtags, emojis and slang from this text: {}"),
    (REWRITER_MODEL, REWRITER_PREFIX + "{}"),
)
SELECTION_CLAIMS = 100


class Rewriter:
    def __init__(self, model: str = REWRITER_MODEL, template: str = REWRITER_PREFIX + "{}",
                 revision: str | None = REWRITER_REVISION, keep_trailing_tags: bool = False):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        revision = revision if model == REWRITER_MODEL else None
        self.tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model, revision=revision)
        self.template, self.keep_trailing_tags = template, keep_trailing_tags

    def rewrite_many(self, posts: list[str], batch_size: int = 16) -> list[str]:
        """Rule-normalize each post, then let the model correct it. Deterministic (beam search)."""
        cleaned = [normalize_post(p, self.keep_trailing_tags) for p in posts]
        out = []
        for i in range(0, len(cleaned), batch_size):
            batch = [self.template.format(t) for t in cleaned[i:i + batch_size]]
            ids = self.tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=256)
            generated = self.model.generate(**ids, max_new_tokens=128, num_beams=4)
            out += self.tokenizer.batch_decode(generated, skip_special_tokens=True)
        return out

    def __call__(self, post: str) -> str:
        return self.rewrite_many([post])[0]


def compare_on_dev() -> dict:
    """Word overlap with the clean claim on noisy dev posts, for the rule normalizer and each model."""
    from claimlens.data import load_climate_fever, select_split
    from claimlens.noise import noisy_claims
    from claimlens.retrieve import tokenize

    dev = select_split(load_climate_fever()[0], "dev")
    sample = random.Random(0).sample(dev, SELECTION_CLAIMS)
    noisy = [c.text for c in noisy_claims(sample, seed=0)]

    def overlap(outputs):
        scores = [len(set(tokenize(c.text)) & set(tokenize(o))) / len(set(tokenize(c.text)) | set(tokenize(o)))
                  for c, o in zip(sample, outputs)]
        return round(sum(scores) / len(scores), 4)

    rows = [{"normalizer": "rule only", "overlap": overlap([normalize_post(p, keep_trailing_tags=True) for p in noisy])}]
    for model, template in CANDIDATES:
        start = time.time()
        outputs = Rewriter(model, template, keep_trailing_tags=True).rewrite_many(noisy)
        rows.append({"normalizer": f"rule + {model}", "prompt": template, "overlap": overlap(outputs),
                     "seconds": round(time.time() - start), "example": outputs[0]})
    return {"split": "dev", "claims": SELECTION_CLAIMS, "noise_seed": 0,
            "metric": "Jaccard word overlap with the clean claim", "clean_example": sample[0].text,
            "noisy_example": noisy[0], "runs": rows}


def main() -> None:
    from claimlens.evaluate import RESULTS_DIR

    result = compare_on_dev()
    out = RESULTS_DIR / "rewriter_selection_dev.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for row in result["runs"]:
        print(f"{row['overlap']:.3f}  {row['normalizer']}")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
