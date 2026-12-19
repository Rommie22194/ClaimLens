import argparse
from pathlib import Path

from claimlens.normalize import normalize_post
from claimlens.retrieve import RETRIEVERS, build_retriever, load_corpus

DEFAULT_CORPUS = Path(__file__).resolve().parent.parent / "data" / "sample_corpus.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser(prog="claimlens", description="Fact-check social media posts against retrieved evidence.")
    sub = parser.add_subparsers(dest="command", required=True)

    search = sub.add_parser("search", help="Retrieve evidence for a post.")
    search.add_argument("post", help="The social media post to check.")
    search.add_argument("-k", type=int, default=3, help="Number of evidence passages.")
    search.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    search.add_argument("--raw", action="store_true", help="Skip post normalization.")
    search.add_argument("--retriever", choices=RETRIEVERS, default="bm25")

    check = sub.add_parser("check", help="Retrieve evidence and return a verdict with citations.")
    check.add_argument("post", help="The social media post to check.")
    check.add_argument("-k", type=int, default=5, help="Number of evidence passages the verifier reads.")
    check.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    check.add_argument("--raw", action="store_true", help="Skip post normalization.")
    check.add_argument("--model-normalize", action="store_true",
                       help="After the rule normalizer, correct the post with a T5 correction model.")
    check.add_argument("--retriever", choices=RETRIEVERS, default="hybrid+rerank")

    args = parser.parse_args()
    if args.command == "check":
        run_check(args)
        return
    query = args.post if args.raw else normalize_post(args.post)
    print(f"Query: {query}\n")
    hits = build_retriever(args.retriever, load_corpus(args.corpus)).search(query, k=args.k)
    if not hits:
        print("No evidence found.")
    for rank, hit in enumerate(hits, 1):
        print(f"[{rank}] {hit.evidence.id} ({hit.score:.2f}) {hit.evidence.title}")
        print(f"    {hit.evidence.text}\n")


def run_check(args) -> None:
    from claimlens.verify import NLIVerifier, check

    retriever = build_retriever(args.retriever, load_corpus(args.corpus))
    if args.raw:
        normalize = None
    elif args.model_normalize:
        from claimlens.rewrite import Rewriter
        normalize = Rewriter()
    else:
        normalize = normalize_post
    result = check(args.post, retriever, NLIVerifier(), k=args.k, normalize=normalize)
    print(f"Claim:   {result.query}")
    print(f"Verdict: {result.verdict.value}\n")
    cited = {e.id for e in result.citations}
    print("Evidence read (E = entails, C = contradicts, N = neutral):")
    for j in result.judgments:
        mark = "*" if j.hit.evidence.id in cited else " "
        ignored = "" if j.hit.relevant else "  (off topic, not counted)"
        print(f" {mark} {j.hit.evidence.id}  E {j.entailment:.2f}  C {j.contradiction:.2f}  N {j.neutral:.2f}{ignored}")
        print(f"     {j.hit.evidence.text}")
    print("\n* = cited as the reason for the verdict" if cited else "\nNo passage settles the claim.")


if __name__ == "__main__":
    main()
