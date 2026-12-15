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

    args = parser.parse_args()
    query = args.post if args.raw else normalize_post(args.post)
    print(f"Query: {query}\n")
    hits = build_retriever(args.retriever, load_corpus(args.corpus)).search(query, k=args.k)
    if not hits:
        print("No evidence found.")
    for rank, hit in enumerate(hits, 1):
        print(f"[{rank}] {hit.evidence.id} ({hit.score:.2f}) {hit.evidence.title}")
        print(f"    {hit.evidence.text}\n")


if __name__ == "__main__":
    main()
