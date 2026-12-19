"""Streamlit demo. Run: streamlit run app.py

Paste a post, see the normalized claim, the verdict, and every passage the verifier read. It runs
the same `check` function as `python -m claimlens check`.
"""

import streamlit as st

from claimlens.__main__ import DEFAULT_CORPUS
from claimlens.covert import load_covert
from claimlens.data import load_climate_fever
from claimlens.normalize import normalize_post
from claimlens.retrieve import build_retriever, load_corpus
from claimlens.schema import CheckResult, Verdict
from claimlens.verify import NLIVerifier, check

CORPORA = {
    "Sample: 12 climate facts": lambda: load_corpus(DEFAULT_CORPUS),
    "Climate-FEVER: 5,240 Wikipedia sentences": lambda: load_climate_fever()[1],
    "CoVERT: 717 COVID-19 snippets": lambda: load_covert()[1],
}
NORMALIZERS = ("Rules", "Rules + T5 correction", "None (raw post)")
# The last two failed until the trailing-hashtag and off-topic fixes described in the README.
EXAMPLES = {
    "Coral reefs": "the great barrier reef had mass bleaching from marine heatwaves 😢 https://t.co/x",
    "Sea level": "@user lol sea levels havent risen at all since 1900 🙄 #ClimateHoax",
    "Trailing hashtag": "the great barrier reef had mass bleaching from marine heatwaves 😢 #ClimateCrisis",
    "Off topic": "@user my cat learned to open the fridge today 😹",
}
VERDICTS = {
    Verdict.SUPPORTS: (st.success, "The NLI model reads the cited evidence as supporting this post."),
    Verdict.REFUTES: (st.error, "The NLI model reads the cited evidence as contradicting this post."),
    Verdict.NOT_ENOUGH_INFO: (st.info, "No passage settles the claim."),
}


# Models are loaded once per server process and shared by every session.
@st.cache_resource(show_spinner="Indexing the evidence corpus...")
def get_retriever(corpus_name: str):
    return build_retriever("hybrid+rerank", CORPORA[corpus_name]())


@st.cache_resource(show_spinner="Loading the NLI model...")
def get_verifier() -> NLIVerifier:
    return NLIVerifier()


@st.cache_resource(show_spinner="Loading the T5 correction model...")
def get_rewriter():
    from claimlens.rewrite import Rewriter

    return Rewriter()


def get_normalizer(name: str):
    if name == "Rules":
        return normalize_post
    return get_rewriter() if name == "Rules + T5 correction" else None


def clear_result() -> None:
    """Any input change drops the old verdict, so it never sits under a post it was not about."""
    st.session_state.pop("result", None)


def use_example(post: str) -> None:
    st.session_state.post = post
    clear_result()


def show(result: CheckResult, corpus_name: str) -> None:
    st.subheader("Normalized claim")
    st.text(result.query)

    st.subheader("Verdict")
    box, meaning = VERDICTS[result.verdict]
    box(f"**{result.verdict.value}**: {meaning}")

    st.subheader("Evidence read")
    st.caption(f"Corpus: {corpus_name}. Scores are NLI probabilities and are not calibrated.")
    cited = {e.id for e in result.citations}
    if not result.judgments:
        st.write("No passage was retrieved.")
    for j in result.judgments:
        with st.container(border=True):
            # st.text, not markdown: passages and posts are other people's text.
            st.text(("Cited: " if j.hit.evidence.id in cited else "") + f"{j.hit.evidence.id} | {j.hit.evidence.title}")
            st.text(j.hit.evidence.text)
            st.caption(f"Entails {j.entailment:.3f} · Contradicts {j.contradiction:.3f} · Neutral {j.neutral:.3f}"
                       + ("" if j.hit.relevant else " · Off topic, not counted"))


def main() -> None:
    st.set_page_config(page_title="ClaimLens", page_icon="🔎")
    st.title("ClaimLens")
    st.write("Check a social media post against retrieved evidence.")

    with st.sidebar:
        corpus_name = st.selectbox("Evidence corpus", list(CORPORA), key="corpus", on_change=clear_result)
        normalizer = st.radio("Normalizer", NORMALIZERS, key="normalizer", on_change=clear_result)
        st.caption("The first check with a new corpus or model downloads and indexes it, which can take minutes.")
        st.warning("Research demo, often wrong: verdict macro-F1 is 0.45 on Climate-FEVER and 0.24 on "
                   "real COVID-19 tweets. Read the evidence, not only the verdict.")

    for column, (name, post) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items()):
        column.button(name, on_click=use_example, args=(post,), width="stretch")
    post = st.text_area("Post", key="post", on_change=clear_result,
                        placeholder="Paste a post, or pick an example above.")

    if st.button("Check", type="primary", key="check"):
        if not post.strip():
            st.warning("Paste a post first.")
        else:
            st.session_state.result = check(post, get_retriever(corpus_name), get_verifier(),
                                            normalize=get_normalizer(normalizer))
    if "result" in st.session_state:
        show(st.session_state.result, corpus_name)


if __name__ == "__main__":
    main()
