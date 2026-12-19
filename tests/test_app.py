import gc
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture(scope="module", autouse=True)
def release_models():
    """Streamlit caches the models for the whole process; drop them before other tests load T5."""
    yield
    st.cache_resource.clear()
    gc.collect()


def _app():
    return AppTest.from_file(APP, default_timeout=180).run()


def test_post_gets_a_verdict_with_cited_evidence():
    at = _app()
    at.text_area(key="post").set_value("the great barrier reef had mass bleaching from marine heatwaves 😢 https://t.co/x")
    at.button(key="check").click().run()
    assert not at.exception
    assert "SUPPORTS" in at.success[0].value
    texts = [t.value for t in at.text]
    assert texts[0] == "the great barrier reef had mass bleaching from marine heatwaves"
    assert any(t.startswith("Cited: ev009") for t in texts)

    # Picking another post must drop the old verdict.
    at.button[0].click().run()
    assert not at.success and not at.text


def test_off_topic_example_gets_no_verdict():
    at = _app()
    next(b for b in at.button if b.label == "Off topic").click().run()
    at.button(key="check").click().run()
    assert not at.exception
    assert not at.success and not at.error
    assert "NOT_ENOUGH_INFO" in at.info[0].value


def test_empty_post_asks_for_input_instead_of_a_verdict():
    at = _app()
    at.button(key="check").click().run()
    assert not at.exception
    assert any("Paste a post" in w.value for w in at.warning)
    assert not at.text
