"""Smoke tests: the Streamlit app renders all tabs for both formats (needs the trained models)."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app" / "streamlit_app.py")
pytestmark = pytest.mark.skipif(not (ROOT / "models" / "ODI" / "similar_situations.joblib").exists(),
                                reason="run the pipeline first to create models/")


def _run():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(APP, default_timeout=120).run()


def _count(at, css_class: str) -> int:
    """How many custom HTML components with this class are on the page (score rows, win bars)."""
    return sum(m.value.count(f'class="{css_class}') for m in at.markdown)


def test_overs_to_balls_rejects_impossible_ball_counts():
    from predict import overs_to_balls
    assert overs_to_balls(18.3) == 111 and overs_to_balls(20.0) == 120
    with pytest.raises(ValueError):
        overs_to_balls(18.7)


def test_invalid_overs_shows_error_and_keeps_other_tabs():
    at = _run()
    at.number_input(key="T20_b_overs").set_value(18.7).run()
    assert not at.exception
    assert any("not a valid overs value" in e.value for e in at.error)
    assert _count(at, "pred-row") == 4  # score tab still shows its 3 models + baseline
    assert _count(at, "win-row") == 0   # win bars are withheld


@pytest.mark.parametrize("fmt", ["T20", "ODI"])
def test_app_renders_every_competition(fmt):
    at = _run()
    at.button_group(key="format").set_value(fmt).run()
    assert not at.exception
    assert _count(at, "pred-row") == 4 and _count(at, "win-row") == 3
    for competition in at.selectbox(key=f"{fmt}_a_comp").options:
        at.selectbox(key=f"{fmt}_a_comp").set_value(competition).run()
        at.selectbox(key=f"{fmt}_b_comp").set_value(competition).run()
        assert not at.exception, competition
