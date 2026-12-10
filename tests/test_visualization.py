"""SVG drawing and the Streamlit app (driven headlessly with streamlit.testing.AppTest)."""

from pathlib import Path

import pytest

from src.visualization.svg import state_svg

LABELS = {"red": "A", "blue": "B", "green": "C"}
APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_svg_initial_and_goal():
    svg = state_svg(["(ontable red)", "(ontable blue)", "(ontable green)", "(handempty)"], LABELS)
    assert svg.startswith("<svg") and svg.endswith("</svg>")
    for colour in ("red", "blue", "green"):
        assert svg.count(f'data-cube="{colour}"') == 1
        assert f"url(#bw-cube-{colour})" in svg
    goal = state_svg(["(on green blue)", "(on red green)"], LABELS, partial=True)
    assert goal.count("stroke-dasharray") == 3


def test_svg_holding_draws_cube_in_gripper():
    from src.visualization.svg import layout
    svg = state_svg(["(holding red)", "(ontable blue)", "(ontable green)"], LABELS)
    assert svg.count('data-cube="red"') == 1 and ">A<" in svg
    pose = layout(["(holding red)", "(ontable blue)", "(ontable green)"], LABELS)
    assert pose.grip == 1.0 and pose.cubes["red"][1] < pose.cubes["blue"][1]  # held above the table


def test_plan_list_uses_markers_not_emoji():
    from src.visualization.panels import legend_html, plan_html
    html = plan_html(["(pick-up green)", "(stack green blue)", "(pick-up red)"], LABELS,
                     executed=[True], next_index=1)
    assert 'bw-step done' in html and 'bw-step next' in html and 'bw-step pending' in html
    assert html.count('class="bw-chip"') == 4          # green; green, blue; red
    assert not any(e in html for e in ("✅", "❌", "▶️", "⬜"))
    legend = legend_html(LABELS)
    assert [legend.count(f'title="{c}"') for c in ("red", "blue", "green")] == [1, 1, 1]
    assert "= red" not in legend


def test_set_scores():
    from src.visualization.panels import set_scores
    assert set_scores(["a", "b"], ["a", "b"]) == (1.0, 1.0, 1.0)
    p, r, f1 = set_scores(["a", "x"], ["a", "b"])
    assert (p, r) == (0.5, 0.5) and abs(f1 - 0.5) < 1e-9
    assert set_scores([], ["a"]) == (0.0, 0.0, 0.0)


def test_transition_frames_end_in_the_real_after_state():
    from src.environment.blocksworld import BlocksworldEnv, load_scenario
    from src.pipeline import DEFAULT_SCENARIO
    from src.visualization.svg import key_poses, layout, transition_frames
    env = BlocksworldEnv(load_scenario(DEFAULT_SCENARIO))
    gx = None
    for action in ["(pick-up green)", "(stack green blue)", "(pick-up red)", "(stack red green)"]:
        before = env.atoms()
        env.step(action)
        after = env.atoms()
        poses = key_poses(before, after, action, LABELS, 3, gx)
        frames, gx = transition_frames(before, after, action, LABELS, gripper_x=gx)
        assert poses[0].cubes == layout(before, LABELS, 3, poses[0].gripper[0]).cubes
        assert poses[-1].cubes == layout(after, LABELS, 3, gx).cubes
        assert len(frames) > 10 and all(f.startswith("<svg") for f in frames)
    assert env.is_goal()


@pytest.fixture()
def app(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("SYMBOLIZER_RESULTS_DIR", str(tmp_path))
    monkeypatch.setenv("SYMBOLIZER_ANIM_DELAY", "0")
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert not at.exception
    return at


def _button(at, label):
    return next(b for b in at.button if b.label == label)


def test_app_generate_step_execute_reset(app, tmp_path):
    assert "no plan yet" in app.info[0].value.lower()
    _button(app, "Generate Plan").click().run()
    assert not app.exception
    assert any("Plan ready (4 actions)" in i.value for i in app.info)
    _button(app, "Next Step").click().run()
    assert any("executed 1/4" in i.value for i in app.info)
    _button(app, "Execute Plan").click().run()
    assert app.success and "GOAL ACHIEVED" in app.success[0].value
    assert list(tmp_path.glob("*.json")), "run log written"
    _button(app, "Reset").click().run()
    assert not app.exception and "no plan yet" in app.info[0].value.lower()


def test_app_play_animates_whole_plan(app, tmp_path):
    _button(app, "Generate Plan").click().run()
    _button(app, "▶ Play").click().run()
    assert not app.exception
    assert app.success and "GOAL ACHIEVED" in app.success[0].value
    assert list(tmp_path.glob("*.json")), "run log written"


def test_results_page_shows_an_evaluation_run(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from scripts.eval_grounding import main as eval_main
    from tests.test_eval_grounding import gt_replay
    eval_main(["--grounding", "replay", "--replay-file", str(gt_replay(tmp_path / "gt.json", 2)),
               "--limit", "2", "--out", str(tmp_path / "eval")])
    monkeypatch.setenv("SYMBOLIZER_EVAL_DIR", str(tmp_path / "eval"))
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    at.sidebar.radio[0].set_value("Results").run()
    assert not at.exception
    assert [m.label for m in at.metric] == ["Objects F1", "Predicates F1", "Goal F1"]
    assert at.metric[0].value == "1.000"
    assert any("OFFLINE" in md.value for md in at.markdown)  # ground-truth replay is labelled


def test_results_page_without_runs(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("SYMBOLIZER_EVAL_DIR", str(tmp_path / "none"))
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    at.sidebar.radio[0].set_value("Results").run()
    assert not at.exception and "No evaluation run yet" in at.info[0].value


def test_app_replay_mode(app):
    app.sidebar.selectbox[0].select("replay").run()
    _button(app, "Generate Plan").click().run()
    _button(app, "Execute Plan").click().run()
    assert not app.exception and "GOAL ACHIEVED" in app.success[0].value
