"""End-to-end offline pipeline, step-by-step execution, grounding-error propagation, logging, CLI."""

import csv
import json

import pytest

from scripts.run_offline import main as cli_main
from src.pipeline import Pipeline, RunConfig
from tests.test_grounding_planning import OPTIMAL_PLAN, make_scenario_with_replay

REQUIRED_LOG_FIELDS = [
    "scenario_id", "seed", "upstream_commit", "grounding_mode", "initial_state", "goal_state",
    "predicted_initial_state", "predicted_goal", "algorithm", "planning_time_s", "search_count",
    "vlm_calls", "plan_length", "execution_success", "goal_achieved", "failure_reason",
    "result_type", "uses_ground_truth_grounding",
]


def run(tmp_path, **kw):
    cfg = RunConfig(results_dir=str(tmp_path / "results"), **kw)
    return Pipeline(cfg).run()


@pytest.mark.parametrize("grounding", ["oracle", "replay"])
@pytest.mark.parametrize("algorithm", ["astar", "bfws", "iwk"])
def test_complete_offline_run(tmp_path, grounding, algorithm):
    rec = run(tmp_path, grounding_mode=grounding, algorithm=algorithm)
    assert rec["plan_found"] and rec["plan"] == OPTIMAL_PLAN
    assert rec["execution_success"] and rec["goal_achieved"] and rec["failure_reason"] is None
    assert rec["final_state"] == ["(clear red)", "(handempty)", "(on green blue)",
                                  "(on red green)", "(ontable blue)"]
    assert rec["result_type"] == "offline_development" and rec["vlm_calls"] == 0
    assert rec["uses_ground_truth_grounding"] is (grounding == "oracle")
    assert rec["grounding_eval"]["initial_state"]["exact_match"]


def test_log_files_contain_required_fields(tmp_path):
    rec = run(tmp_path, grounding_mode="replay", seed=7)
    data = json.loads(open(rec["log_path"], encoding="utf-8").read())
    for k in REQUIRED_LOG_FIELDS:
        assert k in data, k
    assert data["seed"] == 7 and len(data["upstream_commit"]) == 40
    assert data["grounding_trace"][0]["stage"] == "objects"
    rows = list(csv.DictReader(open(tmp_path / "results" / "runs.csv", encoding="utf-8")))
    assert len(rows) == 1 and rows[0]["run_id"] == rec["run_id"]
    assert rows[0]["result_type"] == "offline_development"


def test_step_by_step_execution_and_reset(tmp_path):
    p = Pipeline(RunConfig(results_dir=str(tmp_path), write_log=False))
    p.plan()
    ex = p.executor
    assert ex.status == "ready" and ex.plan == OPTIMAL_PLAN
    rec1 = ex.step()
    assert rec1.executed and "(holding green)" in rec1.atoms_after and ex.status == "running"
    while not ex.done:
        ex.step()
    assert ex.status == "succeeded" and p.env.is_goal()
    p.reset()
    assert p.executor is None and not p.env.is_goal()


def test_wrong_initial_grounding_fails_on_true_goal(tmp_path):
    """Replay says green is already on blue; the plan is built on that belief."""
    def mutate(resp, _):
        resp[("predicates", "bw3_stack/initial")]["response"]["grounded_predicates"] = [
            {"predicate_type": "Clear", "x": {"name": "red"}},
            {"predicate_type": "Clear", "x": {"name": "green"}},
            {"predicate_type": "Ontable", "x": {"name": "red"}},
            {"predicate_type": "Ontable", "x": {"name": "blue"}},
            {"predicate_type": "On", "x": {"name": "green"}, "y": {"name": "blue"}},
            {"predicate_type": "Handempty"},
        ]
    sc = make_scenario_with_replay(tmp_path, mutate)
    rec = run(tmp_path, scenario_dir=str(sc.root), grounding_mode="replay")
    assert rec["plan"] == ["(pick-up red)", "(stack red green)"]   # planned on the wrong belief
    assert rec["execution_status"] == "failed" and not rec["goal_achieved"]
    assert "(on green blue)" in rec["failure_reason"]
    assert not rec["grounding_eval"]["initial_state"]["exact_match"]


def test_wrong_goal_grounding_is_detected(tmp_path):
    def mutate(resp, _):
        resp[("goal", "bw3_stack/instruction")]["response"]["grounded_predicates"] = [
            {"predicate_type": "On", "x": {"name": "blue"}, "y": {"name": "green"}},
        ]
    sc = make_scenario_with_replay(tmp_path, mutate)
    rec = run(tmp_path, scenario_dir=str(sc.root), grounding_mode="replay")
    assert rec["plan_found"] and not rec["goal_achieved"]
    assert rec["grounding_eval"]["goal"]["missing"] == ["(on green blue)", "(on red green)"]


def test_misperceived_tower_gives_illegal_action(tmp_path):
    def mutate(resp, _):
        resp[("predicates", "bw3_stack/initial")]["response"]["grounded_predicates"] = [
            {"predicate_type": "On", "x": {"name": "red"}, "y": {"name": "blue"}},
            {"predicate_type": "Clear", "x": {"name": "red"}},
            {"predicate_type": "Clear", "x": {"name": "green"}},
            {"predicate_type": "Ontable", "x": {"name": "blue"}},
            {"predicate_type": "Ontable", "x": {"name": "green"}},
            {"predicate_type": "Handempty"},
        ]
    sc = make_scenario_with_replay(tmp_path, mutate)
    rec = run(tmp_path, scenario_dir=str(sc.root), grounding_mode="replay")
    assert rec["plan"][0] == "(unstack red blue)"
    assert rec["execution_status"] == "failed"
    assert rec["failure_reason"].startswith("illegal action at step 1")


def test_cli_single_and_all(tmp_path, capsys):
    assert cli_main(["--results-dir", str(tmp_path), "--grounding", "replay"]) == 0
    assert cli_main(["--results-dir", str(tmp_path), "--all"]) == 0
    out = capsys.readouterr().out
    assert out.count("goal_achieved=True") == 10
    assert "skipped replay/in_the_loop" in out
