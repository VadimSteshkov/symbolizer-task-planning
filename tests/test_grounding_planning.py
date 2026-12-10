"""Grounding back-ends (oracle / replay through upstream code) and upstream planner integration."""

import copy
import json
import shutil

import pytest

from src.environment.blocksworld import BlocksworldEnv, load_scenario
from src.grounding.grounders import (OracleGrounder, ReplayGrounder, ReplayMissError,
                                     str_to_upstream_atom, upstream_atom_to_str)
from src.pipeline import DEFAULT_SCENARIO
from src.planning.planner import ALGORITHMS, plan

OPTIMAL_PLAN = ["(pick-up green)", "(stack green blue)", "(pick-up red)", "(stack red green)"]


def make_scenario_with_replay(tmp_path, mutate):
    """Copy bw3_stack to tmp_path and apply ``mutate`` to its replay responses."""
    dst = tmp_path / "scenario"
    shutil.copytree(DEFAULT_SCENARIO, dst)
    data = json.loads((dst / "replay_responses.json").read_text(encoding="utf-8"))
    mutate({(r["stage"], r["observation_id"]): r for r in data["responses"]}, data)
    (dst / "replay_responses.json").write_text(json.dumps(data), encoding="utf-8")
    return load_scenario(dst)


@pytest.fixture()
def scenario():
    return load_scenario(DEFAULT_SCENARIO)


@pytest.fixture()
def env(scenario):
    return BlocksworldEnv(scenario)


# -- conversions ------------------------------------------------------------------

@pytest.mark.parametrize("atom", ["(on green blue)", "(ontable red)", "(handempty)"])
def test_atom_round_trip(atom):
    assert upstream_atom_to_str(str_to_upstream_atom(atom)) == atom


# -- oracle -----------------------------------------------------------------------

def test_oracle_is_ground_truth_and_labelled(env, scenario):
    g = OracleGrounder(env).ground(env.state, scenario.instruction, "bw3_stack/initial")
    assert g.mode == "oracle" and g.uses_ground_truth and "ORACLE" in g.provenance
    assert g.init_atoms == env.atoms() and g.goal_atoms == env.goal_atoms
    assert g.vlm_calls == 0


# -- replay (upstream grounding code path) ----------------------------------------

def test_replay_runs_upstream_grounding(env, scenario, tmp_path):
    grounder = ReplayGrounder(scenario, env, tmp_path)
    g = grounder.ground(env.state, scenario.instruction, "bw3_stack/initial")
    assert g.mode == "replay" and not g.uses_ground_truth
    assert "HAND-AUTHORED" in g.provenance
    assert g.object_names == ["blue", "green", "red"]
    assert g.goal_atoms == ["(on green blue)", "(on red green)"]
    assert g.grounding_calls == 3 and g.vlm_calls == 0
    stages = [t["stage"] for t in g.trace]
    assert stages == ["objects", "predicates", "goal"]
    # prompts were built by upstream code (few-shot example + current request)
    assert "retrieve all objects" in g.trace[0]["request"]["final_prompt"]
    assert g.trace[0]["request"]["n_messages"] >= 3
    assert (tmp_path / "observation_bw3_stack_initial.png").exists()


def test_replay_restores_upstream_module(env, scenario, tmp_path):
    import symbolizer.ssr_parsing.ssr_parsing as ssr
    before = ssr.get_structured_output_parsed
    ReplayGrounder(scenario, env, tmp_path).ground(env.state, scenario.instruction, "bw3_stack/initial")
    assert ssr.get_structured_output_parsed is before


def test_replay_missing_recording_raises(env, scenario, tmp_path):
    with pytest.raises(ReplayMissError):
        ReplayGrounder(scenario, env, tmp_path).ground(env.state, scenario.instruction, "unknown/obs")


def test_replay_invalid_object_rejected_by_upstream_schema(tmp_path):
    def mutate(resp, _):
        resp[("predicates", "bw3_stack/initial")]["response"]["grounded_predicates"].append(
            {"predicate_type": "Ontable", "x": {"name": "purple"}})
    sc = make_scenario_with_replay(tmp_path, mutate)
    env = BlocksworldEnv(sc)
    with pytest.raises(ValueError):  # pydantic ValidationError from the upstream schema
        ReplayGrounder(sc, env, tmp_path / "w").ground(env.state, sc.instruction, "bw3_stack/initial")


# -- planner integration ------------------------------------------------------------

@pytest.mark.parametrize("algorithm", sorted(ALGORITHMS))
@pytest.mark.parametrize("mode", ["grounded_problem", "in_the_loop"])
def test_upstream_search_finds_valid_plan(env, scenario, tmp_path, algorithm, mode):
    grounder = OracleGrounder(env)
    g = grounder.ground(env.state, scenario.instruction, "bw3_stack/initial")
    res = plan(g, scenario, grounder, mode, algorithm, budget=2000, workdir=tmp_path)
    assert res.solved, res.failure_reason
    # validate the plan on the ground-truth environment
    for a in res.plan:
        env.step(a)
    assert env.is_goal()
    assert res.plan_length == 4  # optimal length for this scenario (checked by hand)
    assert res.search_count > 0 and res.search_count_unit in ("expansions", "observations")
    if mode == "in_the_loop":
        assert res.perception_calls > 0
    else:
        assert "(:goal" in res.grounded_problem_pddl


def test_grounded_problem_contains_only_grounded_symbols(env, scenario, tmp_path):
    grounder = ReplayGrounder(scenario, env, tmp_path)
    g = grounder.ground(env.state, scenario.instruction, "bw3_stack/initial")
    res = plan(g, scenario, grounder, "grounded_problem", "astar", 2000, tmp_path)
    assert res.solved and res.plan == OPTIMAL_PLAN
    assert (tmp_path / "grounded_problem.pddl").read_text() == res.grounded_problem_pddl


def test_perception_budget_is_enforced(env, scenario, tmp_path):
    grounder = OracleGrounder(env)
    g = grounder.ground(env.state, scenario.instruction, "bw3_stack/initial")
    res = plan(g, scenario, grounder, "in_the_loop", "astar", 2000, tmp_path, max_observations=2)
    assert not res.solved and "perception budget exhausted" in res.failure_reason
    assert res.perception_calls == 2


def test_negated_goal_is_reported_not_silently_dropped(env, scenario, tmp_path):
    grounder = OracleGrounder(env)
    g = copy.deepcopy(grounder.ground(env.state, scenario.instruction, "bw3_stack/initial"))
    g.negated_goal_atoms = ["(on red blue)"]
    res = plan(g, scenario, grounder, "grounded_problem", "astar", 2000, tmp_path)
    assert not res.solved and "negated" in res.failure_reason
