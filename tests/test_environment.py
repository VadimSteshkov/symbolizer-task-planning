"""Environment: initialisation, legal/illegal actions, transitions, goal test, reset, camera."""

import pytest

from src.environment.blocksworld import (BlocksworldEnv, IllegalActionError, load_scenario,
                                         stacks_from_atoms)
from src.pipeline import DEFAULT_SCENARIO

OPTIMAL_PLAN = ["(pick-up green)", "(stack green blue)", "(pick-up red)", "(stack red green)"]


@pytest.fixture()
def env():
    return BlocksworldEnv(load_scenario(DEFAULT_SCENARIO))


def test_scenario_uses_upstream_domain():
    sc = load_scenario(DEFAULT_SCENARIO)
    assert sc.domain_file.exists()
    assert "upstream" in sc.domain_file.parts and sc.domain_file.name == "domain.pddl"
    assert sc.cube_labels == {"red": "A", "blue": "B", "green": "C"}


def test_initial_state(env):
    assert env.objects == ["blue", "green", "red"]
    assert env.atoms() == ["(clear blue)", "(clear green)", "(clear red)", "(handempty)",
                           "(ontable blue)", "(ontable green)", "(ontable red)"]
    assert env.goal_atoms == ["(on green blue)", "(on red green)"]
    assert not env.is_goal()
    assert stacks_from_atoms(env.atoms()) == ([["blue"], ["green"], ["red"]], None)


def test_legal_actions_initial(env):
    assert env.legal_actions() == ["(pick-up blue)", "(pick-up green)", "(pick-up red)"]


@pytest.mark.parametrize("action", ["(stack red blue)", "(put-down red)", "(unstack red blue)",
                                    "(pick-up yellow)", "(fly red)"])
def test_illegal_actions_are_rejected(env, action):
    before = env.atoms()
    with pytest.raises(IllegalActionError):
        env.step(action)
    assert env.atoms() == before and env.history == []


def test_transition_pick_up(env):
    env.step("(pick-up green)")
    atoms = env.atoms()
    assert "(holding green)" in atoms and "(handfull)" in atoms
    assert "(ontable green)" not in atoms and "(handempty)" not in atoms
    assert env.legal_actions() == ["(put-down green)", "(stack green blue)", "(stack green red)"]
    # hand is full: a second pick-up is illegal
    with pytest.raises(IllegalActionError):
        env.step("(pick-up red)")


def test_goal_reached_after_plan_and_reset(env):
    for a in OPTIMAL_PLAN:
        env.step(a)
    assert env.is_goal() and env.unsatisfied_goal_atoms() == []
    assert stacks_from_atoms(env.atoms()) == ([["blue", "green", "red"]], None)
    env.reset()
    assert not env.is_goal() and env.history == []
    assert env.atoms() == env.atoms(env.initial_state)


def test_partial_progress_is_not_goal(env):
    for a in OPTIMAL_PLAN[:2]:
        env.step(a)
    assert not env.is_goal()
    assert env.unsatisfied_goal_atoms() == ["(on red green)"]


def test_render_uses_upstream_renderer(env, tmp_path):
    img = env.render()
    assert img.ndim == 3 and img.shape[2] == 3 and img.shape[0] > 100
    p = env.save_observation(tmp_path / "obs.png")
    assert p.exists() and p.stat().st_size > 1000


def test_stacks_from_partial_goal():
    stacks, held = stacks_from_atoms(["(on green blue)", "(on red green)"])
    assert stacks == [["blue", "green", "red"]] and held is None
    stacks, held = stacks_from_atoms(["(ontable blue)", "(holding red)"])
    assert stacks == [["blue"]] and held == "red"
