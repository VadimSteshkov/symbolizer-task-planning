"""Planning with the original SYMBOLIZER search algorithms.

Two planning modes, both taken from upstream entry points:

``grounded_problem`` (upstream ``examples/run_example.py``)
    The grounded objects / atoms / goal are assembled into a PDDL problem with the
    upstream ``build_problem_pddl``; search runs on an upstream ``PddlFileSimulator``
    loaded with that *grounded* problem. Grounding errors therefore show up as a wrong
    plan or no plan -- exactly what the later grounding-error experiments need.

``in_the_loop`` (upstream ``experiments/run_search_comparison.py``)
    Model-free search: successors come from the black-box world simulator
    (``get_actions`` / ``step``), while every visited state is *perceived* through the
    grounder (oracle or replay) and the goal-count heuristic and goal test are computed
    on the perceived atoms against the *grounded* goal. Differences to the upstream
    ``VLMSearchWrapper`` (documented in docs/ARCHITECTURE.md): no cumulative union of
    observed atoms, no VLM action ordering, goal test on perceived atoms instead of the
    hidden true state, and a hard perception budget.

Search algorithms and parameters follow ``experiments/run_planning_benchmark.run_one``:
``AStarLLM`` + goal-count (``WithGoalCountH``), ``BFWS(max_width=2, K=1)``,
``IWK(max_width=2, K=1)``.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from src import upstream
from src.environment.blocksworld import Scenario, literal_to_str
from src.grounding.grounders import (GroundingResult, LiveGroundingError, ReplayMissError,
                                     str_to_upstream_atom)

from symbolizer.search_eval.search.iw import AStarLLM, BFWS, IWK  # noqa: E402
from symbolizer.search_eval.simulator.pddl_file_simulator import PddlFileSimulator  # noqa: E402

with upstream.upstream_cwd():
    # Upstream benchmark helpers (importing this module also installs upstream's
    # generic AStarLLM state key, exactly as in the paper's benchmark run).
    from experiments.run_planning_benchmark import GoalWrapper, WithGoalCountH  # noqa: E402
    from examples.run_example import build_problem_pddl  # noqa: E402

ALGORITHMS = {
    "astar": "A* + goal-count heuristic (upstream AStarLLM + WithGoalCountH)",
    "bfws": "Best-First Width Search, width<=2, K=1 (upstream BFWS)",
    "iwk": "Iterated Width, width<=2, K=1 (upstream IWK)",
}
PLANNING_MODES = ("grounded_problem", "in_the_loop")


class PerceptionBudgetExceeded(RuntimeError):
    pass


@dataclass
class PlanResult:
    algorithm: str
    planning_mode: str
    solved: bool
    plan: List[str] = field(default_factory=list)
    search_count: Optional[int] = None    # value returned by the upstream search (None: aborted)
    search_count_unit: str = ""           # "expansions" (A*) or "observations" (IW/BFWS)
    budget: int = 0
    planning_time_s: float = 0.0
    perception_calls: int = 0             # grounder calls made during search (in_the_loop)
    failure_reason: Optional[str] = None
    grounded_problem_pddl: Optional[str] = None

    @property
    def plan_length(self) -> int:
        return len(self.plan)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["plan_length"] = self.plan_length
        return d


def make_search(algorithm: str, budget: int):
    if algorithm == "astar":
        return AStarLLM(max_num_expansions=budget), "expansions"
    if algorithm == "bfws":
        return BFWS(max_width=2, K=1, max_num_observations=budget), "observations"
    if algorithm == "iwk":
        return IWK(max_width=2, K=1, max_num_observations=budget), "observations"
    raise ValueError(f"unknown algorithm {algorithm!r}; choose from {sorted(ALGORITHMS)}")


def _run_search(sim, algorithm: str, budget: int, result: PlanResult) -> PlanResult:
    search, unit = make_search(algorithm, budget)
    result.search_count_unit = unit
    t0 = time.perf_counter()
    try:
        init = sim.reset()
        if sim.is_goal(init):  # upstream search returns [] for "already solved" and "failed"
            plan, count = [], 0
            result.solved = True
        else:
            plan, count = search.search(sim, init)
            result.solved = bool(plan)
        result.plan = [literal_to_str(a) for a in plan]
        result.search_count = int(count)
        if not result.solved:
            result.failure_reason = f"no plan found within budget ({budget} {unit})"
    except PerceptionBudgetExceeded as e:
        result.solved, result.failure_reason = False, str(e)
    except (ReplayMissError, LiveGroundingError) as e:  # missing recording / VLM budget or error
        result.solved, result.failure_reason = False, f"grounding failed during search: {e}"
    result.planning_time_s = time.perf_counter() - t0
    return result


# ---------------------------------------------------------------------------
# Mode A: plan on the grounded problem
# ---------------------------------------------------------------------------

def plan_grounded_problem(grounding: GroundingResult, domain_file: Path, algorithm: str,
                          budget: int, workdir: Path, problem_name: str = "grounded") -> PlanResult:
    result = PlanResult(algorithm=algorithm, planning_mode="grounded_problem", solved=False, budget=budget)
    if grounding.negated_goal_atoms:
        result.failure_reason = ("grounded goal contains negated atoms, which upstream "
                                 f"build_problem_pddl does not encode: {grounding.negated_goal_atoms}")
        return result
    if not grounding.goal_atoms:
        result.failure_reason = "grounded goal is empty"
        return result
    pddl = build_problem_pddl(
        str(domain_file), grounding.objects,
        [str_to_upstream_atom(a) for a in grounding.init_atoms],
        [str_to_upstream_atom(a) for a in grounding.goal_atoms],
        problem_name=problem_name,
    )
    result.grounded_problem_pddl = pddl
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    problem_path = workdir / "grounded_problem.pddl"
    problem_path.write_text(pddl, encoding="utf-8")
    try:
        base = PddlFileSimulator(str(domain_file), str(problem_path))
    except Exception as e:  # malformed grounding -> unparsable problem
        result.failure_reason = f"grounded problem could not be loaded: {type(e).__name__}: {e}"
        return result
    sim = WithGoalCountH(base) if algorithm == "astar" else base
    return _run_search(sim, algorithm, budget, result)


# ---------------------------------------------------------------------------
# Mode B: model-free search with perception in the loop
# ---------------------------------------------------------------------------

class PerceptionLoopSimulator:
    """Black-box world simulator whose states are only seen through the grounder."""

    def __init__(self, world_sim, grounder, goal_atoms: List[str], max_observations: int):
        self._world = world_sim
        self._grounder = grounder
        self._goal = list(goal_atoms)
        self.chosen_goal = GoalWrapper(self._goal)  # read by upstream BFWS/SIW
        self.max_observations = max_observations
        self.observations = 0
        self._cache: Dict[frozenset, List[str]] = {}

    # black-box dynamics (upstream simulator interface)
    def reset(self):
        return self._world.reset()

    def get_actions(self, state):
        return self._world.get_actions(state)

    def step(self, state, action):
        return self._world.step(state, action)

    # perception
    def _perceive(self, state) -> List[str]:
        key = frozenset(map(str, state.literals))  # cache key only (opaque state handle)
        if key not in self._cache:
            if self.observations >= self.max_observations:
                raise PerceptionBudgetExceeded(
                    f"perception budget exhausted ({self.max_observations} observations)")
            self.observations += 1
            self._cache[key] = self._grounder.observe(state)
        return self._cache[key]

    def make_observation(self, state):
        return {"atoms": set(self._perceive(state))}

    def score_state_with_heuristic(self, state):
        """Same goal-count score as upstream WithGoalCountH / VLMSearchWrapper."""
        atoms = set(self._perceive(state))
        sat = sum(1 for g in self._goal if g in atoms)
        return {"heuristic_score": int(10 * sat / len(self._goal)) if self._goal else 10}

    def is_goal(self, state) -> bool:
        atoms = set(self._perceive(state))
        return all(g in atoms for g in self._goal)


def plan_in_the_loop(grounding: GroundingResult, scenario: Scenario, grounder, algorithm: str,
                     budget: int, max_observations: int) -> PlanResult:
    result = PlanResult(algorithm=algorithm, planning_mode="in_the_loop", solved=False, budget=budget)
    if not grounding.goal_atoms:
        result.failure_reason = "grounded goal is empty"
        return result
    world = PddlFileSimulator(str(scenario.domain_file), str(scenario.problem_file))
    sim = PerceptionLoopSimulator(world, grounder, grounding.goal_atoms, max_observations)
    result = _run_search(sim, algorithm, budget, result)
    result.perception_calls = sim.observations
    return result


def plan(grounding: GroundingResult, scenario: Scenario, grounder, planning_mode: str,
         algorithm: str, budget: int, workdir: Path, max_observations: int = 200) -> PlanResult:
    if planning_mode == "grounded_problem":
        return plan_grounded_problem(grounding, scenario.domain_file, algorithm, budget, workdir,
                                     problem_name=f"grounded_{scenario.id}")
    if planning_mode == "in_the_loop":
        return plan_in_the_loop(grounding, scenario, grounder, algorithm, budget, max_observations)
    raise ValueError(f"unknown planning mode {planning_mode!r}; choose from {PLANNING_MODES}")
