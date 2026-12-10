"""Blocksworld environment for the v0.1 prototype.

The *ground-truth* world is the upstream ``PddlFileSimulator`` (a black-box PDDLGym
simulator) loaded with the scenario's problem file and the upstream Blocksworld domain.
Camera images are produced with the upstream PDDLGym Blocksworld renderer, i.e. the same
kind of image the paper's VLM grounds.

Nothing in this module is visible to the planner: the planner only receives grounded
symbols (see ``src.grounding``) and, in the in-the-loop mode, the simulator's
``get_actions``/``step`` black-box interface.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional, Set

from src import upstream

import matplotlib.pyplot as plt  # noqa: E402  (after upstream sets MPLBACKEND)
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from symbolizer.search_eval.simulator.pddl_file_simulator import PddlFileSimulator  # noqa: E402


class IllegalActionError(ValueError):
    """Raised when an action is not applicable in the current ground-truth state."""


# ---------------------------------------------------------------------------
# Scenario
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Scenario:
    id: str
    description: str
    root: Path
    domain_file: Path
    problem_file: Path
    instruction: str
    cube_labels: dict = field(default_factory=dict)
    grounding_domain_name: str = "blocks"
    replay_file: Optional[Path] = None


def _resolve(path_str: str, root: Path) -> Path:
    if path_str.startswith("upstream:"):
        return upstream.UPSTREAM_ROOT / path_str[len("upstream:"):]
    p = Path(path_str)
    return p if p.is_absolute() else root / p


def load_scenario(scenario_dir: str | Path) -> Scenario:
    """Load ``<scenario_dir>/scenario.json``."""
    root = Path(scenario_dir).resolve()
    cfg = json.loads((root / "scenario.json").read_text(encoding="utf-8"))
    replay = cfg.get("replay_file")
    return Scenario(
        id=cfg["id"],
        description=cfg.get("description", ""),
        root=root,
        domain_file=_resolve(cfg["domain_file"], root),
        problem_file=_resolve(cfg["problem_file"], root),
        instruction=cfg["instruction"],
        cube_labels=cfg.get("cube_labels", {}),
        grounding_domain_name=cfg.get("grounding_domain_name", "blocks"),
        replay_file=_resolve(replay, root) if replay else None,
    )


# ---------------------------------------------------------------------------
# Canonical string forms (shared by grounding, planning, execution, logging)
# ---------------------------------------------------------------------------

def _name(v) -> str:
    return str(getattr(v, "name", v)).split(":")[0].lower()


def literal_to_str(lit) -> str:
    """PDDLGym literal/action -> canonical PDDL string, e.g. ``(on green blue)``."""
    args = " ".join(_name(v) for v in lit.variables)
    name = lit.predicate.name.lower()
    return f"({name} {args})" if args else f"({name})"


def literals_to_strs(lits: Iterable) -> List[str]:
    return sorted(literal_to_str(l) for l in lits)


def goal_literals(goal) -> list:
    """Upstream goals are a ``Literal`` or a ``LiteralConjunction``."""
    return list(goal.literals) if hasattr(goal, "literals") else [goal]


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

class BlocksworldEnv:
    """Ground-truth Blocksworld world backed by the upstream ``PddlFileSimulator``."""

    def __init__(self, scenario: Scenario):
        self.scenario = scenario
        self.sim = PddlFileSimulator(str(scenario.domain_file), str(scenario.problem_file))
        self.state = None
        self.initial_state = None
        self.history: List[str] = []
        self.reset()

    # -- lifecycle ---------------------------------------------------------
    def reset(self):
        """Reset the world to the scenario's initial state."""
        self.state = self.sim.reset()
        self.initial_state = self.state
        self.history = []
        return self.state

    # -- queries -------------------------------------------------------------
    def atoms(self, state=None) -> List[str]:
        return literals_to_strs((state or self.state).literals)

    @property
    def objects(self) -> List[str]:
        return sorted(_name(o) for o in self.state.objects)

    @property
    def goal_atoms(self) -> List[str]:
        """Ground-truth goal (for evaluation only; never passed to the planner)."""
        return literals_to_strs(goal_literals(self.sim.chosen_goal))

    def legal_actions(self, state=None) -> List[str]:
        return sorted(literal_to_str(a) for a in self.sim.get_actions(state or self.state))

    def is_goal(self, state=None) -> bool:
        """Ground-truth goal test (upstream ``check_goal``)."""
        return bool(self.sim.is_goal(state or self.state))

    def unsatisfied_goal_atoms(self, state=None) -> List[str]:
        have = set(self.atoms(state))
        return [g for g in self.goal_atoms if g not in have]

    # -- transitions ----------------------------------------------------------
    def _find_action(self, action: str, state):
        for a in self.sim.get_actions(state):
            if literal_to_str(a) == action:
                return a
        return None

    def step(self, action: str):
        """Apply ``action`` (canonical string) to the ground-truth state.

        Raises :class:`IllegalActionError` if it is not applicable.
        """
        lit = self._find_action(action, self.state)
        if lit is None:
            raise IllegalActionError(
                f"{action} is not applicable in the current state; legal: {self.legal_actions()}"
            )
        self.state = self.sim.step(self.state, lit)
        self.history.append(action)
        return self.state

    # -- camera -------------------------------------------------------------
    def render(self, state=None) -> np.ndarray:
        """RGB image of the state, drawn by the upstream PDDLGym Blocksworld renderer."""
        from pddlgym.rendering import blocks_render
        try:
            arr = blocks_render((state or self.state).literals)
        finally:
            plt.close("all")  # upstream renderer leaves figures open
        return np.asarray(Image.fromarray(arr).convert("RGB"))

    def save_observation(self, path: str | Path, state=None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(self.render(state)).save(path)
        return path


def stacks_from_atoms(atoms: Iterable[str]) -> tuple[list[list[str]], Optional[str]]:
    """Towers (bottom -> top) and the held block, from canonical atom strings.

    Works for full states and for partial descriptions such as goals; blocks that are
    only mentioned as ``on`` targets are treated as tower bottoms.
    """
    on: dict[str, str] = {}
    bottoms: Set[str] = set()
    held = None
    for a in atoms:
        parts = a.strip("()").split()
        if not parts:
            continue
        pred, args = parts[0], parts[1:]
        if pred == "on" and len(args) == 2:
            on[args[1]] = args[0]  # below -> above
        elif pred == "ontable" and args:
            bottoms.add(args[0])
        elif pred == "holding" and args:
            held = args[0]
    above = set(on.values())
    bottoms |= {b for b in on if b not in above}
    stacks = []
    for b in sorted(bottoms):
        tower, cur, seen = [b], b, {b}
        while cur in on and on[cur] not in seen:
            cur = on[cur]
            tower.append(cur)
            seen.add(cur)
        stacks.append(tower)
    return stacks, held
