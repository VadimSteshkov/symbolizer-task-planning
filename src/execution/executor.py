"""Step-by-step plan execution on the ground-truth environment, and goal validation.

Execution is where the planner's belief (grounded symbols) meets the real world
(the upstream simulator with the true problem): an action that is not applicable in
the *true* state is reported as an execution failure, and goal achievement is judged
against the *true* goal of the scenario, never against the grounded goal.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import List, Optional

from src.environment.blocksworld import BlocksworldEnv, IllegalActionError


@dataclass
class StepRecord:
    index: int
    action: str
    executed: bool
    atoms_after: List[str]
    error: Optional[str] = None


@dataclass
class GoalValidation:
    achieved: bool
    true_goal: List[str]
    unsatisfied: List[str]


@dataclass
class ExecutionReport:
    status: str                                  # ready | running | succeeded | failed
    steps_executed: int
    plan_length: int
    steps: List[StepRecord] = field(default_factory=list)
    goal: Optional[GoalValidation] = None
    failure_reason: Optional[str] = None

    def to_dict(self):
        return asdict(self)


class PlanExecutor:
    """Executes a plan (canonical action strings) one action at a time."""

    def __init__(self, env: BlocksworldEnv, plan: List[str]):
        self.env = env
        self.plan = list(plan)
        self.index = 0
        self.steps: List[StepRecord] = []
        self.status = "ready"
        self.failure_reason: Optional[str] = None

    @property
    def done(self) -> bool:
        return self.status in ("succeeded", "failed")

    def step(self) -> Optional[StepRecord]:
        """Execute the next action; finishes with goal validation after the last one."""
        if self.done:
            return None
        if self.index >= len(self.plan):
            self._finish()
            return None
        self.status = "running"
        action = self.plan[self.index]
        try:
            self.env.step(action)
            rec = StepRecord(self.index, action, True, self.env.atoms())
        except IllegalActionError as e:
            rec = StepRecord(self.index, action, False, self.env.atoms(), error=str(e))
            self.steps.append(rec)
            self.status = "failed"
            self.failure_reason = f"illegal action at step {self.index + 1}: {action}"
            return rec
        self.steps.append(rec)
        self.index += 1
        if self.index >= len(self.plan):
            self._finish()
        return rec

    def run(self) -> "ExecutionReport":
        while not self.done:
            self.step()
        return self.report()

    def validate_goal(self) -> GoalValidation:
        return GoalValidation(
            achieved=self.env.is_goal(),
            true_goal=self.env.goal_atoms,
            unsatisfied=self.env.unsatisfied_goal_atoms(),
        )

    def _finish(self) -> None:
        goal = self.validate_goal()
        if goal.achieved:
            self.status = "succeeded"
        else:
            self.status = "failed"
            self.failure_reason = f"plan executed but true goal not achieved; unsatisfied: {goal.unsatisfied}"

    def report(self) -> ExecutionReport:
        return ExecutionReport(
            status=self.status, steps_executed=sum(s.executed for s in self.steps),
            plan_length=len(self.plan), steps=list(self.steps),
            goal=self.validate_goal() if self.done else None,
            failure_reason=self.failure_reason,
        )
