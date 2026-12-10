"""v0.1 pipeline: observation -> grounding -> classical search -> execution -> validation.

Information flow (ground truth is kept on the left, the planner only sees the right):

    ground-truth world (BlocksworldEnv)           planner side
    -----------------------------------           ------------
    true state --render--> camera image  ---->  grounder (oracle | replay)
    instruction text                     ---->        |
                                                GroundingResult (objects, atoms, goal)
                                                      |
                                                upstream search (A*, BFWS, IWK)
                                                      |
    true state <--execute-- action sequence  <--------+
    true goal  --validate--> goal achieved?

The oracle grounder is the only component that reads ground truth for the planner, and
every result produced with it is labelled ``uses_ground_truth_grounding=True``.
"""

from __future__ import annotations

import random
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from src import upstream
from src.environment.blocksworld import BlocksworldEnv, load_scenario
from src.evaluation.run_log import environment_info, result_type_for, utc_now, write_run_log
from src.execution.executor import PlanExecutor
from src.grounding.grounders import GroundingResult, LiveGroundingError, ReplayMissError, make_grounder
from src.planning.planner import PlanResult, plan as run_planner

DEFAULT_SCENARIO = upstream.PROJECT_ROOT / "scenarios" / "bw3_stack"
DEFAULT_RESULTS = upstream.PROJECT_ROOT / "results" / "offline"
DEFAULT_VLM_RESULTS = upstream.PROJECT_ROOT / "results" / "vlm"


@dataclass
class RunConfig:
    scenario_dir: str = str(DEFAULT_SCENARIO)
    grounding_mode: str = "oracle"            # oracle | replay | live
    planning_mode: str = "grounded_problem"   # grounded_problem | in_the_loop
    algorithm: str = "astar"                  # astar | bfws | iwk
    budget: int = 2000                        # search budget (expansions / observations)
    max_observations: int = 200               # perception budget for in_the_loop
    num_examples: int = 1                     # few-shot examples in the upstream prompts
    seed: int = 0
    results_dir: Optional[str] = None         # default: results/vlm for live, else results/offline
    replay_file: Optional[str] = None         # replay mode: recording to replay (default: scenario's)
    max_vlm_calls: int = 10                   # live mode: hard cap of API requests for this run
    write_log: bool = True

    def resolved_results_dir(self) -> Path:
        if self.results_dir:
            return Path(self.results_dir)
        return DEFAULT_VLM_RESULTS if self.grounding_mode == "live" else DEFAULT_RESULTS


def _set_diff(pred, true) -> Dict[str, Any]:
    p, t = set(pred), set(true)
    return {"exact_match": p == t, "missing": sorted(t - p), "extra": sorted(p - t)}


class Pipeline:
    def __init__(self, cfg: RunConfig):
        self.cfg = cfg
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        self.scenario = load_scenario(cfg.scenario_dir)
        self.env = BlocksworldEnv(self.scenario)
        stamp = utc_now().replace(":", "").replace("-", "")
        self.run_id = (f"{stamp}_{self.scenario.id}_{cfg.grounding_mode}_{cfg.planning_mode}_"
                       f"{cfg.algorithm}_s{cfg.seed}_{uuid.uuid4().hex[:6]}")
        self.results_dir = cfg.resolved_results_dir()
        self.workdir = self.results_dir / "runs" / self.run_id
        live_kwargs = {}
        if cfg.grounding_mode == "live":
            live_kwargs = {"max_calls": cfg.max_vlm_calls,
                           "recording_path": self.results_dir / "recordings" / f"{self.run_id}.json"}
        self.grounder = make_grounder(cfg.grounding_mode, self.scenario, self.env, self.workdir,
                                      num_examples=cfg.num_examples,
                                      replay_file=Path(cfg.replay_file) if cfg.replay_file else None,
                                      **live_kwargs)
        self.grounding: Optional[GroundingResult] = None
        self.plan_result: Optional[PlanResult] = None
        self.executor: Optional[PlanExecutor] = None
        self.failure_reason: Optional[str] = None
        self.log_path: Optional[Path] = None

    # -- stages ---------------------------------------------------------------
    def reset(self) -> None:
        """Reset the world and forget grounding, plan and execution."""
        self.env.reset()
        self.grounding = self.plan_result = self.executor = None
        self.failure_reason = None
        self.log_path = None

    def ground(self) -> Optional[GroundingResult]:
        try:
            self.grounding = self.grounder.ground(self.env.state, self.scenario.instruction,
                                                  f"{self.scenario.id}/initial")
        except (ReplayMissError, LiveGroundingError, ValueError) as e:  # recording / VLM / schema
            self.grounding = None
            self.failure_reason = f"grounding failed: {type(e).__name__}: {e}"
        return self.grounding

    def plan(self) -> Optional[PlanResult]:
        """Ground the current observation (from a fresh reset) and plan."""
        self.reset()
        if self.ground() is None:
            return None
        self.plan_result = run_planner(
            self.grounding, self.scenario, self.grounder, self.cfg.planning_mode,
            self.cfg.algorithm, self.cfg.budget, self.workdir, self.cfg.max_observations)
        if self.plan_result.solved:
            self.executor = PlanExecutor(self.env, self.plan_result.plan)
        else:
            self.failure_reason = f"planning failed: {self.plan_result.failure_reason}"
        return self.plan_result

    def run(self) -> Dict[str, Any]:
        """Complete offline run: reset, ground, plan, execute, validate, log."""
        self.plan()
        if self.executor is not None:
            self.executor.run()
        return self.finalize()

    # -- logging --------------------------------------------------------------
    def record(self) -> Dict[str, Any]:
        g, p, ex = self.grounding, self.plan_result, self.executor
        report = ex.report() if ex else None
        failure = self.failure_reason or (report.failure_reason if report else None)
        initial_true = self.env.atoms(self.env.initial_state)
        return {
            "run_id": self.run_id,
            "timestamp_utc": utc_now(),
            "result_type": result_type_for(bool(getattr(self.grounder, "vlm_derived", False))),
            "scenario_id": self.scenario.id,
            "seed": self.cfg.seed,
            "upstream_commit": upstream.upstream_commit(),
            "config": asdict(self.cfg),
            "environment": environment_info(),
            "grounding_mode": self.cfg.grounding_mode,
            "uses_ground_truth_grounding": bool(g.uses_ground_truth) if g else None,
            "grounding_provenance": g.provenance if g else None,
            # ground truth (evaluation side)
            "initial_state": initial_true,
            "goal_state": self.env.goal_atoms,
            # prediction (planner side)
            "predicted_objects": g.objects if g else None,
            "predicted_initial_state": g.init_atoms if g else None,
            "predicted_goal": g.goal_atoms if g else None,
            "grounding_eval": {
                "initial_state": _set_diff(g.init_atoms, initial_true),
                "goal": _set_diff(g.goal_atoms, self.env.goal_atoms),
            } if g else None,
            "planning_mode": self.cfg.planning_mode,
            "algorithm": self.cfg.algorithm,
            "budget": self.cfg.budget,
            "planning_time_s": p.planning_time_s if p else None,
            "search_count": p.search_count if p else None,
            "search_count_unit": p.search_count_unit if p else None,
            "perception_calls": p.perception_calls if p else None,
            "grounding_calls": (g.grounding_calls if g else 0) + (p.perception_calls if p else 0),
            "vlm_calls": int(getattr(self.grounder, "vlm_calls", 0)),  # real API requests in this run
            "vlm_model": getattr(self.grounder, "model_name", None),
            "vlm_recording": str(self.grounder.recording_path)
            if getattr(self.grounder, "vlm_calls", 0) else None,
            "plan_found": bool(p and p.solved),
            "plan": p.plan if p else None,
            "plan_length": p.plan_length if p and p.solved else None,
            "execution_status": report.status if report else "not_executed",
            "execution_success": bool(report and report.status == "succeeded"),
            "goal_achieved": bool(report and report.goal and report.goal.achieved),
            "final_state": self.env.atoms(),
            "failure_reason": failure,
            "execution": report.to_dict() if report else None,
            "grounding_trace": g.trace if g else None,
            "grounded_problem_pddl": p.grounded_problem_pddl if p else None,
        }

    def finalize(self) -> Dict[str, Any]:
        rec = self.record()
        if self.cfg.write_log and self.log_path is None:
            self.log_path = write_run_log(rec, self.results_dir)
        rec["log_path"] = str(self.log_path) if self.log_path else None
        return rec
