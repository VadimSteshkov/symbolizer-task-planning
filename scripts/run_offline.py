#!/usr/bin/env python3
"""Run the pipeline and write a structured log. Offline by default (no API calls).

Examples (from the repository root):
    python -m scripts.run_offline
    python -m scripts.run_offline --grounding replay --algorithm bfws
    python -m scripts.run_offline --planning-mode in_the_loop --algorithm iwk
    python -m scripts.run_offline --all          # every offline mode x algorithm combination

Live (real Gemini requests on the free tier; needs .env, see .env.example):
    python -m scripts.run_offline --grounding live --allow-live --max-vlm-calls 3
Replay a live recording at no cost:
    python -m scripts.run_offline --grounding replay --replay-file results/vlm/recordings/<run_id>.json
"""

from __future__ import annotations

import argparse
import itertools
import sys

from src.grounding.grounders import LiveGroundingError
from src.pipeline import DEFAULT_SCENARIO, Pipeline, RunConfig
from src.planning.planner import ALGORITHMS, PLANNING_MODES


def _summary(rec) -> str:
    gt = " [GROUND-TRUTH GROUNDING]" if rec["uses_ground_truth_grounding"] else ""
    lines = [
        f"run {rec['run_id']}  ({rec['result_type']}){gt}",
        f"  grounding={rec['grounding_mode']}  planning={rec['planning_mode']}  algorithm={rec['algorithm']}",
        f"  plan_found={rec['plan_found']}  plan_length={rec['plan_length']}  "
        f"{rec['search_count_unit']}={rec['search_count']}  time={rec['planning_time_s'] or 0:.4f}s  "
        f"grounding_calls={rec['grounding_calls']}  vlm_calls={rec['vlm_calls']}",
    ]
    for i, a in enumerate(rec["plan"] or [], 1):
        lines.append(f"    {i}. {a}")
    lines.append(f"  execution={rec['execution_status']}  goal_achieved={rec['goal_achieved']}"
                 + (f"  failure={rec['failure_reason']}" if rec["failure_reason"] else ""))
    lines.append(f"  log: {rec['log_path']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default=str(DEFAULT_SCENARIO))
    ap.add_argument("--grounding", choices=["oracle", "replay", "live"], default="oracle")
    ap.add_argument("--planning-mode", choices=PLANNING_MODES, default="grounded_problem")
    ap.add_argument("--algorithm", choices=sorted(ALGORITHMS), default="astar")
    ap.add_argument("--budget", type=int, default=2000)
    ap.add_argument("--max-observations", type=int, default=200)
    ap.add_argument("--num-examples", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--results-dir", default=None,
                    help="default: results/offline (results/vlm for --grounding live)")
    ap.add_argument("--replay-file", default=None,
                    help="replay mode: recording to replay, e.g. results/vlm/recordings/<run_id>.json")
    ap.add_argument("--allow-live", action="store_true",
                    help="required for --grounding live: permits real (free-tier) Gemini API requests")
    ap.add_argument("--max-vlm-calls", type=int, default=10,
                    help="live mode: hard cap of API requests for this run (default 10)")
    ap.add_argument("--all", action="store_true",
                    help="run every offline grounding x planning x algorithm combination (never live)")
    args = ap.parse_args(argv)

    if args.grounding == "live" and not args.allow_live:
        ap.error("--grounding live makes real API requests; add --allow-live to confirm")

    combos = (itertools.product(["oracle", "replay"], PLANNING_MODES, sorted(ALGORITHMS)) if args.all
              else [(args.grounding, args.planning_mode, args.algorithm)])
    ok = True
    for grounding, mode, alg in combos:
        if args.all and grounding == "replay" and mode == "in_the_loop":
            print(f"skipped replay/in_the_loop/{alg}: the bundled replay file has no responses for search states")
            continue
        cfg = RunConfig(scenario_dir=args.scenario, grounding_mode=grounding, planning_mode=mode,
                        algorithm=alg, budget=args.budget, max_observations=args.max_observations,
                        num_examples=args.num_examples, seed=args.seed, results_dir=args.results_dir,
                        replay_file=args.replay_file, max_vlm_calls=args.max_vlm_calls)
        try:
            pipeline = Pipeline(cfg)
        except LiveGroundingError as e:  # .env incomplete etc. -- nothing was sent
            print(f"live mode not ready: {e}", file=sys.stderr)
            return 2
        if grounding == "live":
            used = pipeline.grounder.ledger.used_today(pipeline.grounder.model_name)
            print(f"live: model={pipeline.grounder.model_name}  cap this run={cfg.max_vlm_calls}  "
                  f"used today={used}/{pipeline.grounder.ledger.daily_limit} (Pacific day)", flush=True)
        rec = pipeline.run()
        print(_summary(rec), flush=True)
        ok &= rec["goal_achieved"]
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
