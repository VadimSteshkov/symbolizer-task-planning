#!/usr/bin/env python3
"""Reproduction: grounding F1 of a VLM on the upstream PDDLGym Blocksworld grounding data.

Mirrors upstream ``run_eval_on_dataset.process_sample`` for the 25 ``blocks`` samples of
``experiments/data/datasets/pddlGYM_dataset_grounding.json`` (paper Tables 1-3,
Blocksworld row):

* objects and predicates are grounded from the image (no instruction text), the goal from
  the instruction, each through the upstream ``ssr_parsing.retrieve_*`` functions;
* few-shot examples come from the same dataset, excluding the sample itself
  (``problem_id``), ``num_examples`` = 5 as in the shipped ``config.yaml``;
* scores use the upstream ``evaluate_objects`` / ``evaluate_predicates`` and the upstream
  aggregation (mean over samples). Upstream counts an atom with permuted arguments
  (e.g. ``on(b,a)`` for ``on(a,b)``) as recalled; we additionally report a *strict* F1
  where it is an error.

Live (free tier, needs .env; 3 requests per sample):
    python -m scripts.eval_grounding --grounding live --allow-live --limit 25
Re-score a recording at no cost:
    python -m scripts.eval_grounding --grounding replay --replay-file <run_dir>/recording.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from src import upstream
from src.environment.blocksworld import load_scenario
from src.evaluation.run_log import environment_info, result_type_for, utc_now
from src.grounding.grounders import (LiveGroundingError, ReplayGrounder, ReplayMissError,
                                     upstream_atom_to_str)
from src.pipeline import DEFAULT_SCENARIO, DEFAULT_VLM_RESULTS
from src.visualization.panels import set_scores

from symbolizer.ssr_parsing.run_eval_vlm import (calculate_metrics, calculate_metrics_objects,  # noqa: E402
                                                 evaluate_objects, evaluate_predicates)

# Reference values as stated in the upstream README ("Live F1 matches the paper raw (e.g.
# Blocksworld object/predicate/goal ~ 0.98/0.98/0.96 ... Gemini 3.1 Flash-Lite)").
# NOT measured by us; the paper's table itself has not been checked against these.
REFERENCE = {"source": "upstream README (states it matches the paper)",
             "model": "Gemini 3.1 Flash-Lite", "objects": 0.98, "predicates": 0.98, "goal": 0.96}


def blocks_samples(dataset: Dict[str, Any]) -> List[tuple]:
    return [(i, p) for i, p in enumerate(dataset["problems"]) if p["domain_name"] == "blocks"]


def _strs(preds: List[Dict[str, Any]]) -> List[str]:
    return [("not " if p.get("is_negated") else "") + upstream_atom_to_str(p) for p in preds]


def strict_f1(pred: Dict[str, Any], gt: Dict[str, Any]) -> float:
    return set_scores(_strs(pred["grounded_predicates"]), _strs(gt["grounded_predicates"]))[2]


def make_grounder(args, run_dir: Path):
    scenario = load_scenario(DEFAULT_SCENARIO)  # only for the domain name ("blocks")
    if args.grounding == "replay":
        return ReplayGrounder(scenario, None, run_dir, replay_file=Path(args.replay_file),
                              num_examples=args.num_examples)
    from src.grounding.live import LiveGrounder
    g = LiveGrounder(scenario, None, run_dir, num_examples=args.num_examples,
                     max_calls=args.max_vlm_calls, recording_path=run_dir / "recording.json")
    g._recording["provenance"] = (f"RECORDED live responses of {g.model_name} (Gemini API free tier) on the "
                                  f"upstream PDDLGym Blocksworld grounding samples, num_examples={args.num_examples}")
    return g


def plot(summary: Dict[str, Any], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stages = ["objects", "predicates", "goal"]
    ours = [summary["upstream_metric"][s]["avg_f1"] for s in stages]
    strict = [None, summary["strict_f1"]["predicates"], summary["strict_f1"]["goal"]]
    ref = [REFERENCE[s] for s in stages]
    x = range(len(stages))
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=150)
    ax.bar([i - 0.27 for i in x], ref, 0.26, label="Reported (upstream README)", color="#94a3b8")
    ax.bar(list(x), ours, 0.26, label="Ours (upstream metric)", color="#3b82f6")
    ax.bar([i + 0.27 for i in x], [s if s is not None else 0 for s in strict], 0.26,
           label="Ours (strict: argument order counts)", color="#1e3a8a")
    for i, v in enumerate(ours):
        ax.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(list(x), ["Objects", "Predicates", "Goal"])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("F1 (mean over samples)")
    ax.set_title(f"Grounding F1, Blocksworld, {summary['model']}, k={summary['num_examples']} examples\n"
                 f"n={summary['n_scored']} images, 1 run (indicative)", fontsize=9)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grounding", choices=["live", "replay"], required=True)
    ap.add_argument("--replay-file")
    ap.add_argument("--allow-live", action="store_true")
    ap.add_argument("--num-examples", type=int, default=5)
    ap.add_argument("--limit", type=int, default=25)
    ap.add_argument("--max-vlm-calls", type=int, default=None, help="default: 3 x limit")
    ap.add_argument("--out", default=str(DEFAULT_VLM_RESULTS / "grounding_eval"))
    args = ap.parse_args(argv)
    if args.grounding == "live" and not args.allow_live:
        ap.error("--grounding live makes real API requests; add --allow-live to confirm")
    if args.grounding == "replay" and not args.replay_file:
        ap.error("--grounding replay needs --replay-file")
    args.max_vlm_calls = args.max_vlm_calls or 3 * args.limit

    dataset = json.loads(upstream.PDDLGYM_GROUNDING_DATASET.read_text(encoding="utf-8"))
    samples = blocks_samples(dataset)[: args.limit]
    stamp = utc_now().replace(":", "").replace("-", "")
    run_dir = Path(args.out) / f"{stamp}_{args.grounding}_k{args.num_examples}_n{len(samples)}"
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        grounder = make_grounder(args, run_dir)
    except LiveGroundingError as e:
        print(f"live mode not ready: {e}", file=sys.stderr)
        return 2

    rows, ev_obj, ev_atoms, ev_goal = [], [], [], []
    strict_atoms, strict_goal = [], []
    for n, (pid, prob) in enumerate(samples, 1):
        state = prob["states"][0]
        image = upstream.UPSTREAM_ROOT / state["image_path"]
        instruction = (upstream.UPSTREAM_ROOT / state["goal_instruction_path"]).read_text(encoding="utf-8")
        gt = {"objects": json.loads(state["all_objects"]), "atoms": json.loads(state["atoms"]),
              "goal": json.loads(state["goal_predicates"])}
        row = {"sample": prob["problem_name"], "problem_id": pid}
        try:
            pred = grounder.ground_sample(image, instruction, pid, f"pddlgym_grounding/{prob['problem_name']}")
        except (LiveGroundingError, ReplayMissError, ValueError) as e:
            row["error"] = f"{type(e).__name__}: {e}"
            rows.append(row)
            print(f"[{n}/{len(samples)}] {prob['problem_name']}: FAILED {row['error'][:120]}", flush=True)
            if "budget" in str(e):
                break
            continue
        eo = evaluate_objects(pred["objects"], gt["objects"])
        ea = evaluate_predicates(pred["atoms"], gt["atoms"])
        eg = evaluate_predicates(pred["goal"], gt["goal"])
        ev_obj.append(eo), ev_atoms.append(ea), ev_goal.append(eg)
        sa, sg = strict_f1(pred["atoms"], gt["atoms"]), strict_f1(pred["goal"], gt["goal"])
        strict_atoms.append(sa), strict_goal.append(sg)
        row.update({
            "f1_objects": eo["f1"], "f1_predicates": ea["f1"], "f1_goal": eg["f1"],
            "strict_f1_predicates": sa, "strict_f1_goal": sg,
            "pred_false_pos": _strs(ea["false_positives"]), "pred_false_neg": _strs(ea["false_negatives"]),
            "pred_permuted": _strs(ea["permutations"]),
            "goal_false_pos": _strs(eg["false_positives"]), "goal_false_neg": _strs(eg["false_negatives"]),
            "obj_false_pos": [list(x) for x in eo["false_positives"]],
            "obj_false_neg": [list(x) for x in eo["false_negatives"]],
        })
        rows.append(row)
        print(f"[{n}/{len(samples)}] {prob['problem_name']}: F1 obj={eo['f1']:.2f} pred={ea['f1']:.2f} "
              f"goal={eg['f1']:.2f}  (strict pred={sa:.2f} goal={sg:.2f})", flush=True)

    mean = lambda xs: sum(xs) / len(xs) if xs else None  # noqa: E731
    summary = {
        "run_dir": str(run_dir), "timestamp_utc": utc_now(),
        "result_type": result_type_for(bool(getattr(grounder, "vlm_derived", False))),
        "grounding": args.grounding, "model": getattr(grounder, "model_name", None),
        "num_examples": args.num_examples, "n_samples": len(samples), "n_scored": len(ev_obj),
        "n_failed": sum(1 for r in rows if "error" in r), "vlm_calls": getattr(grounder, "vlm_calls", 0),
        "upstream_commit": upstream.upstream_commit(), "environment": environment_info(),
        "upstream_metric": {"objects": calculate_metrics_objects(ev_obj), "predicates": calculate_metrics(ev_atoms),
                            "goal": calculate_metrics(ev_goal)},
        "strict_f1": {"predicates": mean(strict_atoms), "goal": mean(strict_goal)},
        "reference": REFERENCE,
        "note": "Mean over successfully grounded samples (upstream aggregation); failed samples are listed "
                "in per_sample.csv and counted in n_failed. Single run: indicative only.",
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("sample", "problem_id"), k))
    with (run_dir / "per_sample.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows({k: (json.dumps(v) if isinstance(v, list) else v) for k, v in r.items()} for r in rows)
    if ev_obj:
        plot(summary, run_dir / "f1_vs_reference.png")

    um = summary["upstream_metric"]
    print(f"\n{summary['result_type']}  model={summary['model']}  k={args.num_examples}  "
          f"scored={summary['n_scored']}/{len(samples)}  vlm_calls={summary['vlm_calls']}")
    if ev_obj:
        print(f"F1 objects={um['objects']['avg_f1']:.3f}  predicates={um['predicates']['avg_f1']:.3f}  "
              f"goal={um['goal']['avg_f1']:.3f}   strict predicates={summary['strict_f1']['predicates']:.3f}  "
              f"goal={summary['strict_f1']['goal']:.3f}")
        print(f"reference ({REFERENCE['source']}): objects={REFERENCE['objects']} "
              f"predicates={REFERENCE['predicates']} goal={REFERENCE['goal']}")
    print(f"results: {run_dir}")
    return 0 if summary["n_failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
