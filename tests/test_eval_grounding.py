"""Grounding evaluation harness (scripts/eval_grounding.py), offline via replay files."""

import json

import pytest

from scripts.eval_grounding import blocks_samples, main
from src import upstream

DATASET = json.loads(upstream.PDDLGYM_GROUNDING_DATASET.read_text(encoding="utf-8"))


def gt_replay(path, n, mutate=None):
    responses = []
    for pid, p in blocks_samples(DATASET)[:n]:
        s, oid = p["states"][0], f"pddlgym_grounding/{p['problem_name']}"
        atoms = json.loads(s["atoms"])
        if mutate:
            atoms = mutate(atoms)
        responses += [
            {"stage": "objects", "observation_id": oid, "response": json.loads(s["all_objects"])},
            {"stage": "predicates", "observation_id": oid, "response": atoms},
            {"stage": "goal", "observation_id": oid + "/instruction", "response": json.loads(s["goal_predicates"])},
        ]
    path.write_text(json.dumps({"source": "hand_authored", "provenance": "ground truth (test)",
                                "responses": responses}), encoding="utf-8")
    return path


def run(tmp_path, replay, n):
    code = main(["--grounding", "replay", "--replay-file", str(replay), "--limit", str(n),
                 "--out", str(tmp_path / "out")])
    run_dir = next((tmp_path / "out").iterdir())
    return code, json.loads((run_dir / "summary.json").read_text(encoding="utf-8")), run_dir


def test_dataset_has_25_blocksworld_samples():
    assert len(blocks_samples(DATASET)) == 25


def test_ground_truth_answers_score_one(tmp_path):
    code, s, run_dir = run(tmp_path, gt_replay(tmp_path / "gt.json", 3), 3)
    assert code == 0 and s["n_scored"] == 3 and s["n_failed"] == 0
    for stage in ("objects", "predicates", "goal"):
        assert s["upstream_metric"][stage]["avg_f1"] == 1.0
    assert s["strict_f1"] == {"predicates": 1.0, "goal": 1.0}
    assert s["result_type"] == "offline_development" and s["vlm_calls"] == 0
    assert (run_dir / "per_sample.csv").exists() and (run_dir / "f1_vs_reference.png").exists()


def test_upstream_metric_forgives_swapped_arguments(tmp_path):
    """on(x,y) answered as on(y,x): upstream recall counts it, the strict F1 does not."""
    def swap_on(atoms):
        for a in atoms["grounded_predicates"]:
            if a["predicate_type"] == "On":
                a["x"], a["y"] = a["y"], a["x"]
                break
        return atoms
    idx = next(i for i, (_, p) in enumerate(blocks_samples(DATASET))
               if '"On"' in p["states"][0]["atoms"])
    code, s, run_dir = run(tmp_path, gt_replay(tmp_path / "swap.json", idx + 1, swap_on), idx + 1)
    assert "pred_permuted" in (run_dir / "per_sample.csv").read_text(encoding="utf-8")
    assert s["strict_f1"]["predicates"] < s["upstream_metric"]["predicates"]["avg_f1"]


def test_live_requires_allow_flag(tmp_path):
    with pytest.raises(SystemExit):
        main(["--grounding", "live", "--out", str(tmp_path)])
