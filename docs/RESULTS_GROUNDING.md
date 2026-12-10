# Reproduction: grounding F1 on Blocksworld (paper Tables 1–3, Blocksworld row)

Run: `results/vlm/grounding_eval/20261210T023935Z_live_k5_n25/`
(`summary.json`, `per_sample.csv`, `recording.json`, `f1_vs_reference.png`).

| Setting | Value |
|---|---|
| Model | `gemini-3.1-flash-lite` (Gemini API, free tier, temperature 0.2 = upstream default) |
| Data | 25 `blocks` samples of upstream `pddlGYM_dataset_grounding.json` |
| Prompting | upstream `retrieve_objects / retrieve_predicates / retrieve_goal`, 5 few-shot examples, sample excluded from its own examples |
| Metric | upstream `evaluate_objects` / `evaluate_predicates`, mean over samples; plus strict F1 |
| Requests | 74 (one 503 "high demand" error, not retried by design) |
| Runs | **1** — indicative only (course rule 6) |
| Upstream commit | `2295f356c1f210bc63604053b253810cb714b963` |

## Result

| F1 | Objects | Predicates | Goal |
|---|---|---|---|
| Reported (upstream README, "matches the paper") | 0.98 | 0.98 | 0.96 |
| **Ours, upstream metric (n = 24)** | **0.981** | **0.981** | **0.979** |
| Ours, strict metric (argument order counts) | — | 0.981 | 0.979 |

Scored on 24 of 25 images; `pddlgym_blocks_problem_4_sample_3` failed with a server-side
`503 UNAVAILABLE` (model overloaded) during the predicates request and is excluded, as in
the upstream aggregation over successfully parsed samples. The reference values are taken
from the upstream README, not from our run, and the paper's table itself has not yet been
checked against them.

**Reading:** within one run of 24 images our F1 matches the reported values; the goal F1
is slightly higher than reported. With n = 24 and a single run this difference is not
meaningful. No permuted-argument errors occurred, so the strict and the upstream metric
coincide in this run.

## Errors (all 4 imperfect images involve the grey colour)

| Image | What happened | Effect |
|---|---|---|
| problem_1_sample_3 | blue block held in the grey gripper; model adds a non-existent **grey block** (+ `clear grey`) | object/predicate false positive |
| problem_2_sample_2 | model adds a **grey object** | object false positive |
| problem_5_sample_4, problem_5_sample_5 | the **grey block is held in the grey gripper**; model misses it, reports `handempty` instead of `handfull` + `holding grey` | object and predicate false negatives, **and goal errors**: `on grey blue`, `clear grey` are missing from the grounded goal |

Interpretation (hypothesis from 4 images, to be tested): the renderer draws the gripper in
grey, so a grey block in the gripper is camouflaged, and the gripper itself can be read as a
grey block. The goal errors on problem_5 show **error propagation in the upstream cascade**:
the goal is grounded against the *predicted* objects (the schema only allows known object
names), so a missed object makes every goal atom that mentions it impossible, although the
instruction text names it correctly.
