# v0.1 architecture — how our code sits on top of SYMBOLIZER

## Pipeline

```
ground-truth world (src/environment)             planner side (sees only symbols)
------------------------------------             --------------------------------
upstream PddlFileSimulator + scenario problem
  true state --(upstream PDDLGym renderer)--> camera image --+
  instruction text ----------------------------------------->+--> grounder (src/grounding)
                                                                   oracle | replay
                                                                       |
                                                          GroundingResult: objects, init atoms, goal
                                                                       |
                                                    upstream search (src/planning): AStarLLM+goal count,
                                                    BFWS, IWK  — on the grounded problem or in the loop
                                                                       |
  true state <--(PlanExecutor, legality check)---------------- action sequence
  true goal  --(upstream check_goal)--> goal achieved? --> run log (src/evaluation)
```

## What is upstream and what is ours

| Component | Upstream code used unchanged | Our code |
|---|---|---|
| World / transitions / legal actions / goal test | `PddlFileSimulator` (`get_actions`, `step`, `is_goal`), PDDLGym `get_successor_state`, `check_goal` | `BlocksworldEnv`: canonical action strings, illegal-action error, reset, history |
| Domain | `experiments/data/pddlgym_grounding/blocks/domain.pddl` (referenced, not copied) | scenario problem `scenarios/bw3_stack/problem.pddl` |
| Camera image | PDDLGym `blocks_render` | figure cleanup, PNG export |
| Grounding (replay) | `ssr_parsing.retrieve_objects / retrieve_predicates / retrieve_goal`, schema builders, few-shot loader, dataset | replacement of the single network function `get_structured_output_parsed` by a recorded-response lookup; JSON ↔ string conversion |
| Grounding (oracle) | — (mirrors the observation model of the upstream symbolic simulators) | `OracleGrounder` |
| PDDL from grounding | `examples/run_example.build_problem_pddl` | — |
| Search | `AStarLLM`, `BFWS`, `IWK` (`symbolizer/search_eval/search/iw.py`), `WithGoalCountH`, `GoalWrapper` (`experiments/run_planning_benchmark.py`), same parameters as `run_one` | `PerceptionLoopSimulator` (in-the-loop wrapper), result bookkeeping |
| Execution, validation, logging, UI | — | `PlanExecutor`, `run_log`, `app.py`, `svg.py` |

The submodule is not modified: it is put on `sys.path` by `src/upstream.py`, which also
imports the upstream modules once with the upstream root as working directory (needed
because `ssr_parsing.py` reads `./config.yaml` relative to the cwd).

## Grounding modes

| Mode | Source of symbols | Ground truth used? | VLM calls | Label in logs |
|---|---|---|---|---|
| `oracle` | true simulator state + true goal | **yes** (by design) | 0 | `uses_ground_truth_grounding=true` |
| `replay` | upstream grounding code + recorded responses (`scenarios/*/replay_responses.json`) | no (the camera renders the true state, as a real camera would) | 0 | provenance string from the replay file |
| `live` | upstream grounding code + Gemini (free tier) | no | >0, capped | `result_type = vlm_benchmark` |

The bundled replay file is **hand-authored**; its responses happen to equal the ground
truth. Its purpose is to run the real upstream grounding code path offline and to fix the
record format. Live runs record every answer into the same format (`"source": "live_vlm"`),
so a live run can be re-evaluated any number of times without new requests; such a replay
is still `vlm_benchmark` data, with `vlm_calls = 0` in that run.

### Live mode: how the free tier is enforced (`src/grounding/live.py`)

| Upstream behaviour | Effect | Our handling |
|---|---|---|
| `GeminiClient` defaults to `GEMINI_USE_VERTEXAI=true` → Vertex AI | billed via Google Cloud | client built with `vertexai=False`; `.env` must say `GEMINI_USE_VERTEXAI=false` |
| optional context caching (`GEMINI_CONTEXT_CACHE_ENABLE`) | paid Vertex feature | forced `false`, asserted on the client |
| `@retry_with_exponential_backoff(max_retries=10)` on `get_structured_output_parsed` | up to 11 sends per request | we call `__wrapped__` |
| `GEMINI_JSON_PARSE_RETRIES` (default 3) | re-send on malformed JSON | set to 1 |
| `GeminiClient._call_with_retry(max_retries=5)` | re-send on HTTP 429 | bound to `max_retries=1` |
| debug logs written to the cwd | would land in the submodule | redirected to the run directory |

Budgets: per-run cap (`max_vlm_calls`), a persistent daily ledger
(`results/vlm/usage_ledger.json`, Pacific-time day, stop at 450 < 500 free requests/day)
and ≥ 4.5 s between requests (< 15 free requests/minute). Every *attempted* request is
counted. Whether a request is free is ultimately decided by the Google project: the key
must belong to a project without billing ("Kostenlose Stufe" in AI Studio).

## Planning modes

`grounded_problem` (upstream `examples/run_example.py`): grounding → PDDL problem
(upstream `build_problem_pddl`) → upstream `PddlFileSimulator` on that file → search.
The planner's world model is the grounded problem; grounding errors become wrong plans,
which execution on the true world then exposes (tested in `tests/test_pipeline.py`).

`in_the_loop` (upstream `experiments/run_search_comparison.py`): search calls the
black-box world simulator for successors and perceives every visited state through the
grounder. Goal-count heuristic: identical formula to upstream
(`heuristic_score = int(10 * satisfied / total)`, `h = 10 - score` inside `AStarLLM`).
Differences to upstream's `VLMSearchWrapper`, chosen to keep the experiment clean:

1. **No cumulative atoms.** Upstream caches `self._cumulative_atoms` — the union of all
   atoms observed so far — as the observation of each new state, so atoms of earlier states
   leak into later ones. We use only the current state's observation.
2. **Goal test on perception.** Upstream's wrapper forwards `is_goal` to the simulator,
   i.e. the search stops on the *true* goal. We test the *grounded* goal on the
   *perceived* atoms, so the planner never reads ground truth.
3. **No VLM action ordering** (`choose_best_action` would be a paid VLM call).
4. **Hard perception budget** (`max_observations`): the search fails with a reason when it
   is exhausted, instead of silently reusing stale atoms.

With the oracle grounder these choices give the same behaviour as upstream; they matter
once a real VLM is used. Replay + in_the_loop needs recorded responses for every visited
search state (keyed by image hash); v0.1 has none, so that combination reports
`grounding failed during search`.

## Budgets and counts (units differ!)

`search_count` is what the upstream search returns: **expansions** for `AStarLLM`,
**observations** (`make_observation` calls) for `BFWS`/`IWK`. `perception_calls` counts
distinct states perceived by our in-the-loop wrapper — this is the quantity that becomes
"number of VLM calls" once the grounder is a VLM, and the one to equalise when comparing
A* with width-based search under the same VLM budget.

## Execution and validation

`PlanExecutor` applies one action per step to the ground-truth `BlocksworldEnv`. An action
that is not applicable in the true state stops execution (`illegal action at step k`).
After the last action the **true** goal is checked with upstream `check_goal`; a plan that
reaches the *grounded* but not the *true* goal is reported as failed, with the unsatisfied
true goal atoms.
