# Upstream analysis — SYMBOLIZER (rpl-bonn/symbolizer)

Analysis written for project B6 (Intelligent Robots, FH Technikum Wien), v0.1.
Everything below was checked against the source code in `upstream/symbolizer/`;
statements that rest only on the README are marked as such.

## 1. Identification

| Item | Value |
|---|---|
| Repository | https://github.com/rpl-bonn/symbolizer |
| Pinned commit (submodule) | `2295f356c1f210bc63604053b253810cb714b963` |
| Commit date / message | 2026-07-29 — "Align page language with paper and remove release sections" |
| Paper | S. Azirar, Z. Ajanović, H. Blum, "SYMBOLIZER: Symbolic Model-free Task Planning with VLMs", arXiv:2604.17830 (2026) — per `CITATION.cff` |
| License | MIT (`LICENSE`; copyright line reads "JSON Is All You Need Authors", an anonymised name). Bundled PDDLGym fork under `pddlgym/` (PDDLGym itself is MIT). |
| Language / Python | Python, `python_requires>=3.9`; Docker image uses `python:3.11-slim` |

## 2. Repository structure (actual)

```
upstream/symbolizer/
├── symbolizer/
│   ├── ssr_parsing/            # VLM grounding (objects, predicates, goals)
│   │   ├── ssr_parsing.py      # retrieve_objects / retrieve_predicates / retrieve_goal, select_best_action, score_state_heuristic
│   │   ├── run_eval_vlm.py     # provider clients (OpenAI / Mistral / Gemini / self-hosted), prompts, few-shot loader, get_structured_output_parsed
│   │   ├── gemini_client.py    # Gemini / Vertex AI client
│   │   ├── pddl_from_json.py   # grounded JSON -> PDDL problem
│   │   ├── calculate_metrics.py, run_eval_on_dataset.py, run_full_pipeline.py, problem_generator.py
│   │   └── parsing_utils/      # pydantic schema construction from PDDL domains
│   └── search_eval/
│       ├── search/             # bfs.py, iw.py (IWK, IWKHeuristic, IWProbabilistic, AStarLLM, IWKStar, BFWS, SIW, BFSIW), novelty.py, closed_list.py
│       ├── simulator/          # simulator.py (ABC), pddlgym_simulator.py, pddl_file_simulator.py,
│       │                       # pddlgym_openai_simulator.py (VLM in the loop), vlm_pddl_simulator.py, viplan_blocksworld_simulator.py
│       ├── motion/             # PyBullet motion planner (not used by us)
│       └── utils/
├── pddlgym/                    # modified PDDLGym fork (blocks + hanoi envs, renderers)
├── experiments/                # paper-table scripts + bundled data (461 data files)
├── examples/                   # run_example.py (image -> grounding -> PDDL -> A*), viplan example
├── Dockerfile, Dockerfile.viplan, docker-compose.yml, smoke_test.sh, run_all_simulators.sh
└── config.yaml, .env_template, requirements.txt, setup.py
```

The README's structure diagram matches the code, except that it lists an
`experiments/results/` directory that is not shipped (it says so itself: code-only release).

## 3. Method as implemented

SYMBOLIZER splits task planning into two boxes:

1. **Grounding (VLM)** — `ssr_parsing.py`.
   - `retrieve_objects(image_path, domain_name, dataset, num_examples, ...)`: builds a pydantic
     schema from the PDDL domain's types (`get_object_schema_from_pddl`), prepends few-shot
     examples (`load_and_create_example_from_dataset`, seeded by `_GLOBAL_SEED=42` and the
     problem index, excluding images identical to the test image), sends image + prompt
     to the VLM with **structured JSON output** (`get_structured_output_parsed`) and returns
     the parsed object list (plus per-object probabilities when logprobs are enabled).
   - `retrieve_predicates(...)`: builds a predicate schema whose arguments are constrained to
     the grounded objects (`get_predicates_structured`, `get_atom_schema_from_chatgpt_objects`)
     and asks the VLM for all true grounded atoms in the image.
   - `retrieve_goal(instruction_text, ...)`: text-only call mapping a natural-language
     instruction to grounded goal predicates (same atom schema, negation allowed).
   - Output format (Blocksworld):
     `{"grounded_predicates": [{"predicate_type": "On", "x": {"name": "green"}, "y": {"name": "blue"}}, ...]}`.
2. **Search (classical, "model-free")** — `search_eval/`.
   - Search algorithms only use the simulator interface
     `reset / get_actions / step / is_goal / make_observation` (+ optional
     `score_state_with_heuristic`, `choose_best_action`). They never read an action model:
     successors come from calling the simulator. This is the "model-free" part.
   - `AStarLLM` (`iw.py`): A* with `h = max(0, 10 - heuristic_score)`, where
     `heuristic_score` comes from the simulator. The **goal-count heuristic** is provided by
     wrappers: `WithGoalCountH` in `experiments/run_planning_benchmark.py`
     (`score = int(10 * satisfied_goal_atoms / total_goal_atoms)`, on the symbolic state),
     and `VLMSearchWrapper` in `experiments/run_search_comparison.py` (same score, but on
     **VLM-grounded** atoms of the rendered state). Budget: `max_num_expansions`.
   - Width-based search: `IWK` (iterated width with tuple count K), `SIW` (serialized IW over
     goal atoms), `BFWS` (best-first width search with goal count `#g`). Budget:
     `max_num_observations` (= number of `make_observation` calls).
   - `AStarNovelty` (A* + novelty tie-break) lives in `experiments/run_planning_benchmark.py`,
     not in the library.

### Symbolic state and transitions

- State: `pddlgym.structs.State(literals, objects, goal)`; literals are `Literal(Predicate, vars)`,
  printed like `on(green:block,blue:block)`.
- Transitions: `pddlgym.core.get_successor_state(state, action, domain)` applied by the
  simulator (`PddlFileSimulator.step`, `PDDLGymSimulator.step`, `PDDLGymSimulatorOpenai.step`).
  The PDDL domain therefore lives **inside the simulator**, which plays the role of the
  real environment; the planner only sees it as a black box.
- Legal actions: `env.action_space.all_ground_literals(state)` (applicable ground actions),
  sorted reverse-lexicographically.
- Goal test: `pddlgym.inference.check_goal(state, chosen_goal)`.

### Blocksworld in the code

- Grounding/planning domain: `experiments/data/pddlgym_grounding/blocks/domain.pddl`
  (`blocks_operator_actions`: `pick-up`, `put-down`, `stack`, `unstack`; predicates
  `on, ontable, clear, handempty, handfull, holding`; single type `block`). The same file is
  copied into each `experiments/data/planning/pddlgym/blocks/*/domain.pddl`.
- Blocks are **named by colour** (`red`, `blue`, `green`, `yellow`, ...).
- Renderer: `pddlgym/pddlgym/rendering/blocks.py` draws a table, the blocks as coloured
  rectangles (colour = block name, via matplotlib named colours) and a gripper. This is the
  image the VLM sees.
- PDDLGym env `PDDLEnvBlocks-v0` uses a different 4-op domain with an explicit robot object
  (`pddlgym/pddlgym/pddl/blocks.pddl`); the paper's grounding dataset uses the
  `blocks_operator_actions` domain above.

### Two end-to-end paths that exist upstream

| Path | File | Grounding | Planning | Goal test |
|---|---|---|---|---|
| A. "ground once, then plan" | `examples/run_example.py` | VLM grounds the initial image + instruction once | grounded PDDL problem -> `PyperplanSim` + `WithGoalCountH` + `AStarLLM` | on the grounded problem |
| B. "VLM in the loop" | `experiments/run_search_comparison.py` | VLM grounds **every visited state** (render -> objects -> predicates), budget `--max_vlm_obs` | `AStarLLM` over the true simulator transitions, goal count on VLM atoms, VLM action ordering | `sim.is_goal` → **true simulator state** (ground truth) |

Note for later evaluation: in path B the goal test uses the ground-truth state of the
simulator, so only the heuristic depends on the VLM (see §9). Our v0.1 keeps ground truth
and perception separate (see `docs/ARCHITECTURE.md`).

## 4. Benchmark data shipped

- `experiments/data/datasets/pddlGYM_dataset_grounding.json`: 75 problems
  (`blocks`, `hanoi`, `hanoi_color`, 25 each), each with image, instruction, GT objects /
  atoms / goal. Paper Tables 1–3 (PDDLGym rows).
- `RealImageDataset.json`, `vilaln_data.json`: real-image and ViLaIn grounding datasets.
- `experiments/data/planning/`: symbolic planning problems for PDDLGym blocks / hanoi /
  hanoi_color, PyBullet blocks / hanoi, Kitchen-Worlds, ViPlan blocksworld / household
  (Tables 4–6). ViPlan-Blocks needs an external ViPlan checkout (`VIPLAN_ROOT`).

## 5. VLM integration

- Providers: `MODEL_TO_USE in {openai, mistral, gemini, selfhosted}`; OpenAI-compatible
  servers (vLLM, OpenRouter) via `OPENAI_BASE_URL`. Credentials from `.env` / environment.
- Client creation is lazy: importing the modules does not need credentials
  (`client=None` until `reinitialize_client()`).
- Logprobs: `USE_LOGPROBS=true` gives per-atom probabilities; Mistral raises
  (no logprobs). Without logprobs, unit probabilities are returned.
- Every real request is appended to `requests.jsonl` in the **current working directory**
  (`REQUESTS_LOG_PATH` overrides).
- **Offline mechanism:** there is no recorded-response / replay mode for the VLM. The offline
  paths are (i) symbolic simulators whose `make_observation` returns the true atoms
  (`PddlFileSimulator`; `PDDLGymSimulator` with optional false-positive/negative noise),
  and (ii) dry-runs that only enumerate inputs.

## 6. Evaluation and logging upstream

- Grounding: `experiments/run_grounding_eval.py` → precision/recall/F1 per object,
  predicate, goal (`calculate_metrics.py`), JSONL of raw responses.
- Planning: `experiments/run_planning_benchmark.py` → JSON with solved / expansions /
  plan length per problem and algorithm (default budget 50 000).
- `experiments/regenerate_all_tables.py --smoke`: re-runs the offline planner with budget 2000
  and fails only if A* or A*+Nov solve nothing.

## 7. Installation requirements

- Python 3.11 (Docker) / ≥3.9; `pip install -e ./pddlgym && pip install -e .`
- Dependencies (`requirements.txt`, **unpinned**): openai, mistralai<2, google-genai,
  google-generativeai, pydantic≥2.9, pddl, pyperplan, unified-planning, gym, matplotlib,
  numpy, pandas, scipy, scikit-learn, seaborn, pillow, imageio, tiktoken, inflect, httpx,
  python-dotenv, pyyaml, requests.
- Docker image adds `build-essential`, `git`, `swi-prolog` (PDDLGym uses Prolog inference only
  for non-STRIPS domains; Blocksworld is STRIPS and uses the CSP path).
- No GPU needed. Paid API access is needed only for live grounding / VLM-in-the-loop runs.

### Practical pitfalls found in the code

1. `ssr_parsing.py` loads `./config.yaml` **relative to the current working directory** at import
   time (`run_eval_vlm.py` uses an absolute path). Importing `ssr_parsing` from outside the
   upstream root fails unless the cwd is the upstream root.
2. Dataset JSONs contain paths relative to the upstream root (`./experiments/...`).
3. `pip install -e` writes `*.egg-info` into the submodule. We avoid this by putting the
   upstream source on `sys.path` (`src/upstream.py`), so the submodule stays untouched.
4. `upstream/symbolizer/pddlgym/__init__.py` redirects to the inner package; the directory
   `upstream/symbolizer/pddlgym` must come first on `sys.path`.

## 8. Course handout vs. implementation

| Handout statement (B6) | Finding |
|---|---|
| Paper, authors, arXiv 2604.17830 | Matches `CITATION.cff` and `setup.py`. |
| Code at github.com/rpl-bonn/symbolizer | Matches. |
| T0 (CPU) + LLM access | Matches: no GPU code in the grounding/search path. |
| Grounding evaluation (objects, predicates, goals) | Exists: `run_grounding_eval.py`; Blocksworld/Hanoi/Hanoi-Color datasets bundled. |
| Planning benchmark for one domain | Exists. **Note:** `run_planning_benchmark.py` is purely symbolic (no VLM); VLM-grounded planning is a separate script (`run_search_comparison.py`). |
| "A* with goal count, width-based search" | Both shipped (`AStarLLM` + goal-count wrapper; `IWK`, `SIW`, `BFWS`). |
| Compare them "under the same budget of VLM calls" | **Not directly supported**: only A* is wired to a VLM-in-the-loop script; IWK/SIW/BFWS run only offline. Budgets differ in kind (A*: expansions; width-based: observations). This comparison has to be built by us. |
| Effect of number of in-context examples | Supported via `num_examples` in config / CLI. |
| Docker smoke test without API calls | Exists (`smoke_test.sh`); results in `docs/SMOKE_TEST.md`. |

## 9. Further findings in the code (relevant for the later experiments)

1. **VLM-in-the-loop goal test uses ground truth.** `VLMSearchWrapper` does not override
   `is_goal`, so `AStarLLM` stops on the true simulator state; only the heuristic depends on
   the VLM (`experiments/run_search_comparison.py`).
2. **Cumulative observations.** `VLMSearchWrapper._vlm_atoms` stores the *union* of all atoms
   observed so far as the observation of each new state (`self._cumulative_atoms |= new_atoms`),
   and returns that union once `max_vlm_obs` is exhausted.
3. **Mistral always fails in grounding.** `retrieve_objects/predicates/goal` raise
   `RuntimeError` for `MODEL_TO_USE == "mistral"` before checking `USE_LOGPROBS`, although the
   paper lists Mistral Small 2503. A Mistral model would have to be reached through an
   OpenAI-compatible endpoint (`MODEL_TO_USE=openai`).
4. **Negated goals are dropped.** `build_problem_pddl` (`examples/run_example.py`) ignores the
   `is_negated` flag, so a negated goal atom would become a positive one. Our planner refuses
   such goals with an explicit failure reason instead.
5. **Ambiguous empty plan.** `AStarLLM.search` returns `[]` both for "initial state is a goal"
   and for "no plan"; callers must test `is_goal(initial)` first (upstream `run_example.py`
   does this, the benchmark does not).
6. **Few bundled planning problems.** `experiments/data/planning/*` contains 2 problems per
   domain (see `docs/SMOKE_TEST.md`); with these, `IWK(K=1)` solves 0/2 Blocksworld problems.

## 10. Implementation plan (v0.1, as implemented)

1. Use the submodule unchanged via `sys.path` (`src/upstream.py`); pin the environment.
2. Environment = upstream `PddlFileSimulator` + upstream Blocksworld domain + our 3-cube
   problem; camera = upstream renderer (`src/environment/blocksworld.py`).
3. Grounding: `oracle` (labelled ground truth) and `replay` (upstream `retrieve_*` with the
   network call replaced by recorded responses) (`src/grounding/grounders.py`).
4. Planning: upstream `AStarLLM` + `WithGoalCountH`, `BFWS`, `IWK` with the benchmark's
   parameters, in the two upstream planning patterns (`src/planning/planner.py`).
5. Execution on the true world, true-goal validation, JSON/CSV logs
   (`src/execution/executor.py`, `src/evaluation/run_log.py`, `src/pipeline.py`).
6. Streamlit demo layer (`app.py`), tests (`tests/`), docs.

Details: `docs/ARCHITECTURE.md`.

## 11. Relevant source files for our work

| Purpose | Upstream file |
|---|---|
| Simulator interface | `symbolizer/search_eval/simulator/simulator.py` |
| File-based symbolic simulator (we reuse it as the environment) | `symbolizer/search_eval/simulator/pddl_file_simulator.py` |
| Search algorithms (we reuse `AStarLLM`, `BFWS`, `IWK`) | `symbolizer/search_eval/search/iw.py` |
| Goal-count wrapper (we reuse `WithGoalCountH`) | `experiments/run_planning_benchmark.py` |
| VLM-in-the-loop reference | `experiments/run_search_comparison.py`, `symbolizer/search_eval/simulator/pddlgym_openai_simulator.py` |
| Grounding functions (we call them, with the network call replaced in replay mode) | `symbolizer/ssr_parsing/ssr_parsing.py`, `run_eval_vlm.py` |
| Blocksworld domain | `experiments/data/pddlgym_grounding/blocks/domain.pddl` |
| Blocksworld renderer | `pddlgym/pddlgym/rendering/blocks.py` |
