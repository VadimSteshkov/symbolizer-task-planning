# symbolizer-task-planning

Robotics in AI – Project B6 | FH Technikum Wien. Implementation of symbolic task planning
using Vision-Language Models (VLMs) for robotic object manipulation in simulated environments.

This repository builds on the original SYMBOLIZER implementation
(S. Azirar, Z. Ajanović, H. Blum, *SYMBOLIZER: Symbolic Model-free Task Planning with VLMs*,
arXiv:2604.17830; code: https://github.com/rpl-bonn/symbolizer, MIT licence), included
unchanged as a Git submodule in `upstream/symbolizer` at commit
`2295f356c1f210bc63604053b253810cb714b963`.

**Status: v0.1 + live mode (unreleased).** A 3-cube Blocksworld task is grounded,
planned with the original SYMBOLIZER search algorithms, executed step by step on the
original simulator and validated against the true goal. Offline modes make no API calls;
the `live` mode (Gemini free tier) is implemented and tested offline with a fake model, but
**no real VLM request has been made yet** (see "Grounding modes").

## Scenario `bw3_stack`

Cube A = red, B = blue, C = green, all on the table. Goal: blue at the bottom, green on
blue, red on green. (Blocks are named by colour as in the upstream Blocksworld data, so the
upstream renderer colours them correctly.)

## Installation (Windows, tested)

Requirements: Git, Python 3.11 (tested 3.11.9). No GPU, no Docker needed for v0.1.

```powershell
git clone --recurse-submodules <this-repo-url> symbolizer-task-planning
cd symbolizer-task-planning
# if already cloned without submodules:
git submodule update --init --recursive
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements-lock.txt
```

`requirements-lock.txt` is the full `pip freeze` of the tested environment;
`requirements.txt` lists the pinned direct dependencies. The upstream packages are **not**
pip-installed: `src/upstream.py` puts `upstream/symbolizer` and its bundled PDDLGym fork on
`sys.path`, so the submodule stays untouched.

## Usage

All commands from the repository root.

```powershell
# complete offline run (oracle grounding, A* + goal count) -> results/offline/<run_id>.json
.venv\Scripts\python -m scripts.run_offline

# replay grounding through the upstream grounding code, width-based search
.venv\Scripts\python -m scripts.run_offline --grounding replay --algorithm bfws

# model-free search with perception in the loop
.venv\Scripts\python -m scripts.run_offline --planning-mode in_the_loop --algorithm iwk

# every supported offline combination
.venv\Scripts\python -m scripts.run_offline --all

# interactive demo (Generate Plan / Next Step / Execute Plan / Reset)
.venv\Scripts\python -m streamlit run app.py

# tests
.venv\Scripts\python -m pytest
```

Options of `scripts.run_offline`: `--grounding {oracle,replay}`,
`--planning-mode {grounded_problem,in_the_loop}`, `--algorithm {astar,bfws,iwk}`,
`--budget`, `--max-observations`, `--num-examples`, `--seed`, `--results-dir`.

### Grounding modes

| Mode | What it is | Ground truth? | API requests |
|---|---|---|---|
| `oracle` | symbols copied from the simulator state (observation model of the upstream symbolic simulators) | **yes — never report as a VLM result** | 0 |
| `replay` | upstream `retrieve_objects/predicates/goal` on the rendered image, with the network call replaced by recorded responses; the bundled file is **hand-authored**, recordings of live runs are real VLM data | no | 0 |
| `live` | the same upstream functions answered by **Gemini 3.1 Flash Lite on the free tier** of the Gemini API | no | yes (capped) |

### Live mode (real VLM, free tier)

1. Copy `.env.example` to `.env` and set `MODEL_TO_USE=gemini`, `MODEL_NAME`,
   `GOOGLE_API_KEY` (a key from Google AI Studio, project **without billing**) and
   `GEMINI_USE_VERTEXAI=false`. `.env` is git-ignored; never commit a key.
2. Run with an explicit opt-in and a request cap:

```powershell
.venv\Scripts\python -m scripts.run_offline --grounding live --allow-live --max-vlm-calls 3
```

3. Replay a recorded live run without any request:

```powershell
.venv\Scripts\python -m scripts.run_offline --grounding replay --replay-file results\vlm\recordings\<run_id>.json
```

Safeguards (details in `src/grounding/live.py`): the upstream client is built with
`vertexai=False` (upstream defaults to Vertex AI, which is billed), context caching off, all
three upstream retry layers disabled (one API attempt per request), a per-run cap
(`--max-vlm-calls`, default 10), a persistent daily ledger stopping at 450 of the free
500 requests/day (Pacific-time day), at least 4.5 s between requests (free limit 15/min),
the key is never exported to the environment or written to any log, and every answer is
recorded to `results/vlm/recordings/`. The Streamlit app offers `live` only after ticking
"Allow real Gemini API requests".

Planning modes: `grounded_problem` (upstream `examples/run_example.py` pattern) and
`in_the_loop` (upstream `experiments/run_search_comparison.py` pattern). Algorithms: upstream
`AStarLLM` + goal-count heuristic, `BFWS`, `IWK`. See `docs/ARCHITECTURE.md`.

### Reproduction: grounding F1 (paper Tables 1–3, Blocksworld)

`scripts/eval_grounding.py` grounds the 25 Blocksworld images of the upstream grounding
dataset exactly like upstream `run_eval_on_dataset.process_sample` (5 few-shot examples,
sample excluded from its own examples) and scores them with the upstream
`evaluate_objects` / `evaluate_predicates`. It also reports a strict F1, because the upstream
predicate metric counts atoms with swapped arguments (`on(b,a)` for `on(a,b)`) as recalled.

```powershell
# live: 75 free requests (3 per image), results in results\vlm\grounding_eval\<run>\
.venv\Scripts\python -m scripts.eval_grounding --grounding live --allow-live --limit 25
# re-score a recorded run at no cost
.venv\Scripts\python -m scripts.eval_grounding --grounding replay --replay-file results\vlm\grounding_eval\<run>\recording.json
```

Each run writes `summary.json`, `per_sample.csv` (errors per image), `recording.json` and
`f1_vs_reference.png` (ours vs. the values stated in the upstream README).

First result (1 run, 24 of 25 images, indicative): F1 objects / predicates / goal =
**0.981 / 0.981 / 0.979** vs. 0.98 / 0.98 / 0.96 reported. Details and error analysis:
`docs/RESULTS_GROUNDING.md`.

### Logs

Each run writes `results/offline/<run_id>.json` and appends to `results/offline/runs.csv`:
scenario, seed, upstream commit, grounding mode and provenance, true initial state and goal,
predicted state and goal, algorithm, planning time, search count (expansions or
observations), perception/grounding calls, VLM calls, plan, plan length, execution status,
goal achieved, failure reason, VLM model and recording, and `result_type`:
`vlm_benchmark` when the grounding came from a real VLM (live, or replay of a live recording),
otherwise `offline_development`. Live runs log to `results/vlm/`. `results/offline/`,
`results/vlm/runs/` and the usage ledger are git-ignored; live run logs and recordings are kept.

### Upstream smoke test

The official Docker smoke test could not be run here (Docker engine unavailable); its five
stages were run natively and pass. Details and the commands: `docs/SMOKE_TEST.md`.

```bash
# Git Bash, with Docker Desktop running:
cd upstream/symbolizer && bash smoke_test.sh
```

## Repository layout

```
upstream/symbolizer/      original SYMBOLIZER (submodule, unmodified)
src/upstream.py           sys.path bootstrap, upstream commit
src/environment/          ground-truth Blocksworld world (upstream PddlFileSimulator + renderer)
src/grounding/            oracle, replay and live (Gemini free tier) grounders on upstream ssr_parsing
src/planning/             upstream search integration (grounded_problem, in_the_loop)
src/execution/            step-by-step execution, true-goal validation
src/evaluation/           JSON/CSV run logs
src/visualization/        SVG drawing for the demo
src/pipeline.py           ground -> plan -> execute -> validate -> log
scenarios/bw3_stack/      scenario, ground-truth problem, replay responses
scripts/run_offline.py    CLI
app.py                    Streamlit demo
tests/                    pytest suite
docs/                     UPSTREAM_ANALYSIS.md, ARCHITECTURE.md, SMOKE_TEST.md
```

## Documentation

- `docs/UPSTREAM_ANALYSIS.md` — analysis of the original code, handout check, findings
- `docs/ARCHITECTURE.md` — our pipeline, modes, ground-truth separation
- `docs/SMOKE_TEST.md` — smoke-test status and native results
- `CHANGELOG.md`

## Credits, licences and AI assistance

- SYMBOLIZER code, Blocksworld domain, grounding dataset, PDDLGym fork and renderer:
  the original authors (MIT licence, `upstream/symbolizer/LICENSE`). Cite the paper
  (`upstream/symbolizer/CITATION.cff`).
- Our code: everything outside `upstream/`. We did not modify upstream files; the
  differences in behaviour (in-the-loop wrapper, replay of the grounding call) are
  implemented in our code and listed in `docs/ARCHITECTURE.md`.
- AI assistance: the v0.1 code, tests and documentation were drafted with Claude Code
  (Anthropic, coding assistant); the team is responsible for reviewing and explaining every
  part (course rule 8). The replay fixture
  `scenarios/bw3_stack/replay_responses.json` was hand-authored, not produced by a VLM.
- API keys belong in `.env` (git-ignored); see `.env.example`. Only the `live` mode reads it.
