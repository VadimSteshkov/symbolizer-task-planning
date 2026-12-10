# Changelog

## Unreleased (towards v0.2) — live VLM grounding, free tier

### Added
- `src/grounding/live.py`: `live` grounding mode — upstream `retrieve_objects/predicates/goal`
  answered by Gemini (chosen model: Gemini 3.1 Flash Lite, the paper's model, free tier:
  15 RPM / 250K TPM / 500 RPD as shown in AI Studio on 2026-12-10).
- Free-tier safeguards: no Vertex AI, no context caching, all three upstream retry layers
  disabled, per-run cap, persistent daily ledger (≤ 450/day), ≥ 4.5 s between requests,
  key read from `.env` without exporting it, every answer recorded for replay.
- Replay of live recordings (`--replay-file`), `result_type = vlm_benchmark` for VLM-derived
  runs, `vlm_model` / `vlm_recording` log fields.
- CLI: `--grounding live --allow-live --max-vlm-calls N`; Streamlit: live mode behind an
  explicit checkbox; `tests/test_live.py` (18 offline tests with a fake model).

- `scripts/eval_grounding.py`: reproduction of the Blocksworld grounding F1 on the 25
  upstream samples (upstream prompts, few-shot selection and metrics; plus strict F1).
  First live run: F1 0.981 / 0.981 / 0.979 (objects / predicates / goal), 24/25 images,
  74 free requests — see `docs/RESULTS_GROUNDING.md`.
- Streamlit: step list with colour markers, per-run metrics, "How it works" tabs
  (camera, VLM prompt + JSON, PDDL, search, execution), crane animation, replay of
  live recordings.

### Changed
- `ReplayGrounder` refactored onto a shared `UpstreamGrounderBase`.

### Status
- Model id confirmed via the model list: `gemini-3.1-flash-lite` (the upstream README's
  `gemini-3.1-flash-lite-preview` no longer exists).

## v0.1 — 2026-12-09 — offline Blocksworld prototype

Upstream: `rpl-bonn/symbolizer` @ `2295f356c1f210bc63604053b253810cb714b963` (unchanged submodule).

### Added
- `docs/UPSTREAM_ANALYSIS.md`: structure, method as implemented, data, VLM integration,
  installation requirements, handout check, code findings, implementation plan.
- `docs/SMOKE_TEST.md`: Docker smoke test blocked (engine unavailable); all five stages
  run natively and pass; installation findings (`scikit-image` missing upstream).
- `docs/ARCHITECTURE.md`: pipeline, grounding/planning modes, ground-truth separation.
- Scenario `bw3_stack` (A=red, B=blue, C=green; tower blue–green–red) on the upstream
  Blocksworld domain.
- `src/environment`: ground-truth world on upstream `PddlFileSimulator`, legality check,
  reset, camera via the upstream PDDLGym renderer.
- `src/grounding`: `oracle` (labelled ground truth) and `replay` (upstream
  `retrieve_objects/predicates/goal` with recorded, hand-authored responses).
- `src/planning`: upstream `AStarLLM` + goal-count, `BFWS`, `IWK`; planning on the
  grounded problem or with perception in the loop (with perception budget).
- `src/execution`: step-by-step execution, illegal-action detection, true-goal validation.
- `src/evaluation`: JSON + CSV run logs, `result_type = offline_development`.
- `scripts/run_offline.py` CLI, `app.py` Streamlit demo, pytest suite (46 tests).
- Pinned environment: `requirements.txt` (direct), `requirements-lock.txt` (full freeze).

### Not in v0.1
- No live VLM grounding; no VLM benchmark numbers.
- Replay with perception in the loop (needs recorded responses for search states).
- Official Docker smoke test not yet run on this machine.
