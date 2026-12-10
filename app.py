"""Streamlit demo of the SYMBOLIZER Blocksworld pipeline.

Run from the repository root:
    .venv\\Scripts\\python -m streamlit run app.py

Shows exactly what the project brief asks for: initial, current and goal state, the
generated action sequence, planning status, Generate Plan / Next Step / Execute Plan /
Reset, and whether the goal was achieved (plus Play: the whole plan animated).

Every state shown is read from the ground-truth environment (the upstream
PddlFileSimulator) after the planned action was executed on it; the animation only
interpolates between two such real states.
"""

from __future__ import annotations

import os
import time
from dataclasses import asdict

import streamlit as st

from src.grounding.grounders import LiveGroundingError
from src.pipeline import DEFAULT_VLM_RESULTS, Pipeline, RunConfig
from src.visualization import results_view
from src.visualization.panels import legend_html, plan_html, set_scores
from src.visualization.svg import state_svg, transition_frames

st.set_page_config(page_title="SYMBOLIZER · Blocksworld", layout="wide")

GROUNDING_LABELS = {
    "oracle": "Oracle — ground truth (no VLM)",
    "replay": "Replay — recorded answers",
    "live": "Live — Gemini (free tier)",
}
FRAME_DELAY = float(os.environ.get("SYMBOLIZER_ANIM_DELAY", "0.035"))
RECORDINGS_DIR = DEFAULT_VLM_RESULTS / "recordings"   # live runs, replayable without requests

# ---------------------------------------------------------------- sidebar: brand, navigation, status
SIDEBAR_CSS = """
<style>
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has([data-testid="stRadio"]),
[data-testid="stSidebar"] [data-testid="stRadio"],
[data-testid="stSidebar"] [data-testid="stRadio"] > div{width:100% !important}
[data-testid="stSidebar"] [data-testid="stRadioGroup"]{display:flex;flex-direction:column;gap:6px;width:100%}
[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div{width:100%}
[data-testid="stSidebar"] [data-testid="stRadioOption"]{display:flex;width:100%;box-sizing:border-box;margin:0;
  padding:10px 12px;border-radius:10px;cursor:pointer;background:rgba(148,163,184,.08);
  border:1px solid rgba(148,163,184,.18);transition:background .15s,border-color .15s}
[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover{background:rgba(148,163,184,.16)}
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child{display:none}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"]{
  background:rgba(239,68,68,.14);border-color:#ef4444}
[data-testid="stSidebar"] [data-testid="stRadioOption"] p{font-size:15px;font-weight:600;margin:0}
.bw-brand{display:flex;flex-direction:column;gap:4px;margin:-8px 0 14px 0}
.bw-brand-row{display:flex;align-items:center;gap:10px}
.bw-brand-title{font:800 22px 'Segoe UI',sans-serif;letter-spacing:.5px;color:#f1f5f9;line-height:1}
.bw-brand-sub{font:13px 'Segoe UI',sans-serif;color:#94a3b8}
.bw-side-label{font:600 11px 'Segoe UI',sans-serif;letter-spacing:1.2px;color:#64748b;
  text-transform:uppercase;margin:18px 0 6px 0}
.bw-status{font:12.5px 'Segoe UI',sans-serif;color:#94a3b8;line-height:1.8;
  border-top:1px solid rgba(148,163,184,.18);padding-top:10px;margin-top:22px}
.bw-status b{color:#cbd5e1;font-weight:600}
</style>
"""
CUBE_LABELS = {"red": "A", "blue": "B", "green": "C"}
PAGES = {"Demo": ":material/smart_toy: Demo", "Results": ":material/insights: Results"}


def sidebar_status() -> str:
    """Model, today's free-tier usage and upstream commit (local files only, no request)."""
    from dotenv import dotenv_values
    from src import upstream
    from src.grounding.live import DEFAULT_ENV_FILE, DEFAULT_LEDGER, DEFAULT_DAILY_LIMIT, UsageLedger
    model = (dotenv_values(DEFAULT_ENV_FILE).get("MODEL_NAME") or "").strip() if DEFAULT_ENV_FILE.exists() else ""
    used = UsageLedger(DEFAULT_LEDGER, DEFAULT_DAILY_LIMIT, 0).used_today(model) if model else 0
    lines = [f"<b>VLM</b> {model or '— (no .env)'}",
             f"<b>Free requests today</b> {used} / {DEFAULT_DAILY_LIMIT}" if model else "",
             f"<b>Original code</b> {upstream.upstream_commit()[:7]}"]
    return '<div class="bw-status">' + "<br>".join(x for x in lines if x) + "</div>"


with st.sidebar:
    cubes = legend_html(CUBE_LABELS).replace('class="bw-legend"', 'class="bw-legend" style="margin:0;gap:4px"')
    st.markdown(SIDEBAR_CSS +
                '<div class="bw-brand"><div class="bw-brand-row">'
                '<span class="bw-brand-title">SYMBOLIZER</span>' + cubes + '</div>'
                '<span class="bw-brand-sub">Blocksworld task planning · Project B6</span></div>',
                unsafe_allow_html=True)
    page = st.radio("Page", list(PAGES), format_func=PAGES.get, label_visibility="collapsed")
    settings = st.container()
    st.markdown(sidebar_status(), unsafe_allow_html=True)

if page == "Results":  # read-only view of the grounding reproduction; no pipeline, no requests
    results_view.render(st)
    st.stop()

# ---------------------------------------------------------------- sidebar: settings (Demo only)
with settings:
    st.markdown('<div class="bw-side-label">Grounding</div>', unsafe_allow_html=True)
    grounding = st.selectbox("Grounding", list(GROUNDING_LABELS), format_func=GROUNDING_LABELS.get,
                             label_visibility="collapsed")
    allow_live, replay_file = False, None
    if grounding == "live":
        allow_live = st.checkbox("Allow real Gemini requests (3 per plan)")
    if grounding == "replay":
        recordings = sorted(RECORDINGS_DIR.glob("*.json"), reverse=True) if RECORDINGS_DIR.exists() else []
        choice = st.selectbox("Recording", [None, *recordings],
                              format_func=lambda f: "Bundled (hand-authored)" if f is None
                              else f"Live run {f.stem[:15]}")
        replay_file = str(choice) if choice else None

cfg = RunConfig(grounding_mode=grounding, max_vlm_calls=3, replay_file=replay_file,
                results_dir=os.environ.get("SYMBOLIZER_RESULTS_DIR") or None)
if "pipeline" not in st.session_state or st.session_state.get("cfg") != asdict(cfg):
    try:
        st.session_state.pipeline = Pipeline(cfg)
    except LiveGroundingError as e:  # .env incomplete: nothing was sent
        st.error(f"Live mode is not ready: {e}")
        st.stop()
    st.session_state.cfg = asdict(cfg)
    st.session_state.gripper_x = None
p: Pipeline = st.session_state.pipeline
labels = p.scenario.cube_labels


def finalize_if_done() -> None:
    if p.executor is not None and p.executor.done:
        p.finalize()  # writes the run log


# ---------------------------------------------------------------- controls
st.title("SYMBOLIZER · Blocksworld")
st.markdown(legend_html(labels), unsafe_allow_html=True)
b1, b2, b3, b4, b5 = st.columns(5)
live_blocked = grounding == "live" and not allow_live
if b1.button("Generate Plan", type="primary", use_container_width=True, disabled=live_blocked):
    p.plan()
    st.session_state.gripper_x = None
    if p.plan_result is None or not p.plan_result.solved:
        p.finalize()
can_execute = p.executor is not None and not p.executor.done
animate_steps = 0
if b2.button("▶ Play", disabled=not can_execute, use_container_width=True):
    animate_steps = len(p.executor.plan)
if b3.button("Next Step", disabled=not can_execute, use_container_width=True):
    animate_steps = 1
if b4.button("Execute Plan", disabled=not can_execute, use_container_width=True):
    p.executor.run()
    finalize_if_done()
if b5.button("Reset", use_container_width=True):
    st.session_state.pipeline = Pipeline(cfg)  # fresh world and run id
    st.session_state.gripper_x = None
    st.rerun()

# ---------------------------------------------------------------- status
ex = p.executor
if p.failure_reason and ex is None:
    st.error(f"Planning failed — {p.failure_reason}")
elif ex is None:
    st.info("No plan yet — press **Generate Plan**.")
elif ex.status == "succeeded":
    st.success(f"GOAL ACHIEVED — {len(ex.steps)} actions executed, goal verified on the environment.")
elif ex.status == "failed":
    st.error(f"GOAL FAILED — {ex.failure_reason}")
else:
    st.info(f"Plan ready ({len(ex.plan)} actions) — executed {ex.index}/{len(ex.plan)}.")

# ---------------------------------------------------------------- states
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown("##### Initial state")
    st.markdown(state_svg(p.env.atoms(p.env.initial_state), labels), unsafe_allow_html=True)
with c2:
    st.markdown("##### Current state")
    canvas, caption = st.empty(), st.empty()
    if animate_steps:
        gx = st.session_state.get("gripper_x")
        for _ in range(animate_steps):
            if p.executor.done:
                break
            before = p.env.atoms()
            rec = p.executor.step()               # real transition on the simulator
            if rec is None or not rec.executed:   # illegal action: shown in the status
                break
            caption.caption(f"{rec.index + 1}/{len(p.executor.plan)}  `{rec.action}`")
            frames, gx = transition_frames(before, p.env.atoms(), rec.action, labels, gripper_x=gx)
            for frame in frames:
                canvas.markdown(frame, unsafe_allow_html=True)
                time.sleep(FRAME_DELAY)
        st.session_state.gripper_x = gx
        finalize_if_done()
        st.rerun()
    canvas.markdown(state_svg(p.env.atoms(), labels, gripper_x=st.session_state.get("gripper_x")),
                    unsafe_allow_html=True)
with c3:
    st.markdown("##### Goal state")
    st.markdown(state_svg(p.env.goal_atoms, labels, partial=True), unsafe_allow_html=True)

# ---------------------------------------------------------------- action sequence
st.subheader("Action sequence")
pr, g = p.plan_result, p.grounding
if pr is None or not pr.solved:
    st.write("—")
else:
    st.markdown(plan_html(pr.plan, labels, [s.executed for s in ex.steps] if ex else [],
                          ex.index if ex and not ex.done else None), unsafe_allow_html=True)

# ---------------------------------------------------------------- measurements of this run
if g is not None:
    source = ("Oracle" if g.uses_ground_truth else "VLM" if g.vlm_derived else "Replay")
    _, _, f1_init = set_scores(g.init_atoms, p.env.atoms(p.env.initial_state))
    _, _, f1_goal = set_scores(g.goal_atoms, p.env.goal_atoms)
    st.subheader("This run")
    m = st.columns(6)
    m[0].metric("Source", source, help=g.provenance)
    m[1].metric("API calls", g.vlm_calls, help="Real VLM requests made in this run (0 when replaying a recording)")
    m[2].metric("State F1", f"{f1_init:.2f}", help="Grounded initial state vs. ground truth")
    m[3].metric("Goal F1", f"{f1_goal:.2f}", help="Grounded goal vs. true goal")
    if pr is not None:
        m[4].metric(pr.search_count_unit.capitalize() or "Search", pr.search_count)
        m[5].metric("Time", f"{pr.planning_time_s * 1000:.1f} ms")
    if g.uses_ground_truth:
        st.caption("Oracle grounding copies the ground truth — these F1 values are 1.0 by construction "
                   "and are not a VLM measurement.")

    # ------------------------------------------------------------ inside the pipeline
    st.subheader("How it works")
    t1, t2, t3, t4, t5 = st.tabs(["1 · Camera", "2 · VLM grounding", "3 · Symbolic problem",
                                  "4 · Search", "5 · Execution"])
    with t1:
        st.image(p.env.render(p.env.initial_state), width=300)
        st.caption("Image of the initial state, drawn by the original PDDLGym renderer. "
                   "This is the input the VLM grounds.")
    with t2:
        st.caption(g.provenance)
        if g.uses_ground_truth:
            st.json({"objects": [o["name"] for o in g.objects], "initial_state": g.init_atoms,
                     "goal": g.goal_atoms})
        for t in g.trace if not g.uses_ground_truth else []:
            usage = t.get("usage") or {}
            meta = [f"{t['latency_s']} s" if "latency_s" in t else None,
                    f"{usage.get('prompt_tokens')} → {usage.get('completion_tokens')} tokens"
                    if usage.get("prompt_tokens") else None]
            st.markdown(f"**{t['stage']}**  " + " · ".join(x for x in meta if x))
            left, right = st.columns(2)
            with left:
                st.caption(f"Prompt ({t['request']['n_messages']} messages incl. few-shot examples)")
                st.code(t["request"]["final_prompt"], language=None, wrap_lines=True)
            with right:
                st.caption("Structured JSON answer")
                st.json(t["response"], expanded=True)
        st.markdown("**Grounded vs. ground truth**")
        true_init, true_goal = set(p.env.atoms(p.env.initial_state)), set(p.env.goal_atoms)
        st.json({"initial_state": {"missing": sorted(true_init - set(g.init_atoms)),
                                   "extra": sorted(set(g.init_atoms) - true_init)},
                 "goal": {"missing": sorted(true_goal - set(g.goal_atoms)),
                          "extra": sorted(set(g.goal_atoms) - true_goal)}})
    with t3:
        if pr is not None and pr.grounded_problem_pddl:
            st.caption("PDDL problem built from the grounding (original build_problem_pddl). "
                       "The planner sees only this — never the true state.")
            st.code(pr.grounded_problem_pddl, language="lisp")
        else:
            st.write("—")
    with t4:
        if pr is not None:
            st.markdown("Original SYMBOLIZER search: **A\\* with goal-count heuristic** "
                        "(`AStarLLM` + `WithGoalCountH`).")
            st.json({k: v for k, v in pr.to_dict().items() if k != "grounded_problem_pddl"})
    with t5:
        if ex is None or not ex.steps:
            st.write("Not executed yet.")
        else:
            for s in ex.steps:
                st.markdown(plan_html([s.action], labels, [s.executed]).replace(
                    f'<span class="bw-num">1</span>', f'<span class="bw-num">{s.index + 1}</span>'),
                    unsafe_allow_html=True)
                st.code(" ".join(s.atoms_after) if s.executed else s.error, language=None, wrap_lines=True)
            if ex.done:
                v = ex.validate_goal()
                st.json({"true_goal": v.true_goal, "achieved": v.achieved, "unsatisfied": v.unsatisfied,
                         "run_log": str(p.log_path) if p.log_path else None})
