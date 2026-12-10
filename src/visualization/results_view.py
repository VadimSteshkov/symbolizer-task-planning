"""Results page of the Streamlit app: reproduction of the grounding F1 (read-only).

Everything shown is read from the files of an evaluation run written by
``scripts/eval_grounding.py`` (summary.json, per_sample.csv, recording.json,
f1_vs_reference.png) and from the upstream dataset (ground truth, images). No request
is made here.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any, Dict, List

from src import upstream
from src.grounding.grounders import upstream_atom_to_str
from src.pipeline import DEFAULT_VLM_RESULTS

STAGES = [("objects", "Objects"), ("predicates", "Predicates"), ("goal", "Goal")]


def eval_dir() -> Path:
    return Path(os.environ.get("SYMBOLIZER_EVAL_DIR") or DEFAULT_VLM_RESULTS / "grounding_eval")


def list_runs(root: Path) -> List[Path]:
    if not root.exists():
        return []
    return sorted((d for d in root.iterdir() if (d / "summary.json").exists()), reverse=True)


def _rows(run: Path) -> List[Dict[str, Any]]:
    out = []
    with (run / "per_sample.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for k, v in list(r.items()):
                if v and v.startswith("["):
                    r[k] = json.loads(v)
                elif k.startswith(("f1_", "strict_")) and v:
                    r[k] = float(v)
            out.append(r)
    return out


def _dataset_states() -> Dict[str, Dict[str, Any]]:
    ds = json.loads(upstream.PDDLGYM_GROUNDING_DATASET.read_text(encoding="utf-8"))
    return {p["problem_name"]: p["states"][0] for p in ds["problems"] if p["domain_name"] == "blocks"}


def _recorded(run: Path) -> Dict[tuple, Dict[str, Any]]:
    path = run / "recording.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {(r["stage"], r["observation_id"]): r for r in data["responses"]}


def _atoms(payload: Dict[str, Any]) -> List[str]:
    return sorted(upstream_atom_to_str(a) for a in payload.get("grounded_predicates", []))


def _diff_md(pred: List[str], true: List[str]) -> str:
    """Ground-truth atoms, with missing ones red and hallucinated ones orange."""
    p, t = set(pred), set(true)
    lines = [f"`{a}`" if a in p else f":red[`{a}` — missed]" for a in sorted(t)]
    lines += [f":orange[`{a}` — not in the scene]" for a in sorted(p - t)]
    return "  \n".join(lines) or "—"


def render(st) -> None:
    st.title("Results · Reproduction")
    st.caption("Grounding F1 on the 25 Blocksworld images of the original SYMBOLIZER grounding dataset "
               "(paper Tables 1–3, Blocksworld row), measured with the original prompts and metrics.")
    runs = list_runs(eval_dir())
    if not runs:
        st.info("No evaluation run yet. Run: `python -m scripts.eval_grounding --grounding live --allow-live`")
        return
    run = st.selectbox("Evaluation run", runs, format_func=lambda d: d.name)
    s = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    rows, states, rec = _rows(run), _dataset_states(), _recorded(run)
    ref = s["reference"]

    kind = "real VLM measurement" if s["result_type"] == "vlm_benchmark" else "OFFLINE — not a VLM measurement"
    st.markdown(f"**{s.get('model') or s['grounding']}** · {s['num_examples']} few-shot examples · "
                f"{s['n_scored']} of {s['n_samples']} images scored · {s['vlm_calls']} requests · "
                f"1 run (indicative) · {kind}")

    cols = st.columns(3)
    for col, (key, label) in zip(cols, STAGES):
        ours = s["upstream_metric"][key]["avg_f1"]
        col.metric(f"{label} F1", f"{ours:.3f}", delta=f"{ours - ref[key]:+.3f} vs. reported {ref[key]:.2f}",
                   delta_color="off")

    left, right = st.columns([3, 2])
    with left:
        png = run / "f1_vs_reference.png"
        if png.exists():
            st.image(str(png), use_container_width=True)
    with right:
        usages = [r.get("usage") or {} for r in rec.values()]
        tokens = sum(u.get("total_tokens") or 0 for u in usages)
        lat = [r["latency_s"] for r in rec.values() if "latency_s" in r]
        st.markdown("**About these numbers**")
        st.markdown(
            f"- Reported values: {ref['source']} ({ref['model']}); not measured by us.\n"
            f"- Mean over successfully grounded images (original aggregation); "
            f"{s['n_failed']} image(s) failed and are excluded.\n"
            f"- Strict F1 (argument order counts): predicates {s['strict_f1']['predicates']:.3f}, "
            f"goal {s['strict_f1']['goal']:.3f}.\n"
            + (f"- Cost: {len(rec)} answers, {tokens:,} tokens, mean latency "
               f"{sum(lat) / len(lat):.1f} s, free tier (0 €).\n" if lat else ""))

    st.subheader("Per image")
    import pandas as pd
    table = pd.DataFrame([{
        "Image": r["sample"].replace("pddlgym_blocks_", ""),
        "Objects": r.get("f1_objects"), "Predicates": r.get("f1_predicates"), "Goal": r.get("f1_goal"),
        "Status": ("API error — excluded" if r.get("error")
                   else "perfect" if min(r["f1_objects"], r["f1_predicates"], r["f1_goal"]) == 1 else "errors"),
    } for r in rows])
    f1 = st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.2f")
    st.dataframe(table, hide_index=True, use_container_width=True,
                 column_config={"Objects": f1, "Predicates": f1, "Goal": f1})

    st.subheader("Where the VLM made mistakes")
    bad = [r for r in rows if r.get("error") or min(r["f1_objects"], r["f1_predicates"], r["f1_goal"]) < 1]
    if not bad:
        st.write("No errors in this run.")
    for r in bad:
        name = r["sample"]
        title = name.replace("pddlgym_blocks_", "")
        if r.get("error"):
            with st.expander(f"{title} — not scored"):
                st.write(r["error"])
            continue
        with st.expander(f"{title} — F1 objects {r['f1_objects']:.2f} · predicates {r['f1_predicates']:.2f} "
                         f"· goal {r['f1_goal']:.2f}"):
            state = states[name]
            c1, c2, c3 = st.columns([1, 1.3, 1.3])
            c1.image(str(upstream.UPSTREAM_ROOT / state["image_path"]), caption="Input image")
            oid = f"pddlgym_grounding/{name}"
            pred_atoms = _atoms(rec.get(("predicates", oid), {}).get("response", {}))
            pred_goal = _atoms(rec.get(("goal", oid + "/instruction"), {}).get("response", {}))
            with c2:
                st.markdown("**State** (ground truth; red = missed, orange = invented)")
                st.markdown(_diff_md(pred_atoms, _atoms(json.loads(state["atoms"]))))
                if r.get("obj_false_pos") or r.get("obj_false_neg"):
                    st.markdown("**Objects:** " + ", ".join(
                        [f":orange[+{o[0]}]" for o in r.get("obj_false_pos") or []]
                        + [f":red[−{o[0]}]" for o in r.get("obj_false_neg") or []]))
            with c3:
                st.markdown("**Goal** (from the instruction)")
                st.caption((upstream.UPSTREAM_ROOT / state["goal_instruction_path"]).read_text(encoding="utf-8"))
                st.markdown(_diff_md(pred_goal, _atoms(json.loads(state["goal_predicates"]))))
