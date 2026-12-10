"""Small HTML pieces for the Streamlit demo: colour markers, the plan list, set scores."""

from __future__ import annotations

from html import escape
from typing import Dict, Iterable, List, Optional, Tuple

from src.visualization.svg import PALETTE

STYLE = """
<style>
.bw-legend{display:flex;gap:8px;margin:-6px 0 10px 0}
.bw-chip{display:inline-flex;align-items:center;justify-content:center;width:22px;height:22px;
  border-radius:5px;color:#fff;font:700 12px 'Segoe UI',sans-serif;border:1.5px solid rgba(0,0,0,.35);
  box-shadow:inset 0 2px 0 rgba(255,255,255,.35);vertical-align:middle}
.bw-plan{display:flex;flex-direction:column;gap:6px;margin:4px 0 8px 0}
.bw-step{display:flex;align-items:center;gap:12px;padding:6px 10px;border-radius:8px;
  background:rgba(148,163,184,.08);font:14px 'Segoe UI',sans-serif;color:#cbd5e1}
.bw-num{flex:0 0 26px;height:26px;border-radius:50%;display:flex;align-items:center;
  justify-content:center;font-weight:700;font-size:13px;border:2px solid #64748b;color:#94a3b8}
.bw-step.done .bw-num{background:#16a34a;border-color:#16a34a;color:#fff}
.bw-step.next{background:rgba(59,130,246,.12)}
.bw-step.next .bw-num{border-color:#3b82f6;color:#3b82f6}
.bw-step.failed .bw-num{background:#dc2626;border-color:#dc2626;color:#fff}
.bw-verb{font-family:Consolas,monospace;min-width:72px;color:#e2e8f0}
.bw-arrow{color:#64748b}
</style>
"""


def chip(name: str, labels: Dict[str, str]) -> str:
    base, dark, _ = PALETTE.get(name, (name, "#334155", ""))
    return (f'<span class="bw-chip" title="{escape(name)}" style="background:{base};'
            f'border-color:{dark}">{escape(labels.get(name, name[:1].upper()))}</span>')


def legend_html(labels: Dict[str, str]) -> str:
    """Cube markers (letter on the cube's colour), no words."""
    names = sorted(labels, key=labels.get)
    return STYLE + '<div class="bw-legend">' + "".join(chip(n, labels) for n in names) + "</div>"


def action_html(action: str, labels: Dict[str, str]) -> str:
    """``(stack green blue)`` -> ``stack [C] → [B]`` with colour markers."""
    parts = action.strip("()").split()
    verb, args = parts[0], parts[1:]
    body = ' <span class="bw-arrow">→</span> '.join(chip(a, labels) for a in args)
    return f'<span class="bw-verb">{escape(verb)}</span>{body}'


def plan_html(plan: List[str], labels: Dict[str, str], executed: Optional[List[bool]] = None,
              next_index: Optional[int] = None) -> str:
    """Numbered plan; done = green, next = blue outline, failed = red, pending = grey."""
    executed = executed or []
    rows = []
    for i, action in enumerate(plan):
        if i < len(executed):
            cls = "done" if executed[i] else "failed"
        elif next_index is not None and i == next_index:
            cls = "next"
        else:
            cls = "pending"
        rows.append(f'<div class="bw-step {cls}"><span class="bw-num">{i + 1}</span>'
                    f'{action_html(action, labels)}</div>')
    return STYLE + '<div class="bw-plan">' + "".join(rows) + "</div>"


def set_scores(predicted: Iterable[str], true: Iterable[str]) -> Tuple[float, float, float]:
    """Precision, recall, F1 of a predicted atom set against the true one (1.0 if both empty)."""
    p, t = set(predicted), set(true)
    if not p and not t:
        return 1.0, 1.0, 1.0
    tp = len(p & t)
    precision = tp / len(p) if p else 0.0
    recall = tp / len(t) if t else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1
