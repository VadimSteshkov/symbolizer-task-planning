"""Lightweight 2D SVG drawing of a Blocksworld state (our demo layer, not part of upstream).

Every *key* picture is computed from canonical atom strings of a real state of the
pipeline (ground-truth env state, or a goal description). For the animation,
:func:`transition_frames` adds in-between frames for one executed action: the crane moves
over the cube, descends, closes or opens its fingers, lifts. These in-between frames are
purely visual interpolation between the state *before* and the state *after* the action,
both of which are read from the simulator.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from html import escape
from typing import Dict, Iterable, List, Optional, Tuple

from src.environment.blocksworld import stacks_from_atoms

CUBE = 56
GAP = 24
GRIPPER_H = 112       # free space above the highest possible tower (crane, held cube)
RAIL_Y = 12           # crane rail
GRIP_REST_Y = 30      # y of the crane head at rest
HELD_OFFSET = 14      # a held cube hangs this far below the head
TABLE_T = 14          # table-top thickness
LEG_H = 22

# base, dark (edges), light (highlight / goal fill)
PALETTE = {
    "red": ("#ef4444", "#b91c1c", "#fecaca"),
    "blue": ("#3b82f6", "#1d4ed8", "#bfdbfe"),
    "green": ("#22c55e", "#15803d", "#bbf7d0"),
    "yellow": ("#facc15", "#a16207", "#fef08a"),
}


@dataclass
class Pose:
    """Cube positions (top-left corners), crane head (centre x, y) and finger closure 0..1."""
    cubes: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    gripper: Tuple[float, float] = (0.0, GRIP_REST_Y)
    grip: float = 0.0


@dataclass(frozen=True)
class Canvas:
    width: float
    height: float
    table_y: float


def canvas_for(n_slots: int) -> Canvas:
    """Constant canvas for a scene of ``n_slots`` cubes (all frames have the same size)."""
    width = n_slots * (CUBE + GAP) + GAP
    table_y = GRIPPER_H + n_slots * CUBE + 8
    return Canvas(width, table_y + TABLE_T + LEG_H + 4, table_y)


def layout(atoms: Iterable[str], labels: Optional[Dict[str, str]] = None, n_slots: int = 3,
           gripper_x: Optional[float] = None) -> Pose:
    """Pose of a state: towers on the table, held cube in the crane's fingers."""
    labels = labels or {}
    stacks, held = stacks_from_atoms(atoms)
    order = {name: i for i, name in enumerate(sorted(labels, key=labels.get))}
    stacks.sort(key=lambda s: order.get(s[0], 99))
    n_slots = max(n_slots, len(stacks))
    cv = canvas_for(n_slots)
    # A tower stays in the slot of its bottom cube (A | B | C), so nothing jumps sideways.
    slots = [order.get(t[0], i) for i, t in enumerate(stacks)]
    if len(set(slots)) != len(slots) or max(slots, default=0) >= n_slots:
        slots = list(range(len(stacks)))
    pose = Pose()
    for i, tower in zip(slots, stacks):
        x = GAP + i * (CUBE + GAP)
        for level, name in enumerate(tower):
            pose.cubes[name] = (x, cv.table_y - (level + 1) * CUBE)
    gx = cv.width / 2 if gripper_x is None else gripper_x
    pose.gripper = (gx, GRIP_REST_Y)
    if held:
        pose.cubes[held] = (gx - CUBE / 2, GRIP_REST_Y + HELD_OFFSET)
        pose.grip = 1.0
    return pose


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

_DEFS = (
    "<defs>"
    '<filter id="bw-shadow" x="-30%" y="-30%" width="160%" height="160%">'
    '<feDropShadow dx="2" dy="4" stdDeviation="3" flood-opacity="0.22"/></filter>'
    '<linearGradient id="bw-bg" x1="0" y1="0" x2="0" y2="1">'
    '<stop offset="0" stop-color="#f8fafc"/><stop offset="1" stop-color="#e2e8f0"/></linearGradient>'
    '<linearGradient id="bw-wood" x1="0" y1="0" x2="0" y2="1">'
    '<stop offset="0" stop-color="#b07d48"/><stop offset="1" stop-color="#7c5230"/></linearGradient>'
    '<linearGradient id="bw-metal" x1="0" y1="0" x2="0" y2="1">'
    '<stop offset="0" stop-color="#94a3b8"/><stop offset="1" stop-color="#475569"/></linearGradient>'
    + "".join(
        f'<linearGradient id="bw-cube-{n}" x1="0" y1="0" x2="1" y2="1">'
        f'<stop offset="0" stop-color="{light}"/><stop offset="0.35" stop-color="{base}"/>'
        f'<stop offset="1" stop-color="{dark}"/></linearGradient>'
        for n, (base, dark, light) in PALETTE.items())
    + "</defs>"
)


def _colors(name: str) -> Tuple[str, str, str]:
    return PALETTE.get(name, (name, "#334155", "#e2e8f0"))


def _cube(x: float, y: float, name: str, label: str, goal: bool = False) -> str:
    base, dark, light = _colors(name)
    if goal:  # goal description: light fill, dashed outline
        return (f'<g data-cube="{escape(name)}">'
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{CUBE}" height="{CUBE}" rx="8" fill="{light}" '
                f'fill-opacity="0.7" stroke="{dark}" stroke-width="2" stroke-dasharray="6 4"/>'
                f'<text x="{x + CUBE / 2:.1f}" y="{y + CUBE / 2 + 7:.1f}" text-anchor="middle" '
                f'font-family="Segoe UI, sans-serif" font-size="20" font-weight="700" fill="{dark}">'
                f'{escape(label)}</text></g>')
    fill = f"url(#bw-cube-{name})" if name in PALETTE else base
    return (f'<g data-cube="{escape(name)}" filter="url(#bw-shadow)">'
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{CUBE}" height="{CUBE}" rx="8" fill="{fill}" '
            f'stroke="{dark}" stroke-width="2"/>'
            f'<rect x="{x + 7:.1f}" y="{y + 6:.1f}" width="{CUBE - 26}" height="7" rx="3.5" '
            f'fill="#ffffff" fill-opacity="0.35"/>'
            f'<text x="{x + CUBE / 2:.1f}" y="{y + CUBE / 2 + 8:.1f}" text-anchor="middle" '
            f'font-family="Segoe UI, sans-serif" font-size="22" font-weight="700" fill="#ffffff" '
            f'stroke="{dark}" stroke-width="0.8" paint-order="stroke">{escape(label)}</text></g>')


def _table(cv: Canvas) -> str:
    y, w = cv.table_y, cv.width
    return (f'<rect x="{w * 0.12:.1f}" y="{y + TABLE_T}" width="10" height="{LEG_H}" fill="#6b4426"/>'
            f'<rect x="{w * 0.88 - 10:.1f}" y="{y + TABLE_T}" width="10" height="{LEG_H}" fill="#6b4426"/>'
            f'<rect x="4" y="{y}" width="{w - 8}" height="{TABLE_T}" rx="4" fill="url(#bw-wood)" '
            f'filter="url(#bw-shadow)"/>')


def _crane(cv: Canvas, gx: float, gy: float, grip: float) -> str:
    span = CUBE / 2 + 13 - 11 * grip          # finger inner edge: open -> touching the cube
    return (f'<rect x="4" y="{RAIL_Y - 3}" width="{cv.width - 8}" height="6" rx="3" fill="#cbd5e1"/>'
            f'<rect x="{gx - 17:.1f}" y="{RAIL_Y - 6}" width="34" height="12" rx="3" fill="url(#bw-metal)"/>'
            f'<line x1="{gx:.1f}" y1="{RAIL_Y + 6}" x2="{gx:.1f}" y2="{gy:.1f}" stroke="#475569" stroke-width="2.5"/>'
            f'<rect x="{gx - 48:.1f}" y="{gy:.1f}" width="96" height="12" rx="4" fill="url(#bw-metal)" '
            f'filter="url(#bw-shadow)"/>'
            f'<rect x="{gx - span - 7:.1f}" y="{gy + 8:.1f}" width="7" height="36" rx="3" fill="#475569"/>'
            f'<rect x="{gx + span:.1f}" y="{gy + 8:.1f}" width="7" height="36" rx="3" fill="#475569"/>')


def draw(pose: Pose, labels: Optional[Dict[str, str]] = None, n_slots: int = 3, title: str = "",
         partial: bool = False) -> str:
    labels = labels or {}
    cv = canvas_for(max(n_slots, len(pose.cubes)))
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {cv.width} {cv.height}" '
             f'width="100%" style="max-width:{cv.width * 1.5}px">', _DEFS,
             f'<rect x="0" y="0" width="{cv.width}" height="{cv.height}" rx="10" fill="url(#bw-bg)"/>']
    if title:
        parts.append(f'<text x="10" y="20" font-family="Segoe UI, sans-serif" font-size="13" '
                     f'fill="#64748b">{escape(title)}</text>')
    parts.append(_table(cv))
    for name, (x, y) in sorted(pose.cubes.items(), key=lambda kv: -kv[1][1]):  # lower cubes first
        parts.append(_cube(x, y, name, labels.get(name, name[:1].upper()), goal=partial))
    if not partial:
        parts.append(_crane(cv, pose.gripper[0], pose.gripper[1], pose.grip))
    parts.append("</svg>")
    return "".join(parts)


def state_svg(atoms: Iterable[str], labels: Optional[Dict[str, str]] = None, title: str = "",
              n_slots: int = 3, partial: bool = False, gripper_x: Optional[float] = None) -> str:
    """SVG of towers on a table plus the crane (holding a cube if ``holding`` is true).

    ``partial=True`` draws a goal description (dashed cubes, no crane).
    """
    return draw(layout(atoms, labels, n_slots, gripper_x), labels, n_slots, title, partial)


# ---------------------------------------------------------------------------
# Animation of one executed action
# ---------------------------------------------------------------------------

def _ease(t: float) -> float:
    return 0.5 - 0.5 * math.cos(math.pi * t)


def _lerp_pose(a: Pose, b: Pose, t: float) -> Pose:
    t = _ease(t)
    cubes = {}
    for name in a.cubes.keys() | b.cubes.keys():
        ax, ay = a.cubes.get(name) or b.cubes[name]
        bx, by = b.cubes.get(name) or a.cubes[name]
        cubes[name] = (ax + (bx - ax) * t, ay + (by - ay) * t)
    (gax, gay), (gbx, gby) = a.gripper, b.gripper
    return Pose(cubes, (gax + (gbx - gax) * t, gay + (gby - gay) * t), a.grip + (b.grip - a.grip) * t)


def key_poses(before_atoms: Iterable[str], after_atoms: Iterable[str], action: str,
              labels: Optional[Dict[str, str]] = None, n_slots: int = 3,
              gripper_x: Optional[float] = None) -> List[Pose]:
    """Key poses of one action: before, travel, reach, grab/release, after."""
    before_atoms, after_atoms = list(before_atoms), list(after_atoms)
    parts = action.strip("()").split()
    name, cube = parts[0], parts[1]
    picking = name in ("pick-up", "unstack")
    before = layout(before_atoms, labels, n_slots, gripper_x)
    after_probe = layout(after_atoms, labels, n_slots)
    # column where the crane must be: where the cube is (pick) or where it will be (place)
    cube_x = (before if picking else after_probe).cubes[cube][0]
    gx = cube_x + CUBE / 2
    travel = layout(before_atoms, labels, n_slots, gx)   # a held cube travels with the crane
    after = layout(after_atoms, labels, n_slots, gx)
    if picking:   # descend open, close the fingers, lift
        reach = Pose(dict(travel.cubes), (gx, before.cubes[cube][1] - HELD_OFFSET), 0.0)
        hand = Pose(dict(reach.cubes), reach.gripper, 1.0)
    else:         # descend holding, open the fingers, rise empty
        reach = Pose(dict(travel.cubes), (gx, after.cubes[cube][1] - HELD_OFFSET), 1.0)
        reach.cubes[cube] = after.cubes[cube]
        hand = Pose(dict(reach.cubes), reach.gripper, 0.0)
    return [before, travel, reach, hand, after]


def transition_frames(before_atoms: Iterable[str], after_atoms: Iterable[str], action: str,
                      labels: Optional[Dict[str, str]] = None, n_slots: int = 3,
                      gripper_x: Optional[float] = None, steps: int = 10) -> Tuple[List[str], float]:
    """SVG frames animating one action, and the crane x after it."""
    poses = key_poses(before_atoms, after_atoms, action, labels, n_slots, gripper_x)
    frames = [draw(poses[0], labels, n_slots)]
    for a, b in zip(poses, poses[1:]):
        if a.cubes == b.cubes and a.gripper == b.gripper and a.grip == b.grip:
            continue
        n = max(4, steps // 2) if a.gripper == b.gripper and a.cubes == b.cubes else steps
        frames.extend(draw(_lerp_pose(a, b, i / n), labels, n_slots) for i in range(1, n + 1))
    return frames, poses[-1].gripper[0]
