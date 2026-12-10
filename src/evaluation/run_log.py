"""Structured run logs (JSON per run + one CSV index) for later experiments.

Every record carries ``result_type``:

* ``vlm_benchmark`` -- the grounding came from a real VLM, either live in this run
  (``vlm_calls > 0``) or replayed from a recording of a live run (``vlm_calls == 0``);
* ``offline_development`` -- oracle grounding or hand-authored replay; never a VLM result.

Numbers are only ever copied from the run itself; nothing is estimated or filled in.
"""

from __future__ import annotations

import csv
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

CSV_FIELDS = [
    "run_id", "timestamp_utc", "result_type", "scenario_id", "seed", "upstream_commit",
    "grounding_mode", "uses_ground_truth_grounding", "planning_mode", "algorithm",
    "budget", "planning_time_s", "search_count", "search_count_unit", "perception_calls",
    "grounding_calls", "vlm_calls", "vlm_model", "plan_found", "plan_length", "execution_success",
    "goal_achieved", "failure_reason",
]


def result_type_for(vlm_derived: bool) -> str:
    return "vlm_benchmark" if vlm_derived else "offline_development"


def environment_info() -> Dict[str, str]:
    return {"python": sys.version.split()[0], "platform": platform.platform()}


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_run_log(record: Dict[str, Any], results_dir: str | Path) -> Path:
    """Write ``<results_dir>/<run_id>.json`` and append a row to ``runs.csv``."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"{record['run_id']}.json"
    path.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")

    csv_path = results_dir / "runs.csv"
    new = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({k: record.get(k) for k in CSV_FIELDS})
    return path
