# Upstream smoke test — status (2026-12-09)

Upstream commit: `2295f356c1f210bc63604053b253810cb714b963`.
Host: Windows 11 Pro, Python 3.11.9, Docker client 28.0.4, NVIDIA RTX 3070 (not used).

## 1. Official Docker smoke test (`upstream/symbolizer/smoke_test.sh`) — NOT RUN (blocked)

`smoke_test.sh` builds the image (`docker build`) and runs five stages in containers.
It could not be executed because the Docker engine was not available:

```
$ docker info
error during connect: Get "http://%2F%2F.%2Fpipe%2FdockerDesktopLinuxEngine/v1.48/info":
open //./pipe/dockerDesktopLinuxEngine: The system cannot find the file specified.
```

What was tried:
- Docker Desktop (`C:\Program Files\Docker\Docker\Docker Desktop.exe`) was launched twice
  from the agent session. In both cases no Docker process remained running, the service
  `com.docker.service` stayed `Stopped` (start type `Manual`), and the WSL distribution
  `docker-desktop` stayed `Stopped`. The Docker Desktop log contained no error line.
- Likely cause (not verified): Docker Desktop has to be started from the user's interactive
  desktop session (and may need the privileged service, which needs elevation).

**To run it yourself** (Git Bash, from `upstream/symbolizer/`, after starting Docker Desktop
and waiting until it reports "Engine running"):

```bash
cd upstream/symbolizer
bash smoke_test.sh
```

The script only adds containers and a local image `symbolizer-release:latest`; it does
not modify the submodule. Record the output here when it has run.

## 2. Native equivalent of the five smoke-test stages — PASSED

The same commands the script runs inside the container were executed natively in the
project venv (`.venv`, see README), from `upstream/symbolizer/` with
`PYTHONPATH="pddlgym;."` and `MPLBACKEND=Agg`. Output directories were redirected to
`results/upstream_native/` so the submodule stays unmodified.

| Stage (smoke_test.sh) | Command | Result |
|---|---|---|
| import checks | the script's Python snippet | `import checks OK (incl. viplan simulator; ...)` |
| grounding dry-run | `python -m experiments.run_grounding_eval --config config.yaml --dataset all --dry-run --output_dir <out>` | exit 0 |
| planning dry-run | `python -m experiments.run_planning_benchmark --dry_run --data_dir experiments/data/planning --output_dir <out>` | exit 0 |
| offline planning reproduction | `python -m experiments.run_planning_benchmark --data_dir experiments/data/planning --budget 2000 --output_dir <out>` (= what `regenerate_all_tables --smoke` runs; called directly because `regenerate_all_tables` hard-codes its output inside the submodule) | exit 0, table below |
| rendering (visualization) | the script's Python snippet | blocks 960x960 (7 literals), hanoi 1260x450 (18), hanoi_color 1260x450 (18) — `rendering (visualization) OK` |

Offline planner re-execution, budget 2000 (copied from our run's stdout; 2 bundled problems per domain):

```
Domain                   N    IWK (sol / avg_exp)    SIW (sol / avg_exp)    BFWS (sol / avg_exp)    A* (sol / avg_exp)    A*+Nov (sol / avg_exp)
  PDDLGym-Blocks         2   0/2  avg=    0     2/2  avg=   84     2/2  avg=   10     2/2  avg=    6     2/2  avg=   13
  PDDLGym-Hanoi          2   2/2  avg=   23     2/2  avg=   15     2/2  avg=   23     2/2  avg=    7     2/2  avg=    9
  PDDLGym-HanoiColor     2   2/2  avg=   19     2/2  avg=   15     2/2  avg=   24     2/2  avg=    5     2/2  avg=    9
  PyBullet-Blocks        2   0/2  avg=    0     2/2  avg=   84     2/2  avg=   10     2/2  avg=    6     2/2  avg=   13
  PyBullet-Hanoi         2   2/2  avg=   19     2/2  avg=   13     2/2  avg=   14     2/2  avg=    5     2/2  avg=    9
  Kitchen                2   2/2  avg=   17     2/2  avg=   16     2/2  avg=   17     2/2  avg=    5     2/2  avg=    8
  ViPlan-Blocks         (skipped - requires external ViPlan checkout; set VIPLAN_ROOT)
  ViPlan-Household       2   2/2  avg=   29     2/2  avg=   15     2/2  avg=   31     2/2  avg=   12     2/2  avg=   15
  TOTAL (all probs)          10/14  avg=   73   14/14  avg=   34   14/14  avg=   18   14/14  avg=    6   14/14  avg=   11
```

Observations (from this run only; not compared with the paper yet):
- The bundled planning data contains only **2 problems per domain**; these numbers are a
  smoke check, not a reproduction of the paper's Tables 4–5.
- `IWK` (width ≤ 2, K = 1, the benchmark's setting) solves 0/2 Blocksworld problems within
  the budget; all other algorithms solve all 14 problems.
- "avg_exp" mixes units: expansions for A*/A*+Nov, observations for IWK/SIW/BFWS.

## 3. Installation findings

- `pip install -r upstream/symbolizer/requirements.txt` succeeded, but importing `pddlgym`
  failed with `ModuleNotFoundError: No module named 'skimage'`: `scikit-image` (and
  `networkx`) are required by the bundled PDDLGym fork's own `setup.py`, not by the
  top-level requirements. Upstream's documented path (`pip install -e ./pddlgym`) would
  pull them in; we install them explicitly instead (see `requirements.txt`).
- Installing `streamlit` together with the upstream requirements in one `pip install`
  call sent pip into long backtracking over old Streamlit versions; installing the
  upstream requirements first and Streamlit afterwards resolves cleanly
  (`streamlit==1.68.0`, `pip check`: no broken requirements).
- `gym==0.26.2` prints an "unmaintained" notice on import; harmless for these code paths.
