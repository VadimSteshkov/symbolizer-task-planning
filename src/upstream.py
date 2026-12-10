"""Access to the original SYMBOLIZER implementation in ``upstream/symbolizer``.

The submodule is used *as is*: instead of ``pip install -e`` (which would write
``*.egg-info`` into the submodule) the upstream sources are put on ``sys.path``.

Two upstream quirks are handled here:

* ``upstream/symbolizer/pddlgym`` must come before ``upstream/symbolizer`` so that
  ``import pddlgym`` resolves to the bundled (modified) PDDLGym fork.
* ``symbolizer/ssr_parsing/ssr_parsing.py`` reads ``./config.yaml`` relative to the
  *current working directory* at import time, and the bundled datasets use paths
  relative to the upstream root. :func:`upstream_cwd` temporarily switches the cwd.
"""

from __future__ import annotations

import contextlib
import os
import subprocess
import sys
import warnings
from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_ROOT = PROJECT_ROOT / "upstream" / "symbolizer"
UPSTREAM_PDDLGYM = UPSTREAM_ROOT / "pddlgym"

# Blocksworld domain used by the paper's grounding dataset and planning benchmark.
BLOCKS_DOMAIN_FILE = UPSTREAM_ROOT / "experiments" / "data" / "pddlgym_grounding" / "blocks" / "domain.pddl"
# Grounding dataset of the paper (Tables 1-3); used for few-shot examples.
PDDLGYM_GROUNDING_DATASET = UPSTREAM_ROOT / "experiments" / "data" / "datasets" / "pddlGYM_dataset_grounding.json"


def setup_upstream_path() -> None:
    """Put the upstream packages on ``sys.path`` (idempotent)."""
    if not UPSTREAM_ROOT.joinpath("symbolizer").is_dir():
        raise RuntimeError(
            f"Upstream SYMBOLIZER not found at {UPSTREAM_ROOT}. "
            "Run: git submodule update --init --recursive"
        )
    for p in (str(UPSTREAM_ROOT), str(UPSTREAM_PDDLGYM)):
        if p in sys.path:
            sys.path.remove(p)
    # Inserted in reverse order: pddlgym fork first, then the upstream root.
    sys.path.insert(0, str(UPSTREAM_ROOT))
    sys.path.insert(0, str(UPSTREAM_PDDLGYM))
    os.environ.setdefault("MPLBACKEND", "Agg")
    # Upstream depends on the unmaintained `gym` package, which warns on import.
    warnings.filterwarnings("ignore", message=r".*Gym has been unmaintained.*")


@contextlib.contextmanager
def upstream_cwd():
    """Temporarily run with the upstream root as working directory."""
    old = os.getcwd()
    os.chdir(UPSTREAM_ROOT)
    try:
        yield UPSTREAM_ROOT
    finally:
        os.chdir(old)


@lru_cache(maxsize=1)
def upstream_commit() -> str:
    """Exact commit of the upstream submodule (``unknown`` if git is unavailable)."""
    try:
        out = subprocess.run(
            ["git", "-C", str(UPSTREAM_ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True, timeout=10,
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _preload_upstream_modules() -> None:
    """Import the upstream packages once, with the upstream root as cwd.

    ``symbolizer.search_eval`` imports ``ssr_parsing`` (via the simulators), which reads
    ``./config.yaml`` at import time. After this preload the modules are cached in
    ``sys.modules`` and can be imported from anywhere.
    """
    with upstream_cwd():
        import pddlgym  # noqa: F401
        import symbolizer.search_eval  # noqa: F401
        import symbolizer.ssr_parsing.ssr_parsing  # noqa: F401


setup_upstream_path()
_preload_upstream_modules()
