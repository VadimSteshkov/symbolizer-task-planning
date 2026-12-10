"""Live grounding with a real VLM: Gemini via the free tier of the Gemini API (v0.2).

The upstream SYMBOLIZER grounding functions run unchanged; only the transport of the one
structured-output request is wrapped so that a run stays **free and quota-safe**:

* **No Vertex AI.** Upstream ``GeminiClient`` defaults to ``GEMINI_USE_VERTEXAI=true``,
  which routes requests through Vertex AI (billed via Google Cloud). We build the client
  ourselves with ``vertexai=False``: plain AI-Studio API key, free tier.
* **No context caching** (a Vertex/paid feature): forced off.
* **No hidden retries.** Upstream can resend one request many times
  (``retry_with_exponential_backoff`` decorator: up to 10 retries,
  ``GEMINI_JSON_PARSE_RETRIES``: 3, ``GeminiClient._call_with_retry``: 5). We call the
  undecorated function (``__wrapped__``) and set both inner retry counts to 1. A failed
  request fails the run; it is never retried automatically.
* **Budgets.** Per-run cap (``max_calls``), a persistent daily ledger kept below the
  free-tier requests-per-day limit (counted per Pacific-time day, as Google does), and a
  minimum interval between requests (requests-per-minute limit). Every *attempted* request
  is counted, also failed ones.
* **Secrets.** The API key is read from ``<project>/.env`` with python-dotenv without
  exporting it to ``os.environ``; it is never written to logs, traces or recordings.
* **Recording.** Every answer is appended to a replay file (``"source": "live_vlm"``), so a
  live run can be re-evaluated later with ``--grounding replay`` at no cost.
* Upstream's own debug logs (``requests.jsonl``, ``responses*.json``) are redirected into
  the run directory instead of the current working directory (the submodule).
"""

from __future__ import annotations

import contextlib
import functools
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional
from zoneinfo import ZoneInfo

from dotenv import dotenv_values

from src import upstream
from src.grounding.grounders import LiveGroundingError, Scenario, UpstreamGrounderBase, _payload

import symbolizer.ssr_parsing.run_eval_vlm as rev  # noqa: E402  (preloaded by src.upstream)

DEFAULT_ENV_FILE = upstream.PROJECT_ROOT / ".env"
DEFAULT_LEDGER = upstream.PROJECT_ROOT / "results" / "vlm" / "usage_ledger.json"
PACIFIC = ZoneInfo("America/Los_Angeles")  # Google resets daily quotas at Pacific midnight

# Free-tier limits of the project's AI Studio key for Gemini 3.1 Flash Lite, as shown in the
# AI Studio rate-limit page on 2026-12-10: 15 RPM, 250K TPM, 500 RPD. We stay below them.
DEFAULT_DAILY_LIMIT = 450
DEFAULT_MIN_INTERVAL_S = 4.5   # <= 13.3 requests per minute
DEFAULT_MAX_CALLS_PER_RUN = 10

# The upstream request function WITHOUT its retry decorator (up to 10 automatic retries).
_UPSTREAM_REQUEST = rev.get_structured_output_parsed.__wrapped__


class VLMBudgetExceeded(LiveGroundingError):
    """Per-run or daily request budget reached; no request was sent."""


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Settings and client
# ---------------------------------------------------------------------------

def load_live_settings(env_file: Path) -> Dict[str, str]:
    """Read provider, model and key from ``.env`` without touching ``os.environ``."""
    env_file = Path(env_file)
    if not env_file.exists():
        raise LiveGroundingError(f"{env_file} not found; copy .env.example to .env and fill it in")
    values = {k: (v or "").strip() for k, v in dotenv_values(env_file).items()}
    if values.get("MODEL_TO_USE", "").lower() != "gemini":
        raise LiveGroundingError("live mode supports only MODEL_TO_USE=gemini (free tier)")
    if values.get("GEMINI_USE_VERTEXAI", "").lower() != "false":
        raise LiveGroundingError("set GEMINI_USE_VERTEXAI=false in .env (Vertex AI is billed)")
    if not values.get("MODEL_NAME"):
        raise LiveGroundingError("MODEL_NAME is empty in .env")
    if not values.get("GOOGLE_API_KEY"):
        raise LiveGroundingError("GOOGLE_API_KEY is empty in .env")
    return {"model_name": values["MODEL_NAME"], "api_key": values["GOOGLE_API_KEY"]}


def make_free_tier_client(api_key: str, model_name: str):
    """Upstream ``GeminiClient`` restricted to the free AI-Studio path, without retries."""
    from symbolizer.ssr_parsing.gemini_client import GeminiClient

    os.environ["GEMINI_CONTEXT_CACHE_ENABLE"] = "false"
    client = GeminiClient(api_key=api_key, model_name=model_name, vertexai=False)
    if client.vertexai or client._context_cache_enabled:
        raise LiveGroundingError("refusing to use a Vertex AI / context-caching client")
    # one API attempt per request (upstream default: up to 5 with sleeps on 429)
    client._call_with_retry = functools.partial(GeminiClient._call_with_retry, client, max_retries=1)
    return client


# ---------------------------------------------------------------------------
# Usage ledger (persistent across runs)
# ---------------------------------------------------------------------------

class UsageLedger:
    """Counts attempted requests per model and Pacific-time day; enforces spacing."""

    def __init__(self, path: Path, daily_limit: int, min_interval_s: float,
                 clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep):
        self.path = Path(path)
        self.daily_limit = daily_limit
        self.min_interval_s = min_interval_s
        self._clock, self._sleep = clock, sleep

    def _load(self) -> Dict[str, Any]:
        if self.path.exists():
            return json.loads(self.path.read_text(encoding="utf-8"))
        return {"days": {}, "last_request_ts": 0.0}

    def _save(self, data: Dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def _day(self) -> str:
        return datetime.fromtimestamp(self._clock(), PACIFIC).strftime("%Y-%m-%d")

    def used_today(self, model: str) -> int:
        return int(self._load()["days"].get(self._day(), {}).get(model, 0))

    def acquire(self, model: str) -> None:
        """Reserve one request or raise :class:`VLMBudgetExceeded` (nothing is sent)."""
        data = self._load()
        day = self._day()
        used = int(data["days"].get(day, {}).get(model, 0))
        if used >= self.daily_limit:
            raise VLMBudgetExceeded(
                f"daily budget reached for {model}: {used}/{self.daily_limit} requests on {day} (Pacific time)")
        wait = self.min_interval_s - (self._clock() - float(data.get("last_request_ts", 0.0)))
        if wait > 0:
            self._sleep(wait)
        data["days"].setdefault(day, {})[model] = used + 1
        data["last_request_ts"] = self._clock()
        self._save(data)


# ---------------------------------------------------------------------------
# Live grounder
# ---------------------------------------------------------------------------

class LiveGrounder(UpstreamGrounderBase):
    """Upstream grounding functions answered by a real Gemini model (free tier)."""

    mode = "live"
    vlm_derived = True
    _ssr_provider = "gemini"

    def __init__(self, scenario: Scenario, env, workdir: Path, num_examples: int = 1,
                 max_calls: int = DEFAULT_MAX_CALLS_PER_RUN, daily_limit: int = DEFAULT_DAILY_LIMIT,
                 min_interval_s: float = DEFAULT_MIN_INTERVAL_S, ledger_path: Optional[Path] = None,
                 recording_path: Optional[Path] = None, env_file: Optional[Path] = None,
                 client=None, request_fn: Optional[Callable] = None, ledger: Optional[UsageLedger] = None):
        self._init_common(scenario, env, workdir, num_examples)
        # module-level defaults are looked up at call time (tests redirect them)
        settings = load_live_settings(env_file or DEFAULT_ENV_FILE)
        self.model_name = settings["model_name"]
        self._client = client if client is not None else make_free_tier_client(settings["api_key"], self.model_name)
        self._request = request_fn or _UPSTREAM_REQUEST
        self.max_calls = max_calls
        self.ledger = ledger or UsageLedger(ledger_path or DEFAULT_LEDGER, daily_limit, min_interval_s)
        self.recording_path = Path(recording_path or self.workdir / "recording.json")
        self.provenance = (f"LIVE {self.model_name} via Gemini API free tier (AI-Studio key, vertexai=False, "
                           f"upstream GeminiClient temperature=0.2, no logprobs, no automatic retries)")
        self._recording = {
            "source": "live_vlm",
            "provenance": f"RECORDED live responses of {self.model_name} (Gemini API free tier), "
                          f"scenario {scenario.id}, num_examples={num_examples}",
            "model": self.model_name,
            "created": utc_now(),
            "responses": [],
        }

    @contextlib.contextmanager
    def _provider_globals(self):
        names = ("client", "MODEL_TO_USE", "MODEL_NAME", "USE_LOGPROBS")
        saved = {n: getattr(rev, n) for n in names}
        env_names = ("REQUESTS_LOG_PATH", "RESPONSES_LOG_PATH", "RESPONSES_CONTENT_LOG_PATH",
                     "GEMINI_JSON_PARSE_RETRIES", "GEMINI_CONTEXT_CACHE_ENABLE")
        saved_env = {n: os.environ.get(n) for n in env_names}
        self.workdir.mkdir(parents=True, exist_ok=True)
        rev.client, rev.MODEL_TO_USE, rev.MODEL_NAME, rev.USE_LOGPROBS = (
            self._client, "gemini", self.model_name, False)
        os.environ.update({
            "REQUESTS_LOG_PATH": str(self.workdir / "upstream_requests.jsonl"),
            "RESPONSES_LOG_PATH": str(self.workdir / "upstream_responses.jsonl"),
            "RESPONSES_CONTENT_LOG_PATH": str(self.workdir / "upstream_responses_content.jsonl"),
            "GEMINI_JSON_PARSE_RETRIES": "1",
            "GEMINI_CONTEXT_CACHE_ENABLE": "false",
        })
        try:
            yield
        finally:
            for n, v in saved.items():
                setattr(rev, n, v)
            for n, v in saved_env.items():
                if v is None:
                    os.environ.pop(n, None)
                else:
                    os.environ[n] = v

    @contextlib.contextmanager
    def _patched(self):
        with self._provider_globals(), super()._patched():
            yield

    def _respond(self, stage, obs_id, messages, schema_response):
        if self.vlm_calls >= self.max_calls:
            raise VLMBudgetExceeded(f"per-run budget reached ({self.max_calls} requests)")
        self.ledger.acquire(self.model_name)   # may wait for the RPM interval or raise
        self.vlm_calls += 1
        t0 = time.perf_counter()
        try:
            completion, parsed = self._request(messages, schema_response, 0, 1)
        except Exception as e:  # network, quota, invalid model name, ...
            raise LiveGroundingError(f"Gemini request failed ({stage}, {obs_id}): {type(e).__name__}: {e}") from e
        latency = time.perf_counter() - t0
        if parsed is None:
            raise LiveGroundingError(f"Gemini returned no parseable answer ({stage}, {obs_id})")
        usage = {}
        with contextlib.suppress(Exception):
            usage = completion.to_dict().get("_gemini_usage", {}) or {}
        payload = _payload(parsed)
        self._recording["responses"].append({
            "stage": stage, "observation_id": obs_id, "response": payload,
            "model": self.model_name, "timestamp_utc": utc_now(),
            "latency_s": round(latency, 3), "usage": usage,
        })
        self.recording_path.parent.mkdir(parents=True, exist_ok=True)
        self.recording_path.write_text(json.dumps(self._recording, indent=2), encoding="utf-8")
        return payload, {"model": self.model_name, "latency_s": round(latency, 3), "usage": usage}
