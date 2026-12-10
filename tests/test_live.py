"""Live grounding (Gemini, free tier) -- tested OFFLINE with a fake model.

No test in this file may reach the network: an autouse fixture replaces the upstream
request function with one that fails the test, and every test injects its own fake.
The real ``.env`` is never read (``DEFAULT_ENV_FILE`` is redirected to a temp file).
"""

import json
import os

import pytest

import src.grounding.live as live
from scripts.run_offline import main as cli_main
from src.environment.blocksworld import BlocksworldEnv, load_scenario
from src.grounding.grounders import LiveGroundingError, ReplayGrounder
from src.grounding.live import LiveGrounder, UsageLedger, VLMBudgetExceeded, load_live_settings
from src.pipeline import DEFAULT_SCENARIO, Pipeline, RunConfig

REAL_CLIENT_FACTORY = live.make_free_tier_client  # captured before the autouse stub
DUMMY_KEY = "dummy-test-key-not-real-1234567890"
FIXTURE = json.loads((DEFAULT_SCENARIO / "replay_responses.json").read_text(encoding="utf-8"))
ANSWERS = {r["stage"]: r["response"] for r in FIXTURE["responses"]}


class FakeCompletion:
    def to_dict(self):
        return {"_gemini_usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}}


class FakeGemini:
    """Answers like a perfect VLM, decided from the upstream prompt text."""

    def __init__(self, fail=False):
        self.calls = 0
        self.fail = fail

    def __call__(self, messages, schema_response, top_logprobs=None, number_answers=1):
        self.calls += 1
        if self.fail:
            raise RuntimeError("429 RESOURCE_EXHAUSTED (fake)")
        content = messages[-1]["content"]
        text = content if isinstance(content, str) else " ".join(
            p.get("text", "") for p in content if isinstance(p, dict))
        stage = ("objects" if "retrieve all objects" in text
                 else "goal" if "Identify the goal states" in text else "predicates")
        return FakeCompletion(), schema_response.model_validate(ANSWERS[stage])


class FakeClock:
    def __init__(self):
        self.t, self.slept = 1_800_000_000.0, []

    def time(self):
        return self.t

    def sleep(self, s):
        self.slept.append(s)
        self.t += s


@pytest.fixture(autouse=True)
def no_network(monkeypatch, tmp_path):
    def forbidden(*a, **k):
        raise AssertionError("a test tried to send a real Gemini request")
    monkeypatch.setattr(live, "_UPSTREAM_REQUEST", forbidden)
    monkeypatch.setattr(live, "make_free_tier_client", lambda key, model: object())
    env_file = tmp_path / ".env"
    env_file.write_text(f"MODEL_TO_USE=gemini\nMODEL_NAME=fake-flash-lite\nGOOGLE_API_KEY={DUMMY_KEY}\n"
                        "GEMINI_USE_VERTEXAI=false\n", encoding="utf-8")
    monkeypatch.setattr(live, "DEFAULT_ENV_FILE", env_file)
    monkeypatch.setattr(live, "DEFAULT_LEDGER", tmp_path / "ledger.json")
    return env_file


@pytest.fixture()
def env():
    return BlocksworldEnv(load_scenario(DEFAULT_SCENARIO))


def make(env, tmp_path, fake=None, clock=None, daily_limit=450, **kw):
    clock = clock or FakeClock()
    ledger = UsageLedger(tmp_path / "ledger.json", daily_limit, 4.5, clock=clock.time, sleep=clock.sleep)
    return LiveGrounder(env.scenario, env, tmp_path / "work", request_fn=fake or FakeGemini(),
                        ledger=ledger, **kw), clock


# -- settings / client -----------------------------------------------------------

@pytest.mark.parametrize("content, msg", [
    ("MODEL_TO_USE=openai\nMODEL_NAME=m\nGOOGLE_API_KEY=k\nGEMINI_USE_VERTEXAI=false\n", "only MODEL_TO_USE=gemini"),
    ("MODEL_TO_USE=gemini\nMODEL_NAME=m\nGOOGLE_API_KEY=k\n", "GEMINI_USE_VERTEXAI=false"),
    ("MODEL_TO_USE=gemini\nMODEL_NAME=m\nGOOGLE_API_KEY=k\nGEMINI_USE_VERTEXAI=true\n", "Vertex AI is billed"),
    ("MODEL_TO_USE=gemini\nMODEL_NAME=\nGOOGLE_API_KEY=k\nGEMINI_USE_VERTEXAI=false\n", "MODEL_NAME is empty"),
    ("MODEL_TO_USE=gemini\nMODEL_NAME=m\nGOOGLE_API_KEY=\nGEMINI_USE_VERTEXAI=false\n", "GOOGLE_API_KEY is empty"),
])
def test_settings_are_validated(tmp_path, content, msg):
    f = tmp_path / "bad.env"
    f.write_text(content, encoding="utf-8")
    with pytest.raises(LiveGroundingError, match=msg):
        load_live_settings(f)


def test_settings_do_not_touch_os_environ(no_network, monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    s = load_live_settings(no_network)
    assert s["model_name"] == "fake-flash-lite"
    assert "GOOGLE_API_KEY" not in os.environ


def test_real_client_factory_is_free_tier_and_retry_free(monkeypatch):
    """Builds the upstream GeminiClient; its constructor sends no request."""
    monkeypatch.delenv("GEMINI_CONTEXT_CACHE_ENABLE", raising=False)
    client = REAL_CLIENT_FACTORY(DUMMY_KEY, "fake-model")
    assert client.vertexai is False
    assert client._context_cache_enabled is False
    assert client._call_with_retry.keywords == {"max_retries": 1}


def test_upstream_request_is_called_without_retry_decorator():
    import symbolizer.ssr_parsing.run_eval_vlm as rev
    assert rev.get_structured_output_parsed.__wrapped__ is not rev.get_structured_output_parsed


# -- grounding with a fake model --------------------------------------------------

def test_live_grounding_records_and_counts(env, tmp_path):
    fake = FakeGemini()
    g, clock = make(env, tmp_path, fake)
    res = g.ground(env.state, env.scenario.instruction, "bw3_stack/initial")
    assert res.mode == "live" and res.vlm_derived and not res.uses_ground_truth
    assert res.vlm_calls == 3 == fake.calls
    assert res.init_atoms == env.atoms() and res.goal_atoms == env.goal_atoms
    assert g.ledger.used_today("fake-flash-lite") == 3
    assert clock.slept and all(0 < s <= 4.5 for s in clock.slept)  # RPM spacing enforced
    rec = json.loads(g.recording_path.read_text(encoding="utf-8"))
    assert rec["source"] == "live_vlm" and rec["model"] == "fake-flash-lite"
    assert [r["stage"] for r in rec["responses"]] == ["objects", "predicates", "goal"]
    assert rec["responses"][0]["usage"]["total_tokens"] == 120
    # the API key never appears in any artefact
    blob = g.recording_path.read_text(encoding="utf-8") + json.dumps(res.trace)
    assert DUMMY_KEY not in blob


def test_recording_replays_without_requests(env, tmp_path):
    g, _ = make(env, tmp_path)
    g.ground(env.state, env.scenario.instruction, "bw3_stack/initial")
    r = ReplayGrounder(env.scenario, env, tmp_path / "w2", replay_file=g.recording_path)
    res = r.ground(env.state, env.scenario.instruction, "bw3_stack/initial")
    assert res.vlm_derived and res.vlm_calls == 0 and r.model_name == "fake-flash-lite"
    assert res.init_atoms == env.atoms()


def test_upstream_globals_and_environment_are_restored(env, tmp_path):
    import symbolizer.ssr_parsing.run_eval_vlm as rev
    import symbolizer.ssr_parsing.ssr_parsing as ssr

    def snapshot():
        return (rev.client, rev.MODEL_TO_USE, rev.MODEL_NAME, ssr.get_structured_output_parsed,
                os.environ.get("REQUESTS_LOG_PATH"), os.environ.get("GEMINI_JSON_PARSE_RETRIES"))
    before = snapshot()
    g, _ = make(env, tmp_path)
    g.ground(env.state, env.scenario.instruction, "bw3_stack/initial")
    assert snapshot() == before
    assert (g.workdir / "upstream_requests.jsonl").exists() is False  # fake bypasses upstream logging


# -- budgets -----------------------------------------------------------------------

def test_per_run_cap_stops_before_sending(env, tmp_path):
    fake = FakeGemini()
    g, _ = make(env, tmp_path, fake, max_calls=2)
    with pytest.raises(VLMBudgetExceeded, match="per-run budget"):
        g.ground(env.state, env.scenario.instruction, "bw3_stack/initial")
    assert fake.calls == 2


def test_daily_cap_is_persistent_across_runs(env, tmp_path):
    fake = FakeGemini()
    g, _ = make(env, tmp_path, fake, daily_limit=4)
    g.ground(env.state, env.scenario.instruction, "bw3_stack/initial")      # 3 requests
    g2, _ = make(env, tmp_path, fake, daily_limit=4)                        # new run, same ledger
    with pytest.raises(VLMBudgetExceeded, match="daily budget"):
        g2.ground(env.state, env.scenario.instruction, "bw3_stack/initial")
    assert fake.calls == 4


def test_failed_request_is_counted_and_not_retried(env, tmp_path):
    fake = FakeGemini(fail=True)
    g, _ = make(env, tmp_path, fake)
    with pytest.raises(LiveGroundingError, match="request failed"):
        g.ground(env.state, env.scenario.instruction, "bw3_stack/initial")
    assert fake.calls == 1 and g.ledger.used_today("fake-flash-lite") == 1


# -- pipeline and CLI -----------------------------------------------------------------

def test_live_pipeline_run_is_logged_as_vlm_benchmark(monkeypatch, tmp_path):
    monkeypatch.setattr(live, "_UPSTREAM_REQUEST", FakeGemini())
    p = Pipeline(RunConfig(grounding_mode="live", results_dir=str(tmp_path / "vlm"), max_vlm_calls=3))
    p.grounder.ledger.min_interval_s = 0.0
    rec = p.run()
    assert rec["goal_achieved"] and rec["result_type"] == "vlm_benchmark"
    assert rec["vlm_calls"] == 3 and rec["vlm_model"] == "fake-flash-lite"
    assert list((tmp_path / "vlm" / "recordings").glob("*.json"))
    assert DUMMY_KEY not in open(rec["log_path"], encoding="utf-8").read()


def test_live_failure_is_logged_not_crashing(monkeypatch, tmp_path):
    monkeypatch.setattr(live, "_UPSTREAM_REQUEST", FakeGemini(fail=True))
    p = Pipeline(RunConfig(grounding_mode="live", results_dir=str(tmp_path), max_vlm_calls=3))
    p.grounder.ledger.min_interval_s = 0.0
    rec = p.run()
    assert not rec["plan_found"] and "grounding failed" in rec["failure_reason"]
    assert rec["vlm_calls"] == 1 and rec["result_type"] == "vlm_benchmark"


def test_cli_requires_explicit_allow_live(tmp_path):
    with pytest.raises(SystemExit) as e:
        cli_main(["--grounding", "live", "--results-dir", str(tmp_path)])
    assert e.value.code == 2


def test_cli_reports_incomplete_env(monkeypatch, tmp_path, capsys):
    bad = tmp_path / "bad.env"
    bad.write_text("MODEL_TO_USE=gemini\n", encoding="utf-8")
    monkeypatch.setattr(live, "DEFAULT_ENV_FILE", bad)
    assert cli_main(["--grounding", "live", "--allow-live", "--results-dir", str(tmp_path)]) == 2
    assert "live mode not ready" in capsys.readouterr().err
