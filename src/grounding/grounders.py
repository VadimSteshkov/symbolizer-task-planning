"""Grounding back-ends: observation (image / instruction) -> symbols.

Three explicitly labelled modes; only ``live`` makes API calls.

``oracle``
    Ground-truth symbolic observation read from the simulator state, i.e. the
    observation model of the upstream symbolic simulators (``PddlFileSimulator`` /
    ``PDDLGymSimulator`` without noise). Results are marked ``uses_ground_truth=True``
    and must never be reported as VLM results.

``replay``
    Runs the **upstream** SYMBOLIZER grounding functions
    (``ssr_parsing.retrieve_objects / retrieve_predicates / retrieve_goal``) on the
    rendered camera image and the instruction text -- prompt and schema construction,
    few-shot loading, pydantic validation -- but replaces the single network call
    (``get_structured_output_parsed``) by a lookup in a recorded-response file.
    The bundled file for ``bw3_stack`` is HAND-AUTHORED (see its ``provenance``); files
    recorded by ``live`` runs carry ``"source": "live_vlm"``.

``live`` (``src/grounding/live.py``)
    The same upstream functions answered by a real Gemini model on the free tier of the
    Gemini API, with request budgets, no automatic retries and recording of every answer.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from src import upstream
from src.environment.blocksworld import Scenario, literals_to_strs, _name

import symbolizer.ssr_parsing.ssr_parsing as ssr  # noqa: E402  (preloaded by src.upstream)


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

@dataclass
class GroundingResult:
    """Symbols produced by a grounder; the only scene information the planner sees."""

    mode: str
    uses_ground_truth: bool
    provenance: str
    objects: List[Dict[str, str]]        # [{"name": "red", "type": "block"}, ...]
    init_atoms: List[str]                # canonical strings, e.g. "(ontable red)"
    goal_atoms: List[str]
    negated_goal_atoms: List[str] = field(default_factory=list)
    grounding_calls: int = 0             # calls to the grounding back-end
    vlm_calls: int = 0                   # real VLM API requests made for this result
    vlm_derived: bool = False            # symbols came from a real VLM (live or recorded)
    trace: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def object_names(self) -> List[str]:
        return sorted(o["name"] for o in self.objects)


class ReplayMissError(LookupError):
    """No recorded response for the requested (stage, observation_id)."""


class LiveGroundingError(RuntimeError):
    """Live VLM grounding could not produce an answer (setup, budget, request failure)."""


# ---------------------------------------------------------------------------
# Conversions between the upstream JSON format and canonical strings
# ---------------------------------------------------------------------------

def upstream_atom_to_str(d: Dict[str, Any]) -> str:
    """``{"predicate_type": "On", "x": {"name": "a"}, "y": {...}}`` -> ``(on a b)``."""
    args = [d[k]["name"] for k in sorted(d)
            if k not in ("predicate_type", "is_negated") and isinstance(d[k], dict) and "name" in d[k]]
    pred = str(d["predicate_type"]).lower()
    return f"({pred} {' '.join(args).lower()})" if args else f"({pred})"


def str_to_upstream_atom(atom: str) -> Dict[str, Any]:
    """Inverse of :func:`upstream_atom_to_str` (argument keys x, y, z, ...)."""
    parts = atom.strip("()").split()
    d: Dict[str, Any] = {"predicate_type": parts[0].capitalize()}
    for key, arg in zip("xyzuvw", parts[1:]):
        d[key] = {"name": arg}
    return d


def _payload(parsed) -> Dict[str, Any]:
    return parsed.model_dump() if hasattr(parsed, "model_dump") else parsed.dict()


# ---------------------------------------------------------------------------
# Oracle grounder
# ---------------------------------------------------------------------------

class OracleGrounder:
    """Ground truth from the simulator. Labelled; for development and as an upper bound."""

    mode = "oracle"
    uses_ground_truth = True
    provenance = ("ORACLE: symbols copied from the ground-truth simulator state and "
                  "problem goal. No VLM involved.")

    def __init__(self, env):
        self._env = env
        self.calls = 0

    def observe(self, state, observation_id: str = "") -> List[str]:
        self.calls += 1
        return literals_to_strs(state.literals)

    def ground(self, state, instruction: str, observation_id: str) -> GroundingResult:
        objects = [{"name": _name(o), "type": str(getattr(o, "var_type", "block"))}
                   for o in state.objects]
        atoms = self.observe(state, observation_id)
        goal = list(self._env.goal_atoms)
        return GroundingResult(
            mode=self.mode, uses_ground_truth=True, provenance=self.provenance,
            objects=sorted(objects, key=lambda o: o["name"]), init_atoms=atoms, goal_atoms=goal,
            grounding_calls=self.calls, vlm_calls=0,
            trace=[{"stage": "oracle", "observation_id": observation_id,
                    "atoms": atoms, "goal": goal}],
        )


# ---------------------------------------------------------------------------
# Replay grounder (upstream grounding code, recorded responses)
# ---------------------------------------------------------------------------

def _first_dataset_index(dataset: dict, domain_name: str) -> int:
    for i, p in enumerate(dataset["problems"]):
        if p["domain_name"] == domain_name:
            return i
    raise ValueError(f"domain {domain_name!r} not in upstream grounding dataset")


def _summarise_messages(messages) -> Dict[str, Any]:
    """Text of the request without base64 images (for logging prompts)."""
    def text_of(content):
        if isinstance(content, str):
            return content
        out = []
        for part in content or []:
            if isinstance(part, dict) and part.get("type") == "text":
                out.append(part.get("text", ""))
            elif isinstance(part, dict):
                out.append(f"<{part.get('type', 'part')}>")
        return "\n".join(out)
    return {
        "n_messages": len(messages),
        "final_prompt": text_of(messages[-1].get("content")) if messages else "",
    }


class UpstreamGrounderBase:
    """Runs the upstream SYMBOLIZER grounding functions; subclasses decide how the single
    structured-output request (``get_structured_output_parsed``) is answered."""

    mode = "upstream"
    uses_ground_truth = False
    vlm_derived = False          # True if the symbols came from a real VLM (live or recorded)
    _ssr_provider = "replay"     # value of ssr.MODEL_TO_USE inside the patched context

    def _init_common(self, scenario: Scenario, env, workdir: Path, num_examples: int) -> None:
        self.scenario = scenario
        self._env = env  # used ONLY as the camera (render the true state to an image)
        self.workdir = Path(workdir)
        self.num_examples = num_examples
        self.dataset_path = upstream.PDDLGYM_GROUNDING_DATASET
        self.dataset = json.loads(self.dataset_path.read_text(encoding="utf-8"))
        self.problem_id = _first_dataset_index(self.dataset, scenario.grounding_domain_name)
        self.calls = 0           # answered structured-output requests
        self.vlm_calls = 0       # real VLM API requests (only LiveGrounder increments this)
        self.trace: List[Dict[str, Any]] = []
        self._current = ("", "")

    def _respond(self, stage: str, obs_id: str, messages, schema_response):
        """Return ``(payload_dict, extra_trace_fields)`` for one request."""
        raise NotImplementedError

    # -- the single replaced upstream function ------------------------------
    def _structured_output(self, messages, schema_response, top_logprobs=None, number_answers=1):
        stage, obs_id = self._current
        payload, extra = self._respond(stage, obs_id, messages, schema_response)
        parsed = schema_response.model_validate(payload)  # upstream schema validation
        self.calls += 1
        self.trace.append({"stage": stage, "observation_id": obs_id,
                           "request": _summarise_messages(messages),
                           "response": _payload(parsed), **extra})
        return None, parsed

    @contextlib.contextmanager
    def _patched(self):
        saved = (ssr.get_structured_output_parsed, ssr.MODEL_TO_USE, ssr.USE_LOGPROBS)
        ssr.get_structured_output_parsed = self._structured_output
        ssr.MODEL_TO_USE = self._ssr_provider
        ssr.USE_LOGPROBS = False      # no logprobs: unit probabilities (upstream fallback)
        try:
            # dataset paths are relative to the upstream root; upstream debug prints are muted
            with upstream.upstream_cwd(), contextlib.redirect_stdout(io.StringIO()):
                yield
        finally:
            ssr.get_structured_output_parsed, ssr.MODEL_TO_USE, ssr.USE_LOGPROBS = saved

    # -- grounding stages -----------------------------------------------------
    def _ground_image(self, image_path: Path, obs_id: str, problem_id: Optional[int] = None):
        # problem_id selects the dataset entry whose own images are EXCLUDED from the
        # few-shot examples (upstream get_random_examples); default: the scenario's.
        common = dict(domain_name=self.scenario.grounding_domain_name, dataset=self.dataset,
                      num_examples=self.num_examples, dataset_path=str(self.dataset_path),
                      number_answers=1, problem_id=self.problem_id if problem_id is None else problem_id)
        with self._patched():
            self._current = ("objects", obs_id)
            obj_list, _ = ssr.retrieve_objects(image_path=str(image_path), **common)
            self._current = ("predicates", obs_id)
            atom_list, _ = ssr.retrieve_predicates(image_path=str(image_path), objects=obj_list[0], **common)
        self._last_atoms = atom_list[0]
        objects = [{"name": o["name"].lower(), "type": o["type"]} for o in _payload(obj_list[0])["objects"]]
        atoms = sorted(upstream_atom_to_str(a) for a in _payload(atom_list[0])["grounded_predicates"])
        return obj_list[0], objects, atoms

    def _retrieve_goal(self, instruction: str, objects_instance, obs_id: Optional[str] = None,
                       problem_id: Optional[int] = None) -> List[Dict[str, Any]]:
        with self._patched():
            self._current = ("goal", obs_id or f"{self.scenario.id}/instruction")
            goal_list, _ = ssr.retrieve_goal(
                instruction_text=instruction, domain_name=self.scenario.grounding_domain_name,
                objects=objects_instance, dataset=self.dataset, num_examples=self.num_examples,
                dataset_path=str(self.dataset_path), number_answers=1,
                problem_id=self.problem_id if problem_id is None else problem_id)
        if not goal_list:
            raise ReplayMissError("upstream retrieve_goal returned no goal")
        return _payload(goal_list[0])["grounded_predicates"]

    def ground_sample(self, image_path: Path, instruction: str, problem_id: int, obs_id: str) -> Dict[str, Any]:
        """Ground one sample of an upstream dataset exactly like upstream ``process_sample``:
        objects and predicates from the image (no instruction), goal from the instruction,
        few-shot examples drawn from the dataset excluding ``problem_id``.

        Returns the raw upstream payloads ``{"objects": {...}, "atoms": {...}, "goal": {...}}``.
        """
        objects_instance, _, _ = self._ground_image(image_path, obs_id, problem_id)
        atoms_payload = _payload(self._last_atoms)
        goal_preds = self._retrieve_goal(instruction, objects_instance, f"{obs_id}/instruction", problem_id)
        return {"objects": _payload(objects_instance), "atoms": atoms_payload,
                "goal": {"grounded_predicates": goal_preds}}

    def _ground_goal(self, instruction: str, objects_instance) -> tuple[list, list]:
        preds = self._retrieve_goal(instruction, objects_instance)
        pos = sorted(upstream_atom_to_str(g) for g in preds if not g.get("is_negated"))
        neg = sorted(upstream_atom_to_str(g) for g in preds if g.get("is_negated"))
        return pos, neg

    def _image_for(self, state, obs_id: str) -> Path:
        safe = obs_id.replace("/", "_")
        return self._env.save_observation(self.workdir / f"observation_{safe}.png", state)

    def observe(self, state, observation_id: Optional[str] = None) -> List[str]:
        """Ground one camera image (used by in-the-loop search).

        Recorded responses for search states are keyed by an image hash; the bundled
        hand-authored file contains none, so in-the-loop replay raises ReplayMissError.
        """
        img = self._env.render(state)
        obs_id = observation_id or f"{self.scenario.id}/img-{hashlib.sha256(img.tobytes()).hexdigest()[:16]}"
        _, _, atoms = self._ground_image(self._image_for(state, obs_id), obs_id)
        return atoms

    def ground(self, state, instruction: str, observation_id: str) -> GroundingResult:
        image_path = self._image_for(state, observation_id)
        objects_instance, objects, atoms = self._ground_image(image_path, observation_id)
        goal, negated = self._ground_goal(instruction, objects_instance)
        return GroundingResult(
            mode=self.mode, uses_ground_truth=False, provenance=self.provenance,
            objects=sorted(objects, key=lambda o: o["name"]), init_atoms=atoms, goal_atoms=goal,
            negated_goal_atoms=negated, grounding_calls=self.calls, vlm_calls=self.vlm_calls,
            vlm_derived=self.vlm_derived, trace=list(self.trace),
        )


class ReplayGrounder(UpstreamGrounderBase):
    """Upstream grounding functions with recorded responses instead of API calls.

    A replay file is either hand-authored (``"source": "hand_authored"``, the default) or a
    recording of a real VLM run written by ``LiveGrounder`` (``"source": "live_vlm"``).
    Replaying a real recording makes ``vlm_derived=True`` but costs no API call.
    """

    mode = "replay"

    def __init__(self, scenario: Scenario, env, workdir: Path, replay_file: Optional[Path] = None,
                 num_examples: int = 1):
        self._init_common(scenario, env, workdir, num_examples)
        path = Path(replay_file or scenario.replay_file)
        data = json.loads(path.read_text(encoding="utf-8"))
        self.replay_file = path
        self.source = data.get("source", "hand_authored")
        self.vlm_derived = self.source == "live_vlm"
        self.model_name = data.get("model")  # set for recordings of live runs
        self.provenance = f"REPLAY ({path.name}, source={self.source}): {data.get('provenance', 'no provenance given')}"
        self._responses = {(r["stage"], r["observation_id"]): r for r in data["responses"]}

    def _respond(self, stage, obs_id, messages, schema_response):
        key = (stage, obs_id)
        if key not in self._responses:
            raise ReplayMissError(f"no recorded response for stage={stage!r} observation_id={obs_id!r}")
        entry = self._responses[key]
        # measurements recorded during the original live request (not of this replay)
        recorded = {k: entry[k] for k in ("model", "latency_s", "usage") if k in entry}
        return entry["response"], recorded


def make_grounder(mode: str, scenario: Scenario, env, workdir: Path, num_examples: int = 1,
                  replay_file: Optional[Path] = None, **live_kwargs):
    if mode == "oracle":
        return OracleGrounder(env)
    if mode == "replay":
        return ReplayGrounder(scenario, env, workdir, replay_file=replay_file, num_examples=num_examples)
    if mode == "live":
        from src.grounding.live import LiveGrounder
        return LiveGrounder(scenario, env, workdir, num_examples=num_examples, **live_kwargs)
    raise ValueError(f"unknown grounding mode {mode!r} (supported: oracle, replay, live)")
