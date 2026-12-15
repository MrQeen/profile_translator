"""OpenAI / OpenRouter client and the automatic Drafter -> Gate A (linter) -> Verifier repair loop.

Only standard-library modules are required. PyYAML is used for the evidence bank when installed;
otherwise a small line-based reader extracts each parameter's field, kind and notes.

The terminology reviewer only sends field definitions and examples. The optional persona
writer uses this client with selected synthetic facts. Never log credentials or error bodies.
"""
from __future__ import annotations

import copy
import json
import os
import re
from decimal import Decimal
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .linter import lint_phrase

DEFAULT_OPENAI_CONFIG = {
    "base_url": "https://api.openai.com/v1/chat/completions",
    "api_key_env": "OPENAI_API_KEY",
    "drafter_model": "gpt-4o",
    "verifier_model": "gpt-4o",
    "drafter_temperature": 0.7,
    "verifier_temperature": 0,
    "max_repair_rounds": 2,
    "timeout_seconds": 60,
}

# --------------------------------------------------------------------------- configuration / secrets


def read_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return values
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        if key.startswith("export "):
            key = key[7:].strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
            val = val[1:-1]
        values[key] = val
    return values


def find_api_key(env_files: list[Path], var: str = "OPENROUTER_API_KEY") -> str | None:
    """Environment variable first, then the .env files in order (.env, profile_translator/.env, patient_simulator/.env)."""
    key = os.environ.get(var, "").strip()
    if key:
        return key
    for p in env_files:
        key = read_env_file(p).get(var, "").strip()
        if key:
            return key
    return None


def has_configured_var(env_files: list[Path], var: str) -> bool:
    """Check whether `var` is genuinely populated in os.environ or any configured .env file."""
    if os.environ.get(var, "").strip():
        return True
    return any(bool(read_env_file(p).get(var, "").strip()) for p in env_files)


def is_openrouter_url(base_url: str) -> bool:
    return "openrouter.ai" in str(base_url or "").casefold()


def to_openai_strict_schema(schema: dict) -> dict:
    """Normalize a JSON Schema object for OpenAI Structured Outputs (`strict: True`).

    Ensures every object node specifies `additionalProperties: False` and lists all property
    keys in `required`, while converting array `minItems`/`maxItems` constraints (which OpenAI's
    strict schema validator rejects with HTTP 400) into human-readable descriptions.
    """
    out = copy.deepcopy(schema)

    def _visit(node: object) -> None:
        if not isinstance(node, dict):
            return
        ntype = node.get("type")
        if ntype == "object" or "properties" in node:
            props = node.get("properties")
            if isinstance(props, dict):
                node["additionalProperties"] = False
                node["required"] = list(props.keys())
                for child in props.values():
                    _visit(child)
        if ntype == "array":
            min_items = node.pop("minItems", None)
            max_items = node.pop("maxItems", None)
            notes = []
            if min_items is not None:
                notes.append(f"at least {min_items}")
            if max_items is not None:
                notes.append(f"at most {max_items}")
            if notes:
                hint = f"Array with {' and '.join(notes)} items."
                existing = str(node.get("description") or "").strip()
                node["description"] = f"{existing} {hint}".strip() if existing else hint
            if "items" in node:
                _visit(node["items"])
        for key in ("anyOf", "oneOf", "allOf"):
            if isinstance(node.get(key), list):
                for item in node[key]:
                    _visit(item)

    _visit(out)
    return out


def validate_openai_strict_schema(schema: dict) -> list[str]:
    """Return any violations of OpenAI strict Structured Outputs JSON Schema rules."""
    issues: list[str] = []

    def _check(node: object, path: str) -> None:
        if not isinstance(node, dict):
            issues.append(f"{path}: schema node must be a dict")
            return
        ntype = node.get("type")
        if ntype == "object" or "properties" in node:
            props = node.get("properties")
            if not isinstance(props, dict):
                issues.append(f"{path}: object schema missing 'properties' dict")
                return
            if node.get("additionalProperties") is not False:
                issues.append(f"{path}: object schema must set additionalProperties=False")
            req = node.get("required")
            if not isinstance(req, list) or set(req) != set(props.keys()) or len(req) != len(props):
                issues.append(f"{path}: 'required' must list every key in 'properties'")
            for k, child in props.items():
                _check(child, f"{path}.properties.{k}")
        elif ntype == "array":
            for bad in ("minItems", "maxItems", "uniqueItems"):
                if bad in node:
                    issues.append(f"{path}: '{bad}' is not supported by OpenAI strict schemas")
            if "items" not in node:
                issues.append(f"{path}: array schema missing 'items'")
            else:
                _check(node["items"], f"{path}.items")

    _check(schema, "$")
    return issues


class LLMError(RuntimeError):
    """Transport or protocol failure with a safe, actionable HTTP classification."""

    _STOP = {
        401: "Invalid or disabled API key. Check the configured credential.",
        402: "Insufficient credit. Check the account balance and key limit.",
        404: "No matching endpoint. Check model ID, routing and required parameters.",
    }

    def __init__(self, message: str = "OpenRouter request failed", *, status_code: int | None = None,
                 provider_name: str = "OpenRouter"):
        self.status_code = status_code
        self.fatal = status_code in self._STOP
        if status_code is not None:
            message = f"{provider_name} HTTP {status_code}: {self._STOP.get(status_code, 'Request failed.')}"
        super().__init__(message)


def _response_error(error: object, provider_name: str = "OpenRouter") -> LLMError:
    # Providers may return an error object in an otherwise successful HTTP response.
    code = error.get("code") if isinstance(error, dict) else None
    status = int(code) if re.fullmatch(r"[1-5][0-9]{2}", str(code)) else None
    return LLMError(f"{provider_name} returned a provider error", status_code=status, provider_name=provider_name)


def urllib_transport(url: str, headers: dict, payload: dict, timeout: float) -> dict:
    provider_name = "OpenRouter" if is_openrouter_url(url) else "OpenAI"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        e.close()
        raise LLMError(status_code=e.code, provider_name=provider_name) from None
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise LLMError(f"{provider_name} request failed: {type(e).__name__}", provider_name=provider_name) from None


Transport = Callable[[str, dict, dict, float], dict]
REASONING_EFFORTS = frozenset({"none", "minimal", "low", "medium", "high", "xhigh", "max"})


def normalize_reasoning_effort(effort: str | None) -> str | None:
    if effort is None:
        return None
    if not isinstance(effort, str):
        raise ValueError(f"reasoning_effort must be a string or None, got {type(effort).__name__}")
    val = effort.strip().lower()
    if not val:
        return None
    if val not in REASONING_EFFORTS:
        raise ValueError(f"unsupported reasoning_effort {effort!r}; expected one of {sorted(REASONING_EFFORTS)}")
    return val


class OpenRouterClient:
    def __init__(self, api_key: str | None, *, base_url: str = "https://openrouter.ai/api/v1/chat/completions",
                 transport: Transport | None = None, timeout: float = 60.0, app_title: str = "profile_translator",
                 provider: str | None = None):
        self._key = api_key
        self.base_url = base_url
        self.provider = (provider or ("openrouter" if is_openrouter_url(base_url) else "openai")).lower()
        self.is_openrouter = self.provider == "openrouter"
        self.provider_label = "OpenRouter" if self.is_openrouter else "OpenAI"
        self.transport = transport or urllib_transport
        self.timeout = timeout
        self.app_title = app_title
        self.calls = 0
        self.usage_records: list[dict] = []

    def __repr__(self) -> str:  # never show the key
        return f"OpenRouterClient(provider={self.provider!r}, base_url={self.base_url!r}, calls={self.calls})"

    def structured(self, *, model: str, messages: list[dict], schema_name: str, schema: dict,
                   temperature: float, reasoning_effort: str | None = None) -> dict:
        if not self._key:
            if self.is_openrouter:
                raise LLMError("OPENROUTER_API_KEY is not set (environment, .env, profile_translator/.env or patient_simulator/.env)")
            raise LLMError("OPENAI_API_KEY is not set (set OPENAI_API_KEY in environment or .env; OPENROUTER_API_KEY is also supported)",
                           provider_name=self.provider_label)
        effort = normalize_reasoning_effort(reasoning_effort)
        if self.is_openrouter:
            if model.partition(":")[0].casefold() == "minimax/minimax-m4":
                # M4 offers JSON object mode. Supply the contract in-band and validate locally.
                response_format = {"type": "json_object"}
                contract = {"instruction": "Return only a JSON object matching schema. Use the exact required keys. "
                                           "Do not return a schema, wrapper or Markdown.",
                            "name": schema_name, "schema": schema}
                messages = [*messages, {"role": "user", "content": json.dumps(contract, ensure_ascii=False)}]
            else:
                response_format = {"type": "json_schema",
                                   "json_schema": {"name": schema_name, "strict": True, "schema": schema}}
            payload = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "response_format": response_format,
                "provider": {"require_parameters": True},
            }
            if effort is not None:
                payload["reasoning"] = {"effort": effort}
            headers = {"Authorization": f"Bearer {self._key}", "Content-Type": "application/json",
                       "X-Title": self.app_title}
        else:
            strict_schema = to_openai_strict_schema(schema)
            response_format = {"type": "json_schema",
                               "json_schema": {"name": schema_name, "strict": True, "schema": strict_schema}}
            payload = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "response_format": response_format,
            }
            headers = {"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"}
        self.calls += 1
        record = {"model": model, "step": {"sp_phrase_draft": "drafter", "sp_phrase_review": "verifier"}.get(schema_name, schema_name), "prompt_tokens": None, "completion_tokens": None,
                  "cost_usd": None, "ok": False}
        self.usage_records.append(record)
        try:
            resp = self.transport(self.base_url, headers, payload, self.timeout)
        except LLMError:
            raise
        except urllib.error.HTTPError as e:
            e.close()
            raise LLMError(status_code=e.code, provider_name=self.provider_label) from None
        except Exception as e:  # noqa: BLE001 - mock or network transports
            raise LLMError(f"transport failure: {type(e).__name__}", provider_name=self.provider_label) from None
        usage = resp.get("usage") if isinstance(resp, dict) else None
        if isinstance(usage, dict):
            # OpenRouter returns cost in USD credits; OpenAI returns prompt_tokens and completion_tokens.
            record["prompt_tokens"] = usage.get("prompt_tokens")
            record["completion_tokens"] = usage.get("completion_tokens")
            cost = usage.get("cost")
            record["cost_usd"] = cost if isinstance(cost, (int, float)) and not isinstance(cost, bool) else None
        if isinstance(resp, dict) and resp.get("error"):
            raise _response_error(resp["error"], self.provider_label)
        try:
            choice = resp["choices"][0]
            if choice.get("error"):
                raise _response_error(choice["error"], self.provider_label)
            content = choice["message"]["content"]
            if isinstance(content, list):
                content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
            parsed = json.loads(content)
        except (AttributeError, KeyError, IndexError, TypeError, json.JSONDecodeError):
            raise LLMError(f"unexpected response from model {model} (no JSON content)",
                           provider_name=self.provider_label) from None
        if not isinstance(parsed, dict):
            raise LLMError(f"unexpected response from model {model} (expected a JSON object)",
                           provider_name=self.provider_label)
        record["ok"] = True
        return parsed


LLMClient = OpenRouterClient


def summarize_usage(records: list[dict]) -> dict:
    """Totals over OpenRouter calls. A call whose cost was not reported is not counted as zero."""
    records = list(records)
    costs = [r["cost_usd"] for r in records if r.get("cost_usd") is not None]
    out = {
        "api_calls": len(records),
        "cost_usd": float(sum(Decimal(str(c)) for c in costs)) if costs else (0.0 if not records else None),
        "cost_reported_calls": len(costs),
        "prompt_tokens": sum(r["prompt_tokens"] for r in records if isinstance(r.get("prompt_tokens"), int)),
        "completion_tokens": sum(r["completion_tokens"] for r in records if isinstance(r.get("completion_tokens"), int)),
    }
    by_model: dict[str, list] = {}
    for r in records:
        by_model.setdefault(f"{r.get('step')}:{r.get('model')}", []).append(r)
    if records:
        out["by_step_and_model"] = {k: summarize_usage_flat(v) for k, v in sorted(by_model.items())}
    return out


def summarize_usage_flat(records: list[dict]) -> dict:
    costs = [r["cost_usd"] for r in records if r.get("cost_usd") is not None]
    return {"api_calls": len(records),
            "cost_usd": float(sum(Decimal(str(c)) for c in costs)) if costs else None,
            "cost_reported_calls": len(costs)}


def format_cost_line(summary: dict, label: str = "profile_translator", provider_label: str = "OpenRouter") -> str:
    calls = summary["api_calls"]
    cost = summary["cost_usd"]
    if cost is None:
        money = f"N/A ({provider_label} reported no cost)"
    else:
        money = f"${cost:.6f} USD"
        if summary["cost_reported_calls"] < calls:
            money += f" (subtotal: cost reported for {summary['cost_reported_calls']}/{calls} calls)"
    return (f"[{label}] Total {provider_label} cost: {money} | {calls} API call(s), "
            f"{summary.get('prompt_tokens', 0):,} prompt + {summary.get('completion_tokens', 0):,} completion tokens")


# --------------------------------------------------------------------------- evidence bank definitions


def _load_yaml_params(path: Path) -> dict:
    p = Path(path)
    if not p.is_file():
        return {}
    try:
        import yaml  # type: ignore
    except ImportError:
        return _fallback_params(p)
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except OSError:
        return {}
    return data.get("parameters") or {}


def _fallback_params(path: Path) -> dict:
    """Pure standard-library reader: parameters.<id>.field / kind and every note text (single or folded lines)."""
    params: dict[str, dict] = {}
    p = Path(path)
    if not p.is_file():
        return params
    try:
        lines = p.read_text(encoding="utf-8").splitlines()
    except OSError:
        return params
    in_params = False
    current = None
    note_indent = None
    for raw in lines:
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        line = raw.strip()
        if indent == 0:
            in_params = line.startswith("parameters:")
            current = None
            continue
        if not in_params:
            continue
        if indent == 2 and line.endswith(":"):
            current = {"notes": []}
            params[line[:-1]] = current
            note_indent = None
            continue
        if current is None:
            continue
        if note_indent is not None and indent > note_indent and not re.match(r"^[A-Za-z_]+:", line):
            current["notes"][-1] += " " + line.strip("'\"")
            continue
        note_indent = None
        if indent == 4 and line.startswith("field:"):
            current["field"] = line.split(":", 1)[1].strip()
        elif indent == 4 and line.startswith("kind:"):
            current["kind"] = line.split(":", 1)[1].strip()
        elif line.startswith("note:") or line.startswith("- note:"):
            current["notes"].append(line.split("note:", 1)[1].strip().strip("'\""))
            note_indent = indent
    return params


def _collect_notes(node, out: list[str]):
    if isinstance(node, dict):
        for k, v in node.items():
            if k in ("note", "description", "definition") and isinstance(v, str):
                out.append(v.strip())
            elif isinstance(v, (dict, list)):
                _collect_notes(v, out)
    elif isinstance(node, list):
        for v in node:
            _collect_notes(v, out)


class EvidenceBank:
    def __init__(self, path: Path | None):
        self.path = Path(path) if path else None
        self._params = None

    @property
    def params(self) -> dict:
        if self._params is None:
            self._params = {}
            if self.path and self.path.is_file():
                self._params = _load_yaml_params(self.path)
        return self._params

    def definition(self, field_path: str, max_chars: int = 1500) -> dict:
        kinds, notes, ids = [], [], []
        for pid, spec in self.params.items():
            if not isinstance(spec, dict):
                continue
            fld = str(spec.get("field", ""))
            if fld and (field_path == fld or field_path.startswith(fld + ".")):
                ids.append(pid)
                if spec.get("kind"):
                    kinds.append(str(spec["kind"]))
                if "notes" in spec:
                    notes.extend(spec["notes"])
                else:
                    _collect_notes(spec, notes)
        text = " | ".join(dict.fromkeys(n for n in notes if n))
        return {"evidence_ids": ids, "kind": ", ".join(dict.fromkeys(kinds)) or "unknown",
                "note": text[:max_chars] or "No evidence_bank.yaml definition was found for this field."}


# --------------------------------------------------------------------------- drafter / verifier

DRAFT_SCHEMA = {
    "type": "object",
    "properties": {"phrase": {"type": "string"}},
    "required": ["phrase"],
    "additionalProperties": False,
}
VERIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["pass", "revise"]},
        "issues": {"type": "array", "items": {"type": "string"}},
        "revised_phrase": {"type": "string"},
    },
    "required": ["verdict", "issues", "revised_phrase"],
    "additionalProperties": False,
}

STYLE_RULES = """Write ONE line (12-320 characters) that a standardized-patient language model of any size (including 8B-9B models) can act on.
- Subjectless and gender-neutral: no he/she/his/her/him, no Mr/Mrs/Mdm/Ms, no I/you, no name.
- Start with a plain clinical label, then a colon, then what it means in everyday behaviour.
- Expand every abbreviation in plain words; no bare jargon.
- Describe soft tendencies across the conversation (sometimes, occasionally, often), never per-turn rules (no "always", "every turn", "constantly").
- Keep a comprehension need separate from an outward action (needing slower speech is not the same as asking for repetition each time).
- Dysarthria is slurred articulation only; aphasia is a language disorder. Never mix them. Acute status is not current status.
- Add no biography, medicines, causes, events or numbers that are not in the definition.
- No quotation marks, no [brackets], no *asterisks*, no 'Patient:' or 'Therapist:' prefixes."""

VERIFY_CRITERIA = """Review the candidate phrase against five criteria:
1. Clinical fidelity to the field definition (no acute/chronic confusion, no dysarthria/aphasia confusion, absent/normal values do not imply impairment).
2. Understandable to an 8B-9B model: no bare abbreviations or jargon.
3. No invented biography, medicine names, causes or events.
4. Soft cross-turn tendency: does not turn a comprehension need into an action performed in every reply.
5. Format: single line, subjectless, gender-neutral, no quotes, brackets, asterisks or speaker prefixes.
Return verdict "pass" only if all five hold. Otherwise return "revise", list the issues, and give a corrected phrase in revised_phrase that meets all five. When the verdict is "pass", copy the candidate into revised_phrase."""


@dataclass
class ReviewResult:
    ok: bool
    phrase: str | None
    trace: list = field(default_factory=list)
    api_calls: int = 0
    usage: list = field(default_factory=list)


class SelfReviewer:
    """Drafter (Pass 1) -> Gate A linter -> Verifier (Pass 2, temperature 0), with up to max_repair_rounds repairs."""

    def __init__(self, client: OpenRouterClient, evidence: EvidenceBank, *, drafter_model: str, verifier_model: str,
                 max_repair_rounds: int = 2, drafter_temperature: float = 0.2,
                 drafter_reasoning_effort: str | None = None, verifier_reasoning_effort: str | None = None):
        self.client = client
        self.evidence = evidence
        self.drafter_model = drafter_model
        self.verifier_model = verifier_model
        self.max_repair_rounds = max_repair_rounds
        self.drafter_temperature = drafter_temperature
        self.drafter_reasoning_effort = normalize_reasoning_effort(drafter_reasoning_effort)
        self.verifier_reasoning_effort = normalize_reasoning_effort(verifier_reasoning_effort)

    # ---- prompts
    def _draft(self, path: str, value: str, definition: dict, examples: list[dict],
               previous: str | None, feedback: list[str]) -> str:
        user = {
            "field_path": path,
            "raw_value": value,
            "upstream_definition": definition,
            "style_examples_from_dictionary": examples,
        }
        if previous is not None:
            user["previous_candidate"] = previous
            user["problems_to_fix"] = feedback
        messages = [
            {"role": "system", "content": "You translate coded fields of a synthetic post-stroke patient profile into "
                                          "explicit clinical and standardized-patient behaviour phrases.\n" + STYLE_RULES},
            {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
        ]
        out = self.client.structured(model=self.drafter_model, messages=messages, schema_name="sp_phrase_draft",
                                     schema=DRAFT_SCHEMA, temperature=self.drafter_temperature,
                                     reasoning_effort=self.drafter_reasoning_effort)
        phrase = out.get("phrase") if set(out) == {"phrase"} else None
        return phrase.strip() if isinstance(phrase, str) else ""

    def _verify(self, path: str, value: str, definition: dict, candidate: str) -> dict:
        user = {"field_path": path, "raw_value": value, "upstream_definition": definition, "candidate_phrase": candidate}
        messages = [
            {"role": "system", "content": "You are an independent clinical reviewer of standardized-patient prompt "
                                          "phrases for post-stroke cognitive impairment.\n" + VERIFY_CRITERIA + "\n" + STYLE_RULES},
            {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
        ]
        out = self.client.structured(model=self.verifier_model, messages=messages, schema_name="sp_phrase_review",
                                     schema=VERIFY_SCHEMA, temperature=0,
                                     reasoning_effort=self.verifier_reasoning_effort)
        if (set(out) != set(VERIFY_SCHEMA["required"]) or not isinstance(out["issues"], list)
                or not all(isinstance(item, str) for item in out["issues"])
                or not isinstance(out["revised_phrase"], str)):
            raise LLMError("verifier returned an invalid object")
        verdict = out.get("verdict")
        if verdict not in ("pass", "revise"):
            raise LLMError("verifier returned an invalid verdict")
        issues = [str(i) for i in (out.get("issues") or [])][:10]
        revised = out.get("revised_phrase")
        return {"verdict": verdict, "issues": issues, "revised_phrase": revised.strip() if isinstance(revised, str) else ""}

    # ---- loop
    def resolve(self, path: str, value: str, examples: list[dict]) -> ReviewResult:
        start_calls = self.client.calls
        start_records = len(self.client.usage_records)
        definition = self.evidence.definition(path)
        trace: list[dict] = []
        try:
            candidate = self._draft(path, value, definition, examples, None, [])
            trace.append({"step": "draft", "model": self.drafter_model, "candidate": candidate})
            for attempt in range(self.max_repair_rounds + 1):
                last = attempt == self.max_repair_rounds
                issues = lint_phrase(candidate, path, value)
                trace.append({"step": "gate_a", "round": attempt, "pass": not issues, "issues": issues})
                if issues:
                    if last:
                        break
                    candidate = self._draft(path, value, definition, examples, candidate, issues)
                    trace.append({"step": "repair_draft", "round": attempt + 1, "model": self.drafter_model,
                                  "candidate": candidate})
                    continue
                review = self._verify(path, value, definition, candidate)
                trace.append({"step": "verifier", "round": attempt, "model": self.verifier_model, **review})
                if review["verdict"] == "pass":
                    return ReviewResult(True, candidate, trace, self.client.calls - start_calls,
                                        self.client.usage_records[start_records:])
                if last:
                    break
                revised = review["revised_phrase"]
                if revised and revised != candidate:
                    candidate = revised  # re-linted and re-verified in the next round
                    trace.append({"step": "adopt_verifier_revision", "round": attempt + 1, "candidate": candidate})
                else:
                    candidate = self._draft(path, value, definition, examples, candidate, review["issues"])
                    trace.append({"step": "repair_draft", "round": attempt + 1, "model": self.drafter_model,
                                  "candidate": candidate})
        except LLMError as e:
            if e.fatal:
                raise
            trace.append({"step": "error", "message": str(e)})
        return ReviewResult(False, None, trace, self.client.calls - start_calls, self.client.usage_records[start_records:])
