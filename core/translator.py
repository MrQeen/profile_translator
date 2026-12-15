"""Four-tier field router for clinical case content. Translation diagnostics stay in memory.

Tier 0A literal passthrough (native type) | Tier 0B control/dual-unit passthrough | Tier 0C free text and
personal slots | Tier 1 deterministic scale templates | Tier 2 dictionary (+ automatic LLM self-review for
values the dictionary does not hold yet). Fields that field_routing.json does not list are handled by the
unknown-field defaults: numbers, booleans, nulls and natural-language strings pass through; snake_case enum
codes go to Tier 2.
"""
from __future__ import annotations

import ast
import copy
import datetime as _dt
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

from . import scale_templates
from .linter import lint_phrase
from .llm_reviewer import summarize_usage

VERSION = "0.1.0"
SECTION_KEYS = ("1_basic_info", "2_stroke_severity_course", "3_cognition", "4_daily_life_func",
                "5_emotion_associated", "6_communication", "7_self_perception")
SECTION8_KEY = "8_personal_routines_and_style"
SECTION8_FIELD_MAP = (
    ("everyday_rhythm", "daily_routine_and_habits", "Everyday rhythm"),
    ("familiar_moment", "anchor_episode", "A familiar moment"),
    ("habitual_outlook", "habitual_mindset", "Habitual outlook"),
    ("interpersonal_style", "interpersonal_style", "Interpersonal style"),
)
SECTION8_KEYS = tuple(k for k, _, _ in SECTION8_FIELD_MAP)
LEGACY_PERSONA_PATH_MAP = {
    f"persona_instantiation.{old}": f"{SECTION8_KEY}.{new}" for new, old, _ in SECTION8_FIELD_MAP
}
SELF_PERCEPTION_TRANSLATED_ORDER = (
    "awareness",
    "own_words_main_complaint",
    "biggest_worry",
    "rehab_goal",
    "strategies_in_use",
)

PERSONA_CONTENT = ("daily_routine_and_habits", "anchor_episode", "habitual_mindset", "interpersonal_style")
_ANNOTATIONS = frozenset({
    "provenance", "generation", "validation", "expert_review_required", "review_required",
    "clinical_review_required", "expert_review_status", "review_status", "review_trace", "review_traces",
    "source", "sources", "source_file", "source_fields", "source_block", "source_id", "source_ids",
    "source_sha256", "source_profile_id", "source_ref", "source_refs", "source_path", "source_note",
    "source_description", "generation_source", "generated_by", "evidence", "tiers", "tier",
    "generator", "generator_version", "evidence_id", "evidence_ids", "evidence_tier", "evidence_tiers",
    "evidence_source", "evidence_sources", "evidence_bank_version", "matched_exemplar_ids",
    "dictionary_version", "routing_version", "translator_version", "evidence_note", "consistency_check",
})


def _clinical_content(node):
    if isinstance(node, dict):
        return {k: _clinical_content(v) for k, v in node.items() if k.casefold() not in _ANNOTATIONS}
    if isinstance(node, list):
        return [_clinical_content(v) for v in node]
    return node


def normalize_habits_list(value):
    """Join a legacy list[str] daily_routine_and_habits value into one single-line string without losing prose."""
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        parts = []
        for item in value:
            cleaned = item.strip()
            if cleaned:
                parts.append(cleaned if cleaned[-1] in ".!?" else cleaned + ".")
        return " ".join(parts)
    return value


def _infer_axis_token(raw_val, allowed: tuple[str, ...], prefix_map: tuple[tuple[str, str], ...]) -> str | None:
    if isinstance(raw_val, str):
        stripped = raw_val.strip()
        if stripped in allowed:
            return stripped
        low = stripped.lower()
        for prefix, canonical in prefix_map:
            if low.startswith(prefix):
                return canonical
    return None


def enrich_stratum(profile: dict) -> dict:
    """Ensure `stratum` always carries explicit Axis A (stroke_severity), Axis B (cognitive_status), phase, and cell."""
    raw_stratum = profile.get("stratum") if isinstance(profile.get("stratum"), dict) else {}
    s2 = profile.get("2_stroke_severity_course") if isinstance(profile.get("2_stroke_severity_course"), dict) else {}
    c3 = profile.get("3_cognition") if isinstance(profile.get("3_cognition"), dict) else {}

    sev = raw_stratum.get("stroke_severity")
    if sev not in ("mild", "moderate", "severe"):
        sev = _infer_axis_token(
            s2.get("nihss_severity"),
            ("mild", "moderate", "severe"),
            (("mild", "mild"), ("moderate", "moderate"), ("severe", "severe")),
        )

    vci = raw_stratum.get("cognitive_status")
    if vci not in ("mild_vci", "major_vci"):
        vci = _infer_axis_token(
            c3.get("overall_vci"),
            ("mild_vci", "major_vci"),
            (("mild", "mild_vci"), ("major", "major_vci")),
        )

    phase = raw_stratum.get("phase")
    if phase not in ("subacute", "chronic"):
        phase = _infer_axis_token(
            s2.get("phase"),
            ("subacute", "chronic"),
            (("subacute", "subacute"), ("chronic", "chronic")),
        )

    orig_cell = str(raw_stratum.get("cell") or "").strip()
    orig_locks = (
        [str(x) for x in raw_stratum.get("locks", []) if isinstance(x, str) and x.strip()]
        if isinstance(raw_stratum.get("locks"), list)
        else []
    )
    derived_cell = f"{sev}_stroke_{vci}_{phase}" if (sev and vci and phase) else ""
    if orig_cell in ("", "natural", "query", "unconstrained") and derived_cell:
        cell = derived_cell
    else:
        cell = orig_cell or derived_cell or "unclassified"

    sampling_mode = raw_stratum.get("sampling_mode")
    if not isinstance(sampling_mode, str) or not sampling_mode.strip():
        if orig_cell in ("natural", "query"):
            sampling_mode = orig_cell
        elif not orig_locks:
            sampling_mode = "natural"
        else:
            sampling_mode = None

    out: dict = {"cell": cell}
    if sev:
        out["stroke_severity"] = sev
    if vci:
        out["cognitive_status"] = vci
    if phase:
        out["phase"] = phase
    if sampling_mode:
        out["sampling_mode"] = sampling_mode
    out["locks"] = orig_locks
    return out


def extract_section8_block(profile: dict) -> dict:
    """Build clean `8_personal_routines_and_style` from Block 8 and/or legacy `persona_instantiation`."""
    sec8 = profile.get(SECTION8_KEY) if isinstance(profile.get(SECTION8_KEY), dict) else {}
    pi = profile.get("persona_instantiation") if isinstance(profile.get("persona_instantiation"), dict) else {}
    out: dict = {}
    for new_key, old_key, _ in SECTION8_FIELD_MAP:
        val = sec8.get(new_key)
        if val is None or (isinstance(val, str) and not val.strip()) or val == []:
            if old_key in pi and pi.get(old_key) not in (None, "", []):
                val = pi.get(old_key)
        val = _clinical_content(val)
        if new_key == "everyday_rhythm":
            val = normalize_habits_list(val)
        out[new_key] = "" if val is None else val
    for extra_k, extra_v in sec8.items():
        if extra_k not in out and extra_k.casefold() not in _ANNOTATIONS:
            out[extra_k] = _clinical_content(extra_v)
    return out


def _clean_self_perception_for_translated(block7: dict) -> dict:
    """Drop Stage-1 `salient_bottleneck_hints` and keep canonical key order on `7_self_perception`."""
    out: dict = {}
    for key in SELF_PERCEPTION_TRANSLATED_ORDER:
        if key in block7:
            out[key] = copy.deepcopy(block7[key])
    for key, val in block7.items():
        if key != "salient_bottleneck_hints" and key not in out:
            out[key] = copy.deepcopy(val)
    return out


def case_content(profile: dict, *, strip_hints: bool = False, include_agenda: bool = True) -> dict:
    """Project raw or translated profiles onto the clean case schema (`1_basic_info`..`8_personal_routines_and_style`)."""
    out: dict = {}
    if "id" in profile:
        out["id"] = _clinical_content(profile["id"])
    if "stratum" in profile or any(isinstance(profile.get(k), dict) for k in ("2_stroke_severity_course", "3_cognition")):
        if "stratum" in profile:
            out["stratum"] = enrich_stratum(profile)
    for block in SECTION_KEYS:
        if block in profile:
            cleaned_block = _clinical_content(profile[block])
            if block == "7_self_perception" and strip_hints and isinstance(cleaned_block, dict):
                cleaned_block = _clean_self_perception_for_translated(cleaned_block)
            out[block] = cleaned_block
    out[SECTION8_KEY] = extract_section8_block(profile)
    if include_agenda and isinstance(profile.get("patient_agenda"), dict):
        pa = profile["patient_agenda"]
        if isinstance(pa.get("items"), list):
            out["patient_agenda"] = {
                "guidance": str(pa.get("guidance") or ""),
                "items": [str(x) for x in pa["items"]],
            }
    return out


def billing_totals(usage: dict) -> dict:
    return {k: usage[k] for k in ("api_calls", "cost_usd", "cost_reported_calls", "prompt_tokens", "completion_tokens")}


class TranslationError(ValueError):
    pass


class UnresolvedValueError(TranslationError):
    pass


def load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump_json_bytes(obj) -> bytes:
    return (json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def humanize_key(key: str) -> str:
    text = key.replace("_", " ").strip()
    return text[:1].upper() + text[1:] if text else key


def humanize_value(value: str) -> str:
    return value.replace("_", " ")


# --------------------------------------------------------------------------- dictionary store


class DictionaryStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.data = load_json(self.path)
        self.data.setdefault("entries", {})
        self.data.setdefault("sentinels", {})
        self.writes = 0

    @property
    def version(self) -> str:
        return str(self.data.get("dictionary_version", "unknown"))

    def sentinels(self, path: str) -> list:
        return list(self.data["sentinels"].get(path, []))

    def lookup(self, path: str, value: str) -> dict | None:
        return (self.data["entries"].get(path) or {}).get(value)

    def examples(self, path: str, limit: int = 4) -> list[dict]:
        same = [{"field_path": path, "raw_value": v, "phrase": e["phrase"]}
                for v, e in (self.data["entries"].get(path) or {}).items()]
        if len(same) >= limit:
            return same[:limit]
        block = path.split(".", 1)[0]
        for p, vals in self.data["entries"].items():
            if p == path or not p.startswith(block + "."):
                continue
            for v, e in vals.items():
                same.append({"field_path": p, "raw_value": v, "phrase": e["phrase"]})
                if len(same) >= limit:
                    return same
        return same

    def add_entry(self, path: str, value: str, entry: dict) -> None:
        """Re-read, merge and atomically replace the dictionary file (os.replace)."""
        current = load_json(self.path) if self.path.exists() else self.data
        current.setdefault("entries", {}).setdefault(path, {})[value] = entry
        atomic_write_bytes(self.path, dump_json_bytes(current))
        self.data = current
        self.writes += 1


# --------------------------------------------------------------------------- generator vocabulary (for coverage tests)


def load_generator_vocabulary(workspace: Path) -> dict[str, set]:
    """Read FIELD_VALUES from dag_sampler.py and the residual-sign constants from validators.py without importing
    the generator (so PyYAML is not needed). When paired with the public demo generator (demo_profiles.py, without
    dag_sampler.py), extract all Tier 2 values produced by demo_profiles plus the shipped clinical dictionary."""
    ws = Path(workspace)
    engine = ws / "synthetic_profile_generator" / "engine"
    if (engine / "validators.py").is_file() and (engine / "dag_sampler.py").is_file():
        ns: dict = {"frozenset": frozenset, "set": set}
        for name in ("validators.py", "dag_sampler.py"):
            tree = ast.parse((engine / name).read_text(encoding="utf-8"))
            for node in tree.body:
                ok = False
                if isinstance(node, (ast.Assign, ast.AnnAssign)):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    ok = all(isinstance(t, ast.Name) and t.id.isupper() for t in targets)
                elif isinstance(node, ast.For):
                    ok = isinstance(node.target, ast.Name) and node.target.id.startswith("_")
                if not ok:
                    continue
                try:
                    exec(compile(ast.Module(body=[node], type_ignores=[]), name, "exec"), {"__builtins__": {}}, ns)
                except Exception:  # noqa: BLE001 - constants depending on other code are skipped
                    continue
        vocab = {k: set(v) for k, v in ns["FIELD_VALUES"].items()}
        signs = set(ns.get("ANY_FOCAL_SIGNS", set())) | {"none_significant"}
        vocab["2_stroke_severity_course.residual_physical_signs"] = signs
        return vocab

    spec_dir = Path(__file__).resolve().parents[1] / "spec"
    routing = load_json(spec_dir / "field_routing.json")
    dictionary = load_json(spec_dir / "clinical_sp_dictionary.json")
    vocab = {
        path: set((dictionary.get("entries", {}).get(path) or {}).keys())
        | set(dictionary.get("sentinels", {}).get(path, []))
        for path, rule in routing["fields"].items()
        if rule.get("tier") == "2"
    }
    demo_file = engine / "demo_profiles.py"
    if demo_file.is_file():
        import importlib.util
        spec = importlib.util.spec_from_file_location("_spg_demo_profiles", demo_file)
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            for prof in mod.generate_profiles(64, 42):
                for block in SECTION_KEYS:
                    for path, val in iter_leaves(prof.get(block, {}), block):
                        if routing["fields"].get(path, {}).get("tier") == "2":
                            items = val if isinstance(val, list) else [val]
                            vocab.setdefault(path, set()).update(v for v in items if isinstance(v, str))
    return vocab


# --------------------------------------------------------------------------- translator


def iter_leaves(node, prefix: str):
    """Yield (path, value) for every leaf; dicts are traversed, lists are leaves."""
    if isinstance(node, dict):
        for k, v in node.items():
            p = f"{prefix}.{k}" if prefix else k
            if isinstance(v, dict):
                yield from iter_leaves(v, p)
            else:
                yield p, v
    else:
        yield prefix, node


def set_path(root: dict, path: str, value) -> None:
    keys = path.split(".")
    node = root
    for k in keys[:-1]:
        if not isinstance(node.get(k), dict):
            node[k] = {}
        node = node[k]
    node[keys[-1]] = value


def get_path(root: dict, path: str, default=None):
    node = root
    for k in path.split("."):
        if not isinstance(node, dict) or k not in node:
            return default
        node = node[k]
    return node


class ProfileTranslator:
    def __init__(self, routing: dict, store: DictionaryStore, *, llm_mode: str = "off", reviewer=None,
                 drafter_model: str = "", verifier_model: str = "", allow_unresolved: bool = False,
                 provider: str | None = None):
        if llm_mode not in ("auto", "off"):
            raise ValueError("llm_mode must be 'auto' or 'off'")
        self.routing = routing
        self.fields = routing["fields"]
        self.forward = routing.get("forward_compatible_fields", {})
        self.enum_re = re.compile(routing["unknown_field_defaults"]["enum_code_regex"])
        self.store = store
        self.llm_mode = llm_mode
        self.reviewer = reviewer
        self.drafter_model = drafter_model
        self.verifier_model = verifier_model
        self.allow_unresolved = allow_unresolved
        if provider:
            self.provider = provider
        elif llm_mode == "auto" and reviewer is not None:
            self.provider = getattr(reviewer.client, "provider", "openrouter")
        else:
            self.provider = "offline"
        self.api_calls = 0
        self.usage_records: list[dict] = []

    # ---- routing
    def route(self, path: str, value) -> dict:
        if path in self.fields:
            return {**self.fields[path], "registered": True}
        if path in self.forward:
            return {**self.forward[path], "registered": True}
        block = path.split(".", 1)[0]
        render = self.routing["sections"].get(block, {}).get("render", "hidden")
        label = humanize_key(path.rsplit(".", 1)[-1])
        if isinstance(value, str) and value and self.enum_re.fullmatch(value):
            return {"tier": "2", "label": label, "render": render, "registered": False, "auto": "tier2_auto"}
        if isinstance(value, list) and value and all(isinstance(v, str) and self.enum_re.fullmatch(v) for v in value):
            return {"tier": "2", "label": label, "render": render, "registered": False, "auto": "tier2_auto",
                    "json_type": "list"}
        return {"tier": "0C" if isinstance(value, str) else "0A", "label": label, "render": render,
                "registered": False, "auto": "auto_passthrough"}

    # ---- tier 2
    def _resolve_enum(self, path: str, value: str, record: dict) -> str:
        if value in self.store.sentinels(path):
            record["sources"].append("sentinel_kept")
            return value
        entry = self.store.lookup(path, value)
        if entry is not None:
            record["sources"].append(f"dictionary:{entry.get('status', 'unknown')}")
            return entry["phrase"]
        if self.llm_mode == "auto" and self.reviewer is not None:
            # Fatal errors escape resolve() before it returns a ReviewResult. Retain
            # any chargeable attempts, including a draft preceding a failed review.
            usage = self.reviewer.client.usage_records
            start = len(usage)
            try:
                result = self.reviewer.resolve(path, value, self.store.examples(path))
            finally:
                calls = usage[start:]
                self.api_calls += len(calls)
                record["api_calls"] += len(calls)
                self.usage_records.extend(calls)
                record.setdefault("usage", []).extend(calls)
            record.setdefault("review_traces", []).append({"value": value, "ok": result.ok, "trace": result.trace})
            if result.ok:
                source_tag = f"{self.provider}_self_review" if self.provider in ("openai", "openrouter") else "openrouter_self_review"
                entry = {
                    "phrase": result.phrase,
                    "status": "auto_verified",
                    "source": source_tag,
                    "drafter_model": self.drafter_model,
                    "verifier_model": self.verifier_model,
                    "created_at_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
                    "review_trace": result.trace,
                }
                self.store.add_entry(path, value, entry)
                record["sources"].append("llm:auto_verified_new_entry")
                return result.phrase
            record["sources"].append("fallback:auto_review_failed")
            record["flags"].append(f"auto review failed for '{value}'; neutral fallback phrase used and not cached")
            return self._fallback_phrase(path, value)
        if self.allow_unresolved:
            record["sources"].append("fallback:unresolved_offline")
            record["flags"].append(f"value '{value}' not in dictionary (llm-mode off); neutral fallback phrase used")
            return self._fallback_phrase(path, value)
        raise UnresolvedValueError(f"{path} = {value!r} is not in clinical_sp_dictionary.json; run with --llm-mode auto "
                                   f"or add a reviewed entry")

    def _fallback_phrase(self, path: str, value: str) -> str:
        label = humanize_key(path.rsplit(".", 1)[-1])
        phrase = f"{label} recorded as {humanize_value(value)}."
        return phrase if not lint_phrase(phrase) else f"Recorded value: {humanize_value(value)}."

    # ---- main
    def translate(self, profile: dict, *, diagnostics: bool = False, source_name: str = "",
                  source_sha256: str = "") -> tuple[dict, dict]:
        """Return the case and billing totals. Field diagnostics are an explicit, in-memory debugging option."""
        if not isinstance(profile, dict) or not all(k in profile for k in SECTION_KEYS):
            raise TranslationError("input is not a single synthetic profile (missing one of the seven blocks)")
        profile = case_content(profile)
        out = copy.deepcopy(profile)
        records = []
        calls_before = self.api_calls
        usage_before = len(self.usage_records)
        for top, val in profile.items():
            if diagnostics and top not in SECTION_KEYS and top != SECTION8_KEY:
                registered = top in self.routing["metadata_passthrough"] or top == "patient_agenda"
                records.append({"path": top, "tier": "meta", "route": "metadata_passthrough" if registered else
                                "auto_passthrough", "registered": registered, "render": "hidden",
                                "raw_type": type(val).__name__, "sources": ["deepcopy"], "api_calls": 0, "flags": []})
        for block in (*SECTION_KEYS, SECTION8_KEY):
            for path, raw in iter_leaves(profile[block], block):
                route = self.route(path, raw)
                rec = {"path": path, "tier": route["tier"], "route": route.get("auto", "registered"),
                       "registered": route["registered"], "render": route["render"], "label": route["label"],
                       "raw_value": raw, "raw_type": type(raw).__name__, "sources": [], "api_calls": 0, "flags": []}
                tier = route["tier"]
                if tier in ("0A", "0B", "0C"):
                    new = copy.deepcopy(raw)
                    rec["sources"].append("passthrough")
                    exp = route.get("json_type")
                    if route["registered"] and exp and raw is not None and type(raw).__name__ != exp and not (
                            exp == "float" and isinstance(raw, int) and not isinstance(raw, bool)):
                        rec["flags"].append(f"type {type(raw).__name__} differs from routing json_type {exp}")
                    if tier == "0C" and raw in ("", None):
                        rec["render"] = "omitted_empty"
                elif tier == "1":
                    tmpl = scale_templates.TEMPLATES[route["template"]]
                    if route["template"] == "nihss_at_onset":
                        new = tmpl(raw, get_path(profile, "2_stroke_severity_course.nihss_severity"))
                    else:
                        new = tmpl(raw)
                    rec["sources"].append(f"scale_template:{route['template']}")
                else:  # tier 2
                    if raw in ("", None):
                        new = raw
                        rec["sources"].append("empty_passthrough")
                        rec["render"] = "omitted_empty"
                    elif isinstance(raw, list):
                        new = [self._resolve_enum(path, v, rec) if isinstance(v, str) else copy.deepcopy(v) for v in raw]
                    elif isinstance(raw, str):
                        new = self._resolve_enum(path, raw, rec)
                        if new == raw and "sentinel_kept" in rec["sources"]:
                            rec["render"] = "omitted_sentinel"
                    else:
                        new = copy.deepcopy(raw)
                        rec["sources"].append("non_string_passthrough")
                rec["translated_value"] = new
                set_path(out, path, new)
                if diagnostics:
                    records.append(rec)
        if isinstance(out.get("7_self_perception"), dict):
            out["7_self_perception"] = _clean_self_perception_for_translated(out["7_self_perception"])
        usage = summarize_usage(self.usage_records[usage_before:])
        if not diagnostics:
            return out, billing_totals(usage)
        tiers = {}
        for r in records:
            tiers[r["tier"]] = tiers.get(r["tier"], 0) + 1
        audit = {
            "translator_version": VERSION,
            "profile_id": profile.get("id"),
            "source_file": source_name,
            "source_sha256": source_sha256,
            "dictionary_version": self.store.version,
            "routing_version": self.routing.get("routing_version"),
            "llm_mode": self.llm_mode,
            "api_calls": self.api_calls - calls_before,
            "usage": usage,
            "counts_by_tier": dict(sorted(tiers.items())),
            "clinical_leaf_count": sum(1 for r in records if r["tier"] != "meta" and not r["path"].startswith(SECTION8_KEY + ".")),
            "narrative_leaf_count": sum(1 for r in records if r["tier"] == "0C"),
            "unregistered_fields": [r["path"] for r in records if not r["registered"]],
            "flags": [f"{r['path']}: {f}" for r in records for f in r["flags"]],
            "fields": records,
        }
        return out, audit


    def usage_summary(self, start_call=0) -> dict:
        return summarize_usage(self.usage_records[start_call:])


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
