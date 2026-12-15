"""Per-case narrative completion. Only explicit LLM mode can request remote prose."""
from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path

from .llm_reviewer import LLMError
from .translator import (LEGACY_PERSONA_PATH_MAP, SECTION8_KEY, ProfileTranslator,
                         TranslationError, extract_section8_block, get_path, load_json,
                         normalize_habits_list, set_path)


PATCH_SCHEMA = "acl_sp_manual_6_seeds/1.0"
MODES = ("check", "local", "llm", "draft")
# Match the simulator's two projection modes. These restrictions apply only to
# the personal narratives, not to the clinician's structured scores in section 3.
CODE = re.compile(r"\b[a-zA-Z0-9]+_[a-zA-Z0-9_]+\b|salient bottleneck hints", re.I)
FORBIDDEN = re.compile(
    r"\b(?:NIHSS|mRS|MoCA|SDMT|DASS(?:-21)?|VCI|IADLs?|SMART|3Cs|SUAVE|SLEEPS|AS GOOD AS)\b"
    r"|(?i:\b(?:dementia|infarct|ischaemi[ca]|haemorrhag(?:ic|e)|hemiparesis|ataxia|dysarthria|"
    r"aphasi[ac]|visuospatial|subcortical|lacunar|cortical|parietal|frontotemporal|thalamus|"
    r"posterior circulation|Rankin|Montreal|executive function|care team|SYN-\d+|0\.\d+|"
    r"session\s*\d+|today's session|last week's session|homework|handout)\b)"
)
FIRST_PERSON = re.compile(r"\b(?:I|my|mine|me|myself|we|our|ours|us)\b", re.I)
PLACEHOLDER = re.compile(r"(?:n/?a|none|null|unknown|tbd|not (?:given|specified|provided|applicable)|[-.]+)\.?", re.I)


def slot_paths(routing: dict) -> list[str]:
    paths = [k for k, v in routing["fields"].items() if v["tier"] == "0C"]
    if len(paths) != 13 or len({k.split(".")[-1] for k in paths}) != 13:
        raise TranslationError("Expected thirteen distinct registered narrative slots")
    return paths


def normalize_slot_value(key: str, value):
    if key in (f"{SECTION8_KEY}.everyday_rhythm", "persona_instantiation.daily_routine_and_habits"):
        return normalize_habits_list(value)
    return value


def _remap_patch_dict(patch: dict) -> dict:
    remapped = {}
    for k, v in patch.items():
        canonical = LEGACY_PERSONA_PATH_MAP.get(k, k)
        if canonical in remapped and remapped[canonical] != v:
            raise TranslationError(f"Conflicting patch keys for {canonical}")
        remapped[canonical] = normalize_slot_value(canonical, v)
    return remapped


def missing(value) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def read_patches(path: Path | None, paths: list[str]) -> dict:
    if path is None:
        return {}
    doc = load_json(path)
    if not isinstance(doc, dict) or doc.get("schema", PATCH_SCHEMA) != PATCH_SCHEMA or not isinstance(doc.get("profiles"), list):
        raise TranslationError("Expected a narrative patch document with a profiles list")
    result = {}
    for item in doc["profiles"]:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not item["id"].strip():
            raise TranslationError("Every patch requires a case id")
        pid, patch = item["id"], item.get("patch")
        if pid in result:
            raise TranslationError(f"Duplicate patch id: {pid}")
        if not isinstance(patch, dict):
            raise TranslationError(f"{pid}: only the thirteen narrative keys may be patched")
        mapped_patch = _remap_patch_dict(patch)
        if set(mapped_patch).difference(paths):
            raise TranslationError(f"{pid}: only the thirteen narrative keys may be patched")
        result[pid] = {**item, "patch": mapped_patch}
    return result


def basis_hash(profile: dict, routing: dict) -> str:
    # IDs can recur across sampling batches. Bind exported patches to structured inputs.
    basis = {key: get_path(profile, key) for key, rule in routing["fields"].items() if rule["tier"] != "0C"}
    return hashlib.sha256(json.dumps(basis, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def problems(profile: dict, key: str, text) -> list[str]:
    if missing(text):
        return ["missing"]
    if not isinstance(text, str):
        return ["expected_string"]
    issues = []
    if any(c in text for c in "\r\n\t\x00") or len(text.splitlines()) != 1:
        issues.append("not_single_line")
    if PLACEHOLDER.fullmatch(text.strip()):
        issues.append("placeholder")
    if CODE.search(text) or FORBIDDEN.search(text):
        issues.append("code_or_restricted_term")
    if FIRST_PERSON.search(text):
        issues.append("use_third_person")
    # Narrow high-confidence contradictions only. This is not clinical adjudication.
    if get_path(profile, "1_basic_info.married") is False and re.search(
            r"\b(?:her|his|their) (?:husband|wife|spouse)\b", text, re.I):
        issues.append("spouse_conflict")
    if get_path(profile, "1_basic_info.living_with_helper") is False and re.search(
            r"\b(?:a|the|her|his|their) live[- ]in (?:domestic )?(?:helper|maid)\b", text, re.I):
        issues.append("helper_conflict")
    if get_path(profile, "4_daily_life_func.need_assistance_level") == "dependent_physical" and re.search(
            r"\b(?:he|she) (?:walks|goes out|goes shopping) (?:alone|unaided|independently|on (?:his|her) own)\b",
            text, re.I):
        issues.append("mobility_conflict")
    return issues


def _facts(profile, translator):
    # Only known structured facts can be sent. No name, case ID, existing
    # narratives, source metadata, unknown extensions or bottleneck hints.
    facts = {}
    for key, rule in translator.fields.items():
        value = get_path(profile, key)
        if rule["tier"] == "2":
            values = value if isinstance(value, list) else [value]
            if not all(isinstance(v, str) and translator.store.lookup(key, v) for v in values):
                continue
        elif key == "1_basic_info.sex":
            if value not in ("male", "female"):
                continue
        elif rule["tier"] == "0C" or not isinstance(value, (int, float, bool)):
            continue
        facts[key] = value
    return facts


INSTRUCTIONS = """Complete only the requested fields of ONE fictional Singapore stroke survivor.
Use consistent third-person everyday English. Use one or two short sentences per field on one line.
Respect the recorded living arrangements, help with each task, physical and communication abilities,
memory, fatigue and awareness. Describe daily experiences, without medical labels, scores, schema
codes, names, new diagnoses, specific medicines, unlisted relatives, services or a care team.
Describe prior work and interests separately from present abilities. For the main complaint use
the person's own perspective in third person. A goal is a wish, not an attained skill or a
prescribed solution. Strategies are ordinary routines already used. For Section 3.8 fields when
requested: everyday_rhythm describes ordinary daily rhythm and habits at home; familiar_moment gives
one concrete, everyday recent moment at home illustrating how the person manages or checks things
(never a therapy class event); habitual_outlook describes usual personal outlook and what matters
day to day; interpersonal_style describes everyday conversational and interpersonal manner. Do not
predict treatment success or refer to classes, homework, lesson events, test questions or role-play
instructions. Do not repeat the structured data as a list. Supply concrete nonempty prose, no placeholders."""


def _generate(profile, keys, translator, report, notify):
    reviewer = translator.reviewer
    if translator.llm_mode != "auto" or reviewer is None:
        raise TranslationError("Persona LLM completion needs --llm-mode auto")
    leaves = {k.rsplit(".", 1)[1]: k for k in keys}
    schema = {"type": "object", "properties": {k: {"type": "string"} for k in leaves},
              "required": list(leaves), "additionalProperties": False}
    request = {"facts": _facts(profile, translator), "fields_to_write": list(leaves)}
    client = reviewer.client
    attempts = reviewer.max_repair_rounds + 1
    for attempt in range(1, attempts + 1):
        notify(f"request {attempt}/{attempts} | {reviewer.drafter_model} | {len(keys)} fields")
        start = len(client.usage_records)
        try:
            payload = client.structured(
                model=reviewer.drafter_model, schema_name="persona_fill", schema=schema, temperature=0.7,
                reasoning_effort=reviewer.drafter_reasoning_effort,
                messages=[{"role": "system", "content": INSTRUCTIONS},
                          {"role": "user", "content": json.dumps(request, ensure_ascii=False)}])
        except LLMError as exc:
            # Keep machine-readable status codes, never log the response body.
            if exc.fatal:
                report["rejected_attempts"].append([f"http_{exc.status_code}"])
                raise
            if len(client.usage_records) == start:
                report["issues"].append("persona_client_unavailable")
                return
            if exc.status_code is not None:
                errors = [f"http_{exc.status_code}"]
            elif "timeout" in str(exc).lower():
                errors = ["timeout"]
            else:
                errors = ["model_request_failed"]
        else:
            if not isinstance(payload, dict) or set(payload) != set(leaves):
                errors = ["return_exact_requested_keys"]
            else:
                errors = [f"{leaf}:{err}" for leaf, key in leaves.items()
                          for err in problems(profile, key, payload[leaf])]
                if not errors:
                    for leaf, key in leaves.items():
                        set_path(profile, key, payload[leaf].strip())
                    report["generated"] = list(keys)
                    return
        finally:
            calls = client.usage_records[start:]
            translator.usage_records.extend(calls)
            translator.api_calls += len(calls)
            report["persona_calls"] += len(calls)
        report["rejected_attempts"].append(errors)
        notify("request rejected | " + ", ".join(errors))
        request["fix"] = errors
    report["issues"].append("persona_attempts_exhausted")


def prepare(profile: dict, translator: ProfileTranslator, patch: dict | None) -> tuple[dict, dict]:
    """Apply supplied text first. Never let generated output replace a populated slot."""
    result = copy.deepcopy(profile)
    paths = slot_paths(translator.routing)
    digest = basis_hash(profile, translator.routing)
    report = {"id": profile["id"], "basis_sha256": digest, "missing_before": [], "from_patch": [], "from_local": [],
              "generated": [], "persona_calls": 0, "agenda_calls": 0, "rejected_attempts": [], "issues": []}
    if patch and patch.get("basis_sha256", digest) != digest:
        raise TranslationError(f"{profile['id']}: patch belongs to a different structured profile")
    result[SECTION8_KEY] = extract_section8_block(result)
    result.pop("persona_instantiation", None)
    mapped_patch = _remap_patch_dict(patch["patch"]) if (patch and isinstance(patch.get("patch"), dict)) else None
    for key in paths:
        raw_prev = get_path(result, key)
        previous = normalize_slot_value(key, raw_prev)
        if previous is not raw_prev:
            set_path(result, key, previous)
        if missing(previous):
            report["missing_before"].append(key)
        supplied = mapped_patch.get(key) if (mapped_patch and key in mapped_patch) else None
        if not missing(supplied):
            if missing(previous):
                set_path(result, key, supplied)
                report["from_patch"].append(key)
            elif previous != supplied:
                report["issues"].append(f"{key}:would_overwrite")
        val = get_path(result, key)
        if not missing(val):
            report["issues"].extend(f"{key}:{reason}" for reason in problems(result, key, val))
    return result, report


def complete(profile: dict, translator: ProfileTranslator, report: dict, *, allow_llm: bool, allow_local: bool = False,
             notify=lambda message: None):
    paths = slot_paths(translator.routing)
    blanks = [k for k in paths if missing(get_path(profile, k))]
    if blanks and allow_local:
        from .local_persona import fill_candidates
        candidates = fill_candidates(profile, blanks)
        for key in blanks:
            value = candidates.get(key)
            if not missing(value):
                errors = problems(profile, key, value)
                report["issues"].extend(f"{key}:{reason}" for reason in errors)
                if not errors:
                    set_path(profile, key, value)
                    report["from_local"].append(key)
    elif blanks and allow_llm:
        _generate(profile, blanks, translator, report, notify)
    report["missing_after"] = [k for k in paths if missing(get_path(profile, k))]
    report["issues"].extend(f"{k}:missing" for k in report["missing_after"])


def verify_rendered(profile, translated, section3, routing, audit) -> list[str]:
    """Check the actual Section 3 text and audience before publishing any case."""
    from . import renderer
    issues = []
    sections = {s["id"]: s for s in section3["sections"]}
    if list(sections) != renderer.SECTION_ORDER or len(section3["sections"]) != len(renderer.SECTION_ORDER):
        issues.append("section_order")
    for sid, section in sections.items():
        if section["audience"] != ("shared" if sid in renderer.SHARED else "patient_only"):
            issues.append(f"{sid}:wrong_audience")
        if any(CODE.search(item["text"]) or CODE.search(item["label"]) for item in section["items"]):
            issues.append(f"{sid}:untranslated_code")
    for key in slot_paths(routing):
        value = get_path(profile, key)
        if missing(value):
            continue
        if get_path(translated, key) != value:
            issues.append(f"{key}:changed")
        rule = routing["fields"][key]
        lines = [(sid, item["text"]) for sid, s in sections.items()
                 for item in s["items"] if item["label"] == rule["label"]]
        if lines != [(rule["render"], renderer.sentence(value))]:
            issues.append(f"{key}:not_rendered_once")
        if rule["render"] in renderer.PRIVATE and any(
                item["text"] == renderer.sentence(value) for sid in renderer.SHARED
                for item in sections.get(sid, {}).get("items", [])):
            issues.append(f"{key}:private_text_shared")
    for row in audit["fields"]:
        if row["tier"] == "2" and (row["flags"] or row["render"] == "omitted_empty"):
            issues.append(f"{row['path']}:unresolved_term")
    return issues
