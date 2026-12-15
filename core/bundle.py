"""Consolidated single-JSON profile bundle (`psci_profile_bundle/1.0`) for direct scenario splicing.

Builds drop-in Markdown replacement blocks aligned with Finalized Scenarios:
- `patient.txt` Section 3 (`# 3 Patient profile` .. before `# 4 Patient rules`), including 3.1-3.7
  and optional 3.8 when `persona_instantiation` routines/anchors are present.
- `patient.txt` `[Patient Agenda]` at the end of Section 4 (before `# 5 Session`).
- `therapist.txt` Section 3 (`# 3 Patient profile` .. before `# 4 Therapist rules`), shared 3.1-3.3 only.
"""
from __future__ import annotations

import copy
import datetime as _dt
import re

from . import agenda, persona, renderer
from .translator import VERSION, dump_json_bytes, sha256_bytes

BUNDLE_SCHEMA = "psci_profile_bundle/1.0"

PATIENT_SECTION3_INTRO = (
    "Use this full record to portray the person. The assessment language and scores are private preparation "
    "for you as the actor. They are not things the person has been told. General descriptions of a condition "
    "describe possibilities. Let the specific findings, preserved abilities and personal account govern your "
    "portrayal. The therapist has only basic identifiers and a short clinical record."
)

THERAPIST_SECTION3_INTRO = (
    "Clinical information available to the therapist. Use it privately to adapt communication and physical "
    "support. Only the participant can describe their current experience, priorities and arrangements. "
    "Do not assume they know scores or medical labels."
)

ANCHORS = {
    "patient_section3": {
        "start_heading": "# 3 Patient profile",
        "before_heading": "# 4 Patient rules",
    },
    "patient_agenda": {
        "start_heading": "[Patient Agenda]",
        "before_heading": "# 5 Session",
    },
    "therapist_section3": {
        "start_heading": "# 3 Patient profile",
        "before_heading": "# 4 Therapist rules",
    },
}

_PERSONA_38_FIELDS = (
    ("daily_routine_and_habits", "Everyday rhythm"),
    ("anchor_episode", "A familiar moment"),
    ("habitual_mindset", "Habitual outlook"),
    ("interpersonal_style", "Interpersonal style"),
)


def _section38_items(translated: dict) -> list[dict]:
    pi = translated.get("persona_instantiation")
    if not isinstance(pi, dict):
        return []
    items: list[dict] = []
    for key, label in _PERSONA_38_FIELDS:
        val = pi.get(key)
        if isinstance(val, list):
            parts = [renderer.sentence(v) for v in val if isinstance(v, str) and v.strip()]
            text = " ".join(parts).strip()
        elif isinstance(val, str) and val.strip():
            text = renderer.sentence(val)
        else:
            text = ""
        if text:
            items.append({"label": label, "text": text})
    return items


def _recorded_interval_item(translated: dict, existing_items: list[dict]) -> dict | None:
    if any(item.get("label") == "Recorded interval since the most recent stroke" for item in existing_items):
        return None
    months = (translated.get("2_stroke_severity_course") or {}).get("time_since_stroke_months")
    if isinstance(months, int) and not isinstance(months, bool) and months >= 0:
        unit = "month" if months == 1 else "months"
        return renderer.bullet("Recorded interval since the most recent stroke", f"{months} {unit}")
    return None


def build_patient_section3_markdown(translated: dict, section3: dict) -> str:
    """Render complete `# 3 Patient profile` Markdown block matching Finalized Scenarios `patient.txt`."""
    lines = ["# 3 Patient profile", "", PATIENT_SECTION3_INTRO]
    for part in section3["sections"]:
        sid = part["id"]
        aud = "background for the role" if sid in renderer.SHARED else "patient only"
        lines.extend(["", f"## {sid} {part['title']} ({aud})", ""])
        items = list(part["items"])
        if sid == "3.2":
            extra = _recorded_interval_item(translated, items)
            if extra is not None:
                items.append(extra)
        lines.extend(renderer.format_item(item) for item in items)
    items_38 = _section38_items(translated)
    if items_38:
        lines.extend(["", "## 3.8 Personal routines, experiences and interaction style (patient only)", ""])
        lines.extend(renderer.format_item(item) for item in items_38)
    return "\n".join(lines).strip()


def build_therapist_section3_markdown(translated: dict, section3: dict) -> str:
    """Render complete `# 3 Patient profile` shared 3.1-3.3 Markdown block matching Finalized Scenarios `therapist.txt`."""
    lines = ["# 3 Patient profile", "", THERAPIST_SECTION3_INTRO]
    for part in section3["sections"]:
        if part["id"] not in renderer.SHARED:
            continue
        lines.extend(["", f"## {part['id']} {part['title']}", ""])
        lines.extend(renderer.format_item(item) for item in part["items"])
    return "\n".join(lines).strip()


def build_case_bundle_entry(
    *,
    raw_profile: dict,
    completed_profile: dict,
    translated_profile: dict,
    section3: dict,
    persona_patch: dict,
    agenda_items: list[str],
    agenda_source: str,
    completeness_case: dict,
) -> dict:
    """Assemble the complete single-case record for `psci_profile_bundle/1.0`."""
    pid = str(translated_profile.get("id") or raw_profile.get("id") or "")
    case_key = renderer.instance_id_for(pid, "{case}") if pid else "case"
    patient_sec3_md = build_patient_section3_markdown(translated_profile, section3)
    therapist_sec3_md = build_therapist_section3_markdown(translated_profile, section3)
    agenda_md = agenda.render(agenda_items) if agenda_items else ""

    agenda_sha = renderer.sha256_text(agenda_md)
    patient_sec3_sha = renderer.sha256_text(patient_sec3_md)
    therapist_sec3_sha = renderer.sha256_text(therapist_sec3_md)
    agenda_basis = agenda.basis_hash(completed_profile)
    raw_sha = sha256_bytes(dump_json_bytes(raw_profile))
    translated_sha = sha256_bytes(dump_json_bytes(translated_profile))
    sec3_json_sha = sha256_bytes(dump_json_bytes(section3))

    replacement = {
        "patient_section3_markdown": patient_sec3_md,
        "patient_agenda_markdown": agenda_md,
        "therapist_section3_markdown": therapist_sec3_md,
        "anchors": copy.deepcopy(ANCHORS),
        "hashes": {
            "agenda_sha256": agenda_sha,
            "patient_section3_sha256": patient_sec3_sha,
            "therapist_section3_sha256": therapist_sec3_sha,
        },
    }
    patient_agenda_obj = {
        "schema": agenda.SCHEMA,
        "audience": "patient_only",
        "source": agenda_source,
        "guidance": agenda.GUIDANCE,
        "items": list(agenda_items),
        "count": len(agenda_items),
        "basis_sha256": agenda_basis,
        "agenda_sha256": agenda_sha,
    }
    persona_patch_obj = {
        "schema": persona.PATCH_SCHEMA,
        "id": pid,
        "basis_sha256": persona_patch["basis_sha256"],
        "patch": dict(persona_patch["patch"]),
    }
    hashes = {
        "agenda_sha256": agenda_sha,
        "patient_section3_sha256": patient_sec3_sha,
        "therapist_section3_sha256": therapist_sec3_sha,
        "persona_basis_sha256": persona_patch["basis_sha256"],
        "agenda_basis_sha256": agenda_basis,
        "raw_profile_sha256": raw_sha,
        "translated_profile_sha256": translated_sha,
        "section3_json_sha256": sec3_json_sha,
    }
    return {
        "profile_id": pid,
        "case_key": case_key,
        "replacement": replacement,
        "patient_agenda": patient_agenda_obj,
        "persona_patch": persona_patch_obj,
        "section3": section3,
        "translated_profile": translated_profile,
        "raw_profile": raw_profile,
        "hashes": hashes,
        "completeness": completeness_case,
    }


def build_bundle(
    case_entries: list[dict],
    *,
    completeness: dict,
    usage: dict,
    provider: str = "offline",
) -> dict:
    """Create the top-level `psci_profile_bundle/1.0` JSON document.

    Always exposes `cases` for uniform batch iteration, and when `len(case_entries) == 1`
    also hoists `profile_id`, `case_key`, `replacement`, `patient_agenda`, `persona_patch`,
    `section3`, `translated_profile`, `raw_profile`, and `hashes` to the top level so
    single-profile consumers can read `bundle["replacement"]` directly.
    """
    doc: dict = {
        "schema": BUNDLE_SCHEMA,
        "translator_version": VERSION,
        "created_at_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "provider": provider,
        "profile_count": len(case_entries),
        "single_profile": len(case_entries) == 1,
    }
    if len(case_entries) == 1:
        c0 = case_entries[0]
        for key in (
            "profile_id",
            "case_key",
            "replacement",
            "patient_agenda",
            "persona_patch",
            "section3",
            "translated_profile",
            "raw_profile",
            "hashes",
        ):
            doc[key] = c0[key]
    doc["completeness"] = completeness
    doc["usage"] = usage
    doc["cases"] = case_entries
    return doc


def _replace_between_headings(text: str, start_heading: str, before_heading: str, new_block: str, label: str) -> str:
    pattern = re.compile(
        rf"(?ms)^({re.escape(start_heading)}\n).*?(?=^{re.escape(before_heading)}(?:\n|\Z))"
    )
    replaced, count = pattern.subn(lambda _: new_block.strip() + "\n\n", text)
    if count != 1:
        raise ValueError(f"{label}: expected exactly one {start_heading!r} before {before_heading!r}, found {count}")
    return replaced


def splice_scenario_prompts(patient_template: str, therapist_template: str, replacement: dict) -> tuple[str, str]:
    """Splice a bundle's `replacement` blocks into a Finalized Scenario `patient.txt` & `therapist.txt` pair."""
    anchors = replacement.get("anchors") or ANCHORS
    p_sec3_anc = anchors["patient_section3"]
    p_ag_anc = anchors["patient_agenda"]
    t_sec3_anc = anchors["therapist_section3"]

    p_txt = patient_template.replace("\r\n", "\n").replace("\r", "\n")
    t_txt = therapist_template.replace("\r\n", "\n").replace("\r", "\n")

    # 1. Replace `# 3 Patient profile` in patient.txt
    p_txt = _replace_between_headings(
        p_txt,
        p_sec3_anc["start_heading"],
        p_sec3_anc["before_heading"],
        replacement["patient_section3_markdown"],
        "patient.txt section 3",
    )

    # 2. Replace or omit `[Patient Agenda]` at the end of Section 4 (before `# 5 Session`) in patient.txt
    m4_start = re.search(rf"(?m)^{re.escape(p_sec3_anc['before_heading'])}\n", p_txt)
    m5_start = re.search(rf"(?m)^{re.escape(p_ag_anc['before_heading'])}(?:\n|\Z)", p_txt)
    if not m4_start or not m5_start or m4_start.start() >= m5_start.start():
        raise ValueError("patient.txt: missing '# 4 Patient rules' before '# 5 Session'")

    sec4_body = p_txt[m4_start.start():m5_start.start()]
    ag_match = re.search(rf"(?m)^{re.escape(p_ag_anc['start_heading'])}(?:\n|\Z)", sec4_body)
    sec4_without_agenda = sec4_body[:ag_match.start()].rstrip() if ag_match else sec4_body.rstrip()
    agenda_md = (replacement.get("patient_agenda_markdown") or "").strip()
    if agenda_md:
        new_sec4 = sec4_without_agenda + "\n\n" + agenda_md + "\n\n"
    else:
        new_sec4 = sec4_without_agenda + "\n\n"
    p_txt = p_txt[:m4_start.start()] + new_sec4 + p_txt[m5_start.start():]

    # 3. Replace `# 3 Patient profile` in therapist.txt
    t_txt = _replace_between_headings(
        t_txt,
        t_sec3_anc["start_heading"],
        t_sec3_anc["before_heading"],
        replacement["therapist_section3_markdown"],
        "therapist.txt section 3",
    )

    return p_txt.rstrip("\n") + "\n", t_txt.rstrip("\n") + "\n"


def compute_finalized_manifest_hashes(patient_txt: str, therapist_txt: str) -> dict:
    """Compute SHA-256 fields matching `Finalized Scenarios/manifest.json`."""
    p = patient_txt.replace("\r\n", "\n").replace("\r", "\n")
    t = therapist_txt.replace("\r\n", "\n").replace("\r", "\n")
    m4 = p[p.index("# 4 Patient rules"):p.index("# 5 Session")].strip()
    if "[Patient Agenda]" in p:
        ag = p[p.index("[Patient Agenda]"):p.index("# 5 Session")].strip()
        rules_body = m4.split("[General rules]", 1)[1].split("[Patient Agenda]", 1)[0].strip() if "[General rules]" in m4 else ""
    else:
        ag = ""
        rules_body = m4.split("[General rules]", 1)[1].strip() if "[General rules]" in m4 else ""
    t_m4 = t[t.index("# 4 Therapist rules"):t.index("# 5 Session")] if ("# 4 Therapist rules" in t and "# 5 Session" in t) else ""
    t_rules = (t_m4.split("[General rules]", 1)[1].strip() + "\n") if "[General rules]" in t_m4 else ""
    out = {
        "patient_sha256": renderer.sha256_text(p),
        "patient_module4_sha256": renderer.sha256_text(m4),
        "agenda_sha256": renderer.sha256_text(ag),
        "therapist_sha256": renderer.sha256_text(t),
    }
    if rules_body:
        out["patient_rules_sha256"] = renderer.sha256_text(rules_body)
    if t_rules:
        out["therapist_rules_sha256"] = renderer.sha256_text(t_rules)
    return out
