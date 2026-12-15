"""Scenario prompt replacement & splicing helpers for clean single-patient translated JSON profiles.

Accepts a clean `<case>.translated.json` profile directly (containing `1_basic_info`..`8_personal_routines_and_style`
and `patient_agenda`) and builds drop-in Markdown replacement blocks aligned with Finalized Scenarios:
- `patient.txt` Section 3 (`# 3 Patient profile` .. before `# 4 Patient rules`), including mandatory
  3.1-3.8 (`3.1`-`3.3` shared background, `3.4`-`3.8` patient only).
- `patient.txt` `[Patient Agenda]` at the end of Section 4 (before `# 5 Session`).
- `therapist.txt` Section 3 (`# 3 Patient profile` .. before `# 4 Therapist rules`), shared 3.1-3.3 only.
"""
from __future__ import annotations

import copy
from functools import lru_cache
from pathlib import Path
import re

from . import agenda, renderer
from .translator import TranslationError, extract_section8_block, load_json

PATIENT_PROFILE_SCHEMA = "psci_patient_profile/1.0"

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
    ("everyday_rhythm", "Everyday rhythm"),
    ("familiar_moment", "A familiar moment"),
    ("habitual_outlook", "Habitual outlook"),
    ("interpersonal_style", "Interpersonal style"),
)


@lru_cache(maxsize=1)
def _default_routing() -> dict:
    return load_json(Path(__file__).resolve().parents[1] / "spec" / "field_routing.json")


def _section38_items(translated: dict) -> list[dict]:
    sec8 = extract_section8_block(translated)
    items: list[dict] = []
    for key, label in _PERSONA_38_FIELDS:
        val = sec8.get(key)
        if isinstance(val, str) and val.strip():
            items.append({"label": label, "text": renderer.sentence(val)})
    return items


def _recorded_interval_item(translated: dict, existing_items: list[dict]) -> dict | None:
    if any(item.get("label") == "Recorded interval since the most recent stroke" for item in existing_items):
        return None
    months = (translated.get("2_stroke_severity_course") or {}).get("time_since_stroke_months")
    if isinstance(months, int) and not isinstance(months, bool) and months >= 0:
        unit = "month" if months == 1 else "months"
        return renderer.bullet("Recorded interval since the most recent stroke", f"{months} {unit}")
    return None


def build_patient_section3_markdown(
    translated: dict,
    section3: dict | None = None,
    *,
    routing: dict | None = None,
) -> str:
    """Render complete `# 3 Patient profile` Markdown block matching Finalized Scenarios `patient.txt`."""
    if section3 is None:
        section3 = renderer.build_section3_json(translated, routing or _default_routing())
    lines = ["# 3 Patient profile", "", PATIENT_SECTION3_INTRO]
    seen_38 = False
    for part in section3["sections"]:
        sid = part["id"]
        if sid == "3.8":
            seen_38 = True
        aud = "background for the role" if sid in renderer.SHARED else "patient only"
        lines.extend(["", f"## {sid} {part['title']} ({aud})", ""])
        items = list(part["items"])
        if sid == "3.2":
            extra = _recorded_interval_item(translated, items)
            if extra is not None:
                items.append(extra)
        lines.extend(renderer.format_item(item) for item in items)
    if not seen_38:
        items_38 = _section38_items(translated)
        if items_38:
            lines.extend(["", "## 3.8 Personal routines, experiences and interaction style (patient only)", ""])
            lines.extend(renderer.format_item(item) for item in items_38)
    return "\n".join(lines).strip()


def build_therapist_section3_markdown(
    translated: dict,
    section3: dict | None = None,
    *,
    routing: dict | None = None,
) -> str:
    """Render complete `# 3 Patient profile` shared 3.1-3.3 Markdown block matching Finalized Scenarios `therapist.txt`."""
    if section3 is None:
        section3 = renderer.build_section3_json(translated, routing or _default_routing())
    lines = ["# 3 Patient profile", "", THERAPIST_SECTION3_INTRO]
    for part in section3["sections"]:
        if part["id"] not in renderer.SHARED:
            continue
        lines.extend(["", f"## {part['id']} {part['title']}", ""])
        lines.extend(renderer.format_item(item) for item in part["items"])
    return "\n".join(lines).strip()


def build_replacement_blocks(
    translated_profile: dict,
    section3: dict | None = None,
    *,
    agenda_items: list[str] | None = None,
    routing: dict | None = None,
    require_section38: bool = True,
) -> dict:
    """Build Finalized Scenarios Markdown replacement blocks directly from a clean translated profile JSON."""
    pid = str(translated_profile.get("id") or "")
    sec3 = section3 if section3 is not None else renderer.build_section3_json(
        translated_profile, routing or _default_routing()
    )
    patient_sec3_md = build_patient_section3_markdown(translated_profile, sec3)
    therapist_sec3_md = build_therapist_section3_markdown(translated_profile, sec3)
    if require_section38:
        sec38 = next((s for s in sec3.get("sections", []) if s.get("id") == "3.8"), None)
        expected_38_labels = [label for _, label in _PERSONA_38_FIELDS]
        actual_38_labels = [
            item.get("label")
            for item in (sec38.get("items", []) if isinstance(sec38, dict) else [])
            if isinstance(item, dict) and str(item.get("text", "")).strip()
        ]
        if not sec38 or actual_38_labels[:4] != expected_38_labels:
            raise TranslationError(f"{pid or 'profile'}: mandatory Section 3.8 items missing in formal export")
        sec38_heading = "## 3.8 Personal routines, experiences and interaction style (patient only)"
        if patient_sec3_md.count(sec38_heading) != 1:
            raise TranslationError(f"{pid or 'profile'}: expected exactly one mandatory Section 3.8 block in patient Section 3")
        if "## 3.8" in therapist_sec3_md:
            raise TranslationError(f"{pid or 'profile'}: private Section 3.8 leaked into therapist Section 3")

    if agenda_items is None:
        pa = translated_profile.get("patient_agenda")
        agenda_items = list(pa["items"]) if (isinstance(pa, dict) and isinstance(pa.get("items"), list)) else []
    agenda_md = agenda.render(agenda_items) if agenda_items else ""

    return {
        "patient_section3_markdown": patient_sec3_md,
        "patient_agenda_markdown": agenda_md,
        "therapist_section3_markdown": therapist_sec3_md,
        "anchors": copy.deepcopy(ANCHORS),
        "hashes": {
            "agenda_sha256": renderer.sha256_text(agenda_md),
            "patient_section3_sha256": renderer.sha256_text(patient_sec3_md),
            "therapist_section3_sha256": renderer.sha256_text(therapist_sec3_md),
        },
    }


def _replace_between_headings(text: str, start_heading: str, before_heading: str, new_block: str, label: str) -> str:
    pattern = re.compile(
        rf"(?ms)^({re.escape(start_heading)}\n).*?(?=^{re.escape(before_heading)}(?:\n|\Z))"
    )
    replaced, count = pattern.subn(lambda _: new_block.strip() + "\n\n", text)
    if count != 1:
        raise ValueError(f"{label}: expected exactly one {start_heading!r} before {before_heading!r}, found {count}")
    return replaced


def splice_scenario_prompts(
    patient_template: str,
    therapist_template: str,
    profile_or_replacement: dict,
    *,
    routing: dict | None = None,
    require_section38: bool = True,
) -> tuple[str, str]:
    """Splice a clean translated patient JSON (or pre-built `replacement` dict) into `patient.txt` & `therapist.txt`."""
    if (
        isinstance(profile_or_replacement, dict)
        and "patient_section3_markdown" in profile_or_replacement
        and "therapist_section3_markdown" in profile_or_replacement
    ):
        replacement = profile_or_replacement
    else:
        replacement = build_replacement_blocks(
            profile_or_replacement, routing=routing, require_section38=require_section38
        )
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
