"""Gate A: deterministic local checks for Tier 2 clinical/SP phrases.

Every phrase that enters spec/clinical_sp_dictionary.json, whether seeded by hand or drafted by an LLM,
must return an empty issue list from ``lint_phrase``.
"""
from __future__ import annotations

import re

MIN_LEN = 12
MAX_LEN = 320

GENDER_RE = re.compile(r"\b(he|she|his|her|hers|him|himself|herself|mr|mrs|mdm|ms)\b", re.IGNORECASE)
STEREOTYPE_RE = re.compile(r"\b(always|every turn|in every reply|in every turn|constantly|must always|never speaks)\b",
                           re.IGNORECASE)
PERSON_RE = re.compile(r"\b(?i:you|your|yours|me|my)\b|\bI\b")
STAGE_BRACKET_RE = re.compile(r"\[[^\]]*\]")
STAGE_STAR_RE = re.compile(r"\*[^*]+\*")
ROLE_PREFIX_RE = re.compile(r"^\s*(patient|therapist|sp|assistant|user)\s*:", re.IGNORECASE)
QUOTE_CHARS = "\"'`“”‘’"

# Values that mean "absent / normal / unimpaired". Their phrases must not describe serious impairment.
NEGATIVE_VALUES = {"none", "normal", "rare", "independent", "stable", "full_session", "none_significant",
                   "accurate", "intact", "absent", "no", "false", "first_ever", "ready_or_returned"}
SEVERE_TERMS_RE = re.compile(r"\b(severe|severely|marked|markedly|profound|profoundly|dependent|unable|bed-?bound|"
                             r"bedridden|cannot|can't|totally|completely)\b", re.IGNORECASE)
NEGATED_APHASIA_RE = re.compile(r"\b(no|not|without|rather than|never)\b[^.;:]{0,25}\baphasi", re.IGNORECASE)
APHASIA_RE = re.compile(r"\baphasi", re.IGNORECASE)
NEGATED_DYSARTHRIA_RE = re.compile(r"\b(no|not|without|rather than)\b[^.;:]{0,25}\b(dysarthri|slurr)", re.IGNORECASE)
DYSARTHRIA_RE = re.compile(r"\b(dysarthri|slurr)", re.IGNORECASE)
ACUTE_NOW_RE = re.compile(r"\b(currently|now|today)\b[^.;:]{0,30}\b(bed-?bound|bedridden|in hospital|acute)\b",
                          re.IGNORECASE)


def is_negative_value(value: object) -> bool:
    if not isinstance(value, str):
        return False
    v = value.strip().lower()
    return v in NEGATIVE_VALUES or v.startswith("no_") or v.startswith("none")


def lint_phrase(phrase: object, field_path: str | None = None, raw_value: object = None) -> list[str]:
    """Return a list of human-readable issues; an empty list means the phrase passes Gate A."""
    issues: list[str] = []
    if not isinstance(phrase, str):
        return ["phrase is not a string"]
    if "\n" in phrase or "\r" in phrase:
        issues.append("phrase must be a single line")
    text = phrase.strip()
    if not text:
        return issues + ["phrase is empty"]
    if text != phrase:
        issues.append("phrase has leading or trailing whitespace")
    if len(text) < MIN_LEN or len(text) > MAX_LEN:
        issues.append(f"phrase length {len(text)} outside {MIN_LEN}-{MAX_LEN} characters")
    if text[0] in QUOTE_CHARS or text[-1] in QUOTE_CHARS:
        issues.append("phrase must not be wrapped in quotation marks")
    m = GENDER_RE.search(text)
    if m:
        issues.append(f"gendered pronoun or title '{m.group(0)}' is not allowed (use subjectless, gender-neutral wording)")
    m = PERSON_RE.search(text)
    if m:
        issues.append(f"first/second-person word '{m.group(0)}' is not allowed (phrase must be subjectless)")
    m = STEREOTYPE_RE.search(text)
    if m:
        issues.append(f"per-turn stereotyping word '{m.group(0)}' is not allowed (describe a soft cross-turn tendency)")
    if STAGE_BRACKET_RE.search(text) or STAGE_STAR_RE.search(text):
        issues.append("stage directions in [brackets] or *asterisks* are not allowed")
    if ROLE_PREFIX_RE.search(text):
        issues.append("speaker prefix such as 'Patient:' or 'Therapist:' is not allowed")
    if ACUTE_NOW_RE.search(text):
        issues.append("phrase describes an acute or bed-bound state as current")

    value = raw_value if isinstance(raw_value, str) else None
    path = field_path or ""
    if value is not None and is_negative_value(value):
        m = SEVERE_TERMS_RE.search(text)
        if m:
            issues.append(f"value '{value}' means absent/normal but the phrase contains '{m.group(0)}'")
    if value is not None and "dysarthria" in value.lower():
        if APHASIA_RE.search(text) and not NEGATED_APHASIA_RE.search(text):
            issues.append("dysarthria phrase must not describe aphasia (motor speech, not a language disorder)")
        if not re.search(r"\bintact\b|\bunaffected\b|\bnormal\b", text, re.IGNORECASE):
            issues.append("dysarthria phrase must state that word choice and grammar stay intact in text")
    if path.endswith(".aphasia") and value and not is_negative_value(value):
        if DYSARTHRIA_RE.search(text) and not NEGATED_DYSARTHRIA_RE.search(text):
            issues.append("aphasia phrase must not describe slurred articulation (that is dysarthria)")
    return issues


GENDER_TEXT_RE = re.compile(r"\b(he|she|his|her|hers|him|himself|herself)\b", re.IGNORECASE)


def find_gendered_words(text: str) -> list[str]:
    """Used on whole rendered prompts (names with titles are allowed there, pronouns are not)."""
    return [m.group(0) for m in GENDER_TEXT_RE.finditer(text)]
