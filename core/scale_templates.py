"""Tier 1 deterministic clinical scale templates and the time-since-stroke de-duplication rule.

No LLM is involved. The templates spell out what each number means so that small models (8B-9B) do not
misread a past admission score as present disability, or treat a screening total as something the
patient knows.
"""
from __future__ import annotations

MRS_DEFINITIONS = {
    0: "no symptoms at all",
    1: "no significant disability despite some symptoms; able to carry out all usual duties and activities",
    2: "slight disability; unable to carry out all previous activities, but able to look after own affairs without assistance",
    3: "moderate disability; requires some help, but able to walk without assistance",
    4: "moderately severe disability; unable to walk without assistance and unable to attend to own bodily needs without assistance",
    5: "severe disability; bedridden, incontinent and requiring constant nursing care and attention",
}

NIHSS_SEVERITY_WORD = {"mild": "a mild", "moderate": "a moderate", "severe": "a severe"}


def nihss_band(score: int) -> str:
    """Fallback band when nihss_severity is missing (generator bands: 0-4 mild, 5-15 moderate, 16+ severe)."""
    if score <= 4:
        return "mild"
    if score <= 15:
        return "moderate"
    return "severe"


def nihss_at_onset(score: int, severity: str | None = None) -> str:
    if type(score) is not int or not 0 <= score <= 42:
        raise ValueError(f"NIHSS score must be an integer 0-42, got {score!r}")
    sev = severity if severity in NIHSS_SEVERITY_WORD else nihss_band(score)
    return (f"NIHSS {score} at acute stroke onset (hospital admission), {NIHSS_SEVERITY_WORD[sev]} initial neurological "
            f"deficit on the National Institutes of Health Stroke Scale (0-42, higher is worse). This score shows how "
            f"severe the stroke was at onset, not the present level of everyday disability; present function is given "
            f"by the mRS below.")


def mrs_current(score: int) -> str:
    if type(score) is not int or score not in MRS_DEFINITIONS:
        raise ValueError(f"mRS must be an integer 0-5 for a living survivor, got {score!r}")
    return f"mRS {score} on the modified Rankin Scale of current everyday independence (0-6): {MRS_DEFINITIONS[score]}."


def moca_screening(score: int) -> str:
    if type(score) is not int or not 0 <= score <= 30:
        raise ValueError(f"MoCA total must be an integer 0-30, got {score!r}")
    return (f"MoCA {score}/30 (Montreal Cognitive Assessment) from the clinical screening before the programme. "
            f"This is a team record only: the score is not known to or recited by the patient, actual strengths and "
            f"weaknesses follow the domain descriptions above, and item subscores are not inferred from the total.")


def _years_text(years: float) -> str:
    if years < 2:
        rounded = round(years * 2) / 2
        rounded = max(rounded, 1.0)
        return "about a year ago" if rounded == 1.0 else f"about {rounded:g} years ago"
    return f"about {round(years)} years ago"


def time_since_stroke(months: object, years: object) -> str:
    """< 12 months: render months only. >= 12 months: render years only (never '0.17 years ago')."""
    m = months if isinstance(months, (int, float)) and not isinstance(months, bool) else None
    y = years if isinstance(years, (int, float)) and not isinstance(years, bool) else None
    if m is None and y is None:
        return ""
    if m is None:
        m = y * 12
    if m < 12:
        n = int(round(m))
        if n < 1:
            return "less than a month ago"
        return f"{n} month{'s' if n != 1 else ''} ago"
    if y is None:
        y = m / 12
    return _years_text(float(y))


TEMPLATES = {
    "nihss_at_onset": nihss_at_onset,
    "mrs_current": mrs_current,
    "moca_screening": moca_screening,
}
