"""Adapt the sibling generator's offline Stage 2 template to the thirteen narrative fields."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re
import sys

from .translator import (LEGACY_PERSONA_PATH_MAP, SECTION8_KEY, TranslationError,
                         extract_section8_block, get_path)

WORKSPACE = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def _backend():
    # Use the full workspace Stage 2 template engine when available; otherwise fall back to stdlib templates.
    if str(WORKSPACE) not in sys.path:
        sys.path.insert(0, str(WORKSPACE))
    try:
        from synthetic_profile_generator.engine.persona_instantiator import (
            ExemplarBank, instantiate_profile, validate_persona_consistency,
        )
        bank = ExemplarBank(WORKSPACE / "synthetic_profile_generator/persona_exemplars.yaml")
        return bank, instantiate_profile, validate_persona_consistency
    except (ImportError, OSError):
        return None


def _stdlib_fallback_candidates(profile: dict, missing_paths: list[str]) -> dict[str, str]:
    """Deterministic, pure-stdlib third-person narrative fallback for the public demo generator."""
    b1 = profile.get("1_basic_info", {})
    s2 = profile.get("2_stroke_severity_course", {})
    c3 = profile.get("3_cognition", {})
    d4 = profile.get("4_daily_life_func", {})
    e5 = profile.get("5_emotion_associated", {})
    m6 = profile.get("6_communication", {})
    p7 = profile.get("7_self_perception", {})

    female = b1.get("sex") == "female"
    Subj, subj = ("She", "she") if female else ("He", "he")
    Poss, poss = ("Her", "her") if female else ("His", "his")
    refl = "herself" if female else "himself"
    age = b1.get("age") or 65
    retired = d4.get("rtw_readiness") == "retired" or (isinstance(age, (int, float)) and age >= 66)

    if retired:
        work = f"Before retiring, {subj} worked in a local neighbourhood office and enjoyed quiet morning walks and radio music."
    else:
        work = f"Before this illness, {subj} worked in administrative coordination and looked after everyday household errands."

    signs = s2.get("residual_physical_signs") or []
    sign_parts = []
    if "right_hemiparesis" in signs:
        sign_parts.append(f"reduced strength on {poss} right side")
    if "left_hemiparesis" in signs:
        sign_parts.append(f"reduced strength on {poss} left side")
    if "ataxia_or_imbalance" in signs:
        sign_parts.append("unsteady balance when turning or walking on uneven paths")
    if "visual_field_loss" in signs:
        sign_parts.append("missing items to one side unless turning to look directly")
    if "left_spatial_neglect" in signs:
        sign_parts.append(f"overlooking items placed on {poss} left side")
    if "dysarthria" in signs:
        sign_parts.append("slower, slightly slurred pronunciation when tired")
    if sign_parts:
        phys = f"Everyday movement is slowed by {' and '.join(sign_parts[:2])}, especially later in the day."
    else:
        phys = f"{Subj} moves around at home without notable limb weakness, taking things at a steady pace."

    assist = d4.get("need_assistance_level")
    caregiver = b1.get("caregiver_role")
    married = b1.get("married") is True
    with_helper = b1.get("living_with_helper") is True
    helper_noun = (
        f"{poss} spouse" if (caregiver == "spouse" and married) else
        f"an adult child" if caregiver == "adult_child" else
        "the live-in helper" if (caregiver == "domestic_helper" and with_helper) else
        "a family member" if b1.get("living_with_family") else
        "a visiting relative"
    )
    if assist == "dependent_physical":
        mobility = f"{Subj} spends most days indoors and goes out with {helper_noun} for essential appointments."
        helps = f"{helper_noun[:1].upper() + helper_noun[1:]} provides hands-on help with daily routines, errands and keeping track of dates."
    elif assist == "moderate_assist":
        mobility = f"{Subj} stays close to home on most days and takes shorter outings accompanied by {helper_noun}."
        helps = f"{helper_noun[:1].upper() + helper_noun[1:]} assists with heavier household tasks, reminders and organising schedules."
    else:
        mobility = f"{Subj} manages familiar errands near home at a calmer pace and keeps social visits shorter than before."
        if caregiver == "none" and not b1.get("living_with_family") and not with_helper:
            helps = f"{Subj} handles daily routines on {poss} own using written notes and phone alarms."
        else:
            helps = f"{helper_noun[:1].upper() + helper_noun[1:]} checks in on upcoming dates while {subj} handles personal routines independently."

    fatigue = e5.get("fatigue")
    if fatigue in ("mild", "marked"):
        manner = f"{Subj} remains polite and cooperative, growing noticeably quieter when concentration tires {poss} energy."
    else:
        manner = f"{Subj} keeps a calm, steady manner at home and prefers taking one familiar topic at a time."

    awareness = p7.get("awareness")
    if awareness == "underestimates":
        complaint = f"{Subj} plays down everyday slips and says routines at home are mostly the same as usual."
    elif awareness == "over_worried":
        complaint = f"{Subj} feels troubled by small lapses in focus and worries quickly whenever a detail slips away."
    else:
        complaint = f"{Subj} notices that keeping track of recent details and busy conversations takes more effort than before."

    worry = f"{Subj} worries about losing everyday independence or putting extra strain on {helper_noun}."
    goal = f"{Subj} wants to keep up a simple, manageable daily routine at home without feeling rushed."
    strategies = f"{Subj} keeps important dates written in one visible place and paces {refl} during busy mornings."

    rtw = d4.get("rtw_readiness")
    if assist == "dependent_physical":
        day_part = (
            f"{Subj} starts the morning with assisted self-care and breakfast at home, spending most of the day "
            f"in a comfortable chair by the television or window."
        )
    elif rtw in ("ready_or_returned", "ready_with_adjustments"):
        day_part = (
            f"{Subj} starts early on weekdays to handle important tasks while focus is sharpest and keeps evenings "
            f"quiet at home."
        )
    else:
        day_part = (
            f"{Subj} wakes early for breakfast and light flat routines in the morning, keeping the warmer afternoon "
            f"hours quiet indoors."
        )
    sleep_dist = e5.get("sleep_disturbance")
    if sleep_dist == "present":
        rest_part = f"{Subj} often wakes during the night and takes a short afternoon rest after lunch."
    elif fatigue in ("mild", "marked"):
        rest_part = f"{Subj} rests after lunch when concentration slows and settles down at a regular bedtime."
    else:
        rest_part = f"{Subj} keeps a steady unhurried pace through the afternoon and winds down at a regular bedtime."
    daily_routine = f"{day_part} {rest_part}"

    iadls = d4.get("cognitive_iadls") or {}
    if m6.get("aphasia") in ("mild", "moderate", "severe"):
        anchor = (
            f"Last week at the dining table {subj} knew what {subj} wanted to explain about a household errand, "
            f"paused when the key word stalled, and took a quiet moment before trying again."
        )
    elif iadls.get("medication") in ("done_by_others", "needs_reminders"):
        anchor = (
            f"Earlier this week {subj} paused over the morning pill organiser to check whether a tablet had already "
            f"been taken and cross-checked the wall calendar before breakfast."
        )
    elif iadls.get("money") in ("done_by_others", "needs_reminders"):
        anchor = (
            f"A few days ago {subj} re-read a household utility bill twice at the table to be sure of the figures "
            f"before setting it aside to review calmly."
        )
    else:
        anchor = (
            f"Last week {subj} misplaced reading glasses at home during a busy morning, paused to retrace each room "
            f"calmly, and found them beside the kettle."
        )

    if awareness == "underestimates":
        mindset = (
            f"{Subj} prefers sticking to familiar pre-illness habits and dislikes feeling hovered over during "
            f"ordinary routines at home."
        )
    elif fatigue == "marked":
        mindset = (
            f"{Subj} likes finishing morning tasks in one tidy stretch and is still getting used to pausing before "
            f"tiredness builds up."
        )
    else:
        mindset = (
            f"{Subj} values keeping everyday home life orderly, practical and self-reliant without troubling others "
            f"unnecessarily."
        )

    if m6.get("turn_length") == "mostly_short" or c3.get("overall_vci") == "major_vci":
        style = (
            f"{Subj} gives brief, plain answers to broad questions and opens up more easily when asked one concrete "
            f"everyday question at a time."
        )
    elif e5.get("anxiety") not in (None, "none") or awareness == "over_worried":
        style = (
            f"{Subj} is courteous yet slightly self-conscious when a detail slips, warming up when the pace stays "
            f"calm and unhurried."
        )
    else:
        style = (
            f"{Subj} speaks plainly and politely without wanting to trouble others, sharing practical details when "
            f"asked directly."
        )

    generated = {
        "1_basic_info.pre_stroke_work_and_roles": work,
        "2_stroke_severity_course.residual_physical_problems": phys,
        "4_daily_life_func.mobility_and_social_change": mobility,
        "4_daily_life_func.who_helps_and_how": helps,
        "5_emotion_associated.personality_or_behaviour_change": manner,
        "7_self_perception.own_words_main_complaint": complaint,
        "7_self_perception.biggest_worry": worry,
        "7_self_perception.rehab_goal": goal,
        "7_self_perception.strategies_in_use": strategies,
        f"{SECTION8_KEY}.everyday_rhythm": daily_routine,
        f"{SECTION8_KEY}.familiar_moment": anchor,
        f"{SECTION8_KEY}.habitual_outlook": mindset,
        f"{SECTION8_KEY}.interpersonal_style": style,
    }
    return {
        path: generated[LEGACY_PERSONA_PATH_MAP.get(path, path)]
        for path in missing_paths
        if LEGACY_PERSONA_PATH_MAP.get(path, path) in generated
    }


# The generator supplies direct speech. In Section 3 the patient's perspective
# is a third-person description. Match only the *generated* theme, never a
# user's goal. Each row is ordered by accurate, reduced and heightened concern.
_ACCOUNTS = (
    (("Handle customer", "Track route", "Follow multi-step", "Keep up with lesson", "Keep track of daily"),
     ("Loses track of requests on busy afternoons.", "Puts small slips down to busy afternoons.",
      "Fears that mistakes at work are increasing.")),
    (("Get through everyday conversations",),
     ("Knows the word but gets stuck.", "Feels that talking is just slower now.",
      "Fears the words will stay out of reach.")),
    (("Manage daily tablets", "Stay comfortable during family visits"),
     ("Loses track of whether tablets were taken.", "Feels others fuss too much about tablets.",
      "Fears another mix-up with the morning tablets.")),
    (("Put one home-cooked dish",),
     ("Loses track of steps while preparing meals.", "Sees the cooking mishap as a one-off.",
      "Fears another accident in the kitchen.")),
    (("Check ordinary household expenses",),
     ("Needs longer to check totals on bills.", "Blames small print for misreading the bill.",
      "Finds mistakes with household bills frightening.")),
    (("Walk down to", "Move around the flat"),
     ("Feels unsure of direction when turning.", "Plays down a wrong turn or stumble.",
      "Fears falling or losing the way.")),
    (("Get through ordinary daily routines",),
     ("Feels drained after pushing through busy mornings.", "Sees tiredness as something to push through.",
      "Fears that the tiredness will never lift.")),
    (("Sleep through the night",),
     ("Feels groggy after waking during the night.", "Notices daytime sleepiness but plays down poor sleep.",
      "Worries that broken sleep is slowing recovery.")),
    (("Remember familiar names",),
     ("Recalls familiar names only after a delay.", "Puts forgotten names down to ordinary ageing.",
      "Fears that forgetting familiar names will worsen.")),
)


def fill_candidates(profile: dict, missing_paths: list[str]) -> dict[str, str]:
    """Only project requested fields out of a fresh, internally validated candidate."""
    if not missing_paths:
        return {}
    backend = _backend()
    if backend is None:
        if not all(isinstance(profile.get(k), dict) for k in ("1_basic_info", "2_stroke_severity_course",
                                                              "4_daily_life_func", "5_emotion_associated",
                                                              "7_self_perception")):
            raise TranslationError("Stage 2 could not build a consistent template. Check the raw generator fields.")
        return _stdlib_fallback_candidates(profile, missing_paths)
    bank, instantiate, validate = backend
    try:
        candidate = instantiate(profile, bank, backend="template")
        view = candidate["7_self_perception"]
        index = ("accurate", "underestimates", "over_worried").index(view["awareness"])
        for prefixes, accounts in _ACCOUNTS:
            if view["rehab_goal"].startswith(prefixes):
                view["own_words_main_complaint"] = accounts[index]
                break
        view["biggest_worry"] = view["biggest_worry"].replace(
            "these memory slips mean dementia is setting in", "these lapses will keep getting worse")
        mood = candidate["5_emotion_associated"]
        if not mood["personality_or_behaviour_change"].strip():
            mood["personality_or_behaviour_change"] = candidate["persona_instantiation"]["habitual_mindset"]
        issues = validate(candidate)
    except (KeyError, TypeError, ValueError, AttributeError, IndexError) as exc:
        raise TranslationError("Stage 2 could not build a consistent template. Check the raw generator fields.") from exc
    if issues:
        raise TranslationError("Local template failed generator checks: " + ", ".join(v.rule for v in issues))
    pi = candidate.get("persona_instantiation")
    if isinstance(pi, dict) and isinstance(pi.get("daily_routine_and_habits"), list):
        pi["daily_routine_and_habits"] = [
            re.sub(r"\s+", " ", h).strip() if isinstance(h, str) else h
            for h in pi["daily_routine_and_habits"]
        ]
    candidate[SECTION8_KEY] = extract_section8_block(candidate)
    out = {}
    for path in missing_paths:
        canonical = LEGACY_PERSONA_PATH_MAP.get(path, path)
        val = get_path(candidate, canonical)
        out[path] = re.sub(r"\s+", " ", val).strip() if isinstance(val, str) else val
    return out
