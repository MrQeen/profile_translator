"""Adapt the sibling generator's offline Stage 2 template to the nine narrative fields."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import sys

from .translator import TranslationError, get_path

WORKSPACE = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def _backend():
    # Other translation modes can still run with the standard library alone.
    if str(WORKSPACE) not in sys.path:
        sys.path.insert(0, str(WORKSPACE))
    try:
        from synthetic_profile_generator.engine.persona_instantiator import (
            ExemplarBank, instantiate_profile, validate_persona_consistency,
        )
        bank = ExemplarBank(WORKSPACE / "synthetic_profile_generator/persona_exemplars.yaml")
    except (ImportError, OSError) as exc:
        raise TranslationError("Local completion requires the sibling synthetic_profile_generator, "
                               "its exemplar bank and PyYAML.") from exc
    return bank, instantiate_profile, validate_persona_consistency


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
    bank, instantiate, validate = _backend()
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
    return {path: get_path(candidate, path) for path in missing_paths}
