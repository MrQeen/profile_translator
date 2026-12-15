"""Deterministic synthetic 60-leaf Stage-1 fixtures when `synthetic_profile_generator/output/profile` is absent."""
from __future__ import annotations

import copy
import json
from pathlib import Path

_BASE_PROFILE = {
    "id": "SYN-0001",
    "stratum": {"cell": "moderate_stroke_mild_vci_chronic", "locks": []},
    "1_basic_info": {
        "age": 72,
        "sex": "female",
        "ethnicity": "chinese",
        "education_years": 10,
        "language": "English",
        "married": True,
        "living_with_helper": False,
        "living_with_family": True,
        "caregiver_role": "spouse",
        "hypertension": True,
        "hyperlipidaemia": True,
        "diabetes": False,
        "pre_stroke_work_and_roles": "",
    },
    "2_stroke_severity_course": {
        "phase": "chronic",
        "chronic_subphase": "gt_1y",
        "time_since_stroke_months": 18,
        "time_since_stroke_years": 1.5,
        "subtype": "ischaemic",
        "recurrence": "first_ever",
        "nihss_severity": "moderate",
        "nihss_score": 8,
        "hemisphere_archetype": "right_hemisphere",
        "strategic_location": "none",
        "mrs_current": 2,
        "residual_physical_signs": ["left_hemiparesis"],
        "residual_physical_problems": "",
    },
    "3_cognition": {
        "overall_vci": "mild_vci",
        "major_vci_pathway": ["not_applicable"],
        "domains": {
            "executive": "mild",
            "attention": "mild",
            "memory": "none",
            "verbal_language": "none",
            "visuospatial": "none",
        },
        "moca_total": 24,
        "trajectory": "stable",
    },
    "4_daily_life_func": {
        "need_assistance_level": "independent",
        "cognitive_iadls": {
            "money": "independent",
            "medication": "needs_reminders",
            "appointments": "needs_reminders",
            "shopping": "independent",
        },
        "rtw_readiness": "retired",
        "mobility_and_social_change": "",
        "who_helps_and_how": "",
    },
    "5_emotion_associated": {
        "depression": "none",
        "anxiety": "none",
        "fatigue": "mild",
        "sleep_disturbance": "none",
        "personality_or_behaviour_change": "",
    },
    "6_communication": {
        "aphasia": "none",
        "word_finding_or_repair": "rare",
        "follow_up": "needs_slower_or_repeated",
        "topic_maintenance": "stable",
        "conversational_stamina": "full_session",
        "turn_length": "mixed",
    },
    "7_self_perception": {
        "awareness": "accurate",
        "salient_bottleneck_hints": ["5_emotion_associated.fatigue=mild"],
        "own_words_main_complaint": "",
        "biggest_worry": "",
        "rehab_goal": "",
        "strategies_in_use": "",
    },
}


def build_synthetic_profiles(count: int = 10) -> list[dict]:
    """Build `count` valid 60-leaf raw Stage-1 profiles for standalone test runs."""
    items: list[dict] = []
    for idx in range(1, count + 1):
        p = copy.deepcopy(_BASE_PROFILE)
        p["id"] = f"SYN-{idx:04d}"
        p["1_basic_info"]["age"] = 58 + idx * 2
        p["1_basic_info"]["sex"] = "female" if idx % 2 == 1 else "male"
        if idx == 1:
            p["3_cognition"]["moca_total"] = 24
        elif idx == 4:
            # Keep same MoCA as SYN-0001 while varying 3.2, 3.4, and 3.7 for regression assertions.
            p["3_cognition"]["moca_total"] = 24
            p["2_stroke_severity_course"]["phase"] = "subacute"
            p["2_stroke_severity_course"]["time_since_stroke_months"] = 4
            p["2_stroke_severity_course"]["time_since_stroke_years"] = 0.33
            p["4_daily_life_func"]["need_assistance_level"] = "moderate_assist"
            p["6_communication"]["follow_up"] = "normal"
        elif idx % 3 == 0:
            p["1_basic_info"]["hypertension"] = False
            p["1_basic_info"]["hyperlipidaemia"] = False
            p["1_basic_info"]["diabetes"] = False
            p["2_stroke_severity_course"]["phase"] = "subacute"
            p["2_stroke_severity_course"]["time_since_stroke_months"] = 5
            p["2_stroke_severity_course"]["time_since_stroke_years"] = 0.42
            p["3_cognition"]["moca_total"] = 20 + (idx % 5)
        else:
            p["3_cognition"]["moca_total"] = 18 + (idx % 8)
        items.append(p)
    return items


def populate_profile_dir(directory: Path, count: int = 10) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for prof in build_synthetic_profiles(count):
        (directory / f"fixture_{prof['id']}_sample.json").write_text(
            json.dumps(prof, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return directory
