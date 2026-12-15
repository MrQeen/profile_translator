"""Tests for clean single-patient translated JSON export (`synthetic/` + `translated/` folders),
mandatory Section 3.8 (`8_personal_routines_and_style`), removal of `salient_bottleneck_hints`,
Axis A x Axis B stratification (`stratum`), Finalized Scenarios splicing, and OpenAI strict schemas.
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

MODULE_DIR = Path(__file__).resolve().parents[1]
WORKSPACE = MODULE_DIR.parent
for p in (MODULE_DIR, MODULE_DIR / "tests", MODULE_DIR / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import translate as cli  # noqa: E402
import generate_one_bundle as one_bundle  # noqa: E402
import generate_profiles as gen_profiles  # noqa: E402
from core import agenda, bundle, local_persona, persona, renderer  # noqa: E402
from core.llm_reviewer import (DRAFT_SCHEMA, VERIFY_SCHEMA, EvidenceBank, LLMError,  # noqa: E402
                               _fallback_params, _load_yaml_params, to_openai_strict_schema,
                               validate_openai_strict_schema)
from core.translator import TranslationError, enrich_stratum, load_json, set_path  # noqa: E402
import fixtures as test_fixtures  # noqa: E402

SAMPLE_SLOTS = {
    "1_basic_info.pre_stroke_work_and_roles":
        "Before retiring, she worked as an administrative clerk and enjoyed tending balcony plants.",
    "2_stroke_severity_course.residual_physical_problems":
        "Left-sided weakness slows her walking outdoors, though she moves safely around her flat.",
    "4_daily_life_func.mobility_and_social_change":
        "She takes short walks downstairs on quiet mornings and keeps family chats shorter when tired.",
    "4_daily_life_func.who_helps_and_how":
        "Her husband reminds her of clinic dates and carries heavier shopping bags.",
    "5_emotion_associated.personality_or_behaviour_change":
        "She remains warm and polite, growing quieter when afternoon tiredness builds up.",
    "7_self_perception.own_words_main_complaint":
        "She notices that following fast multi-step explanations takes more effort than before.",
    "7_self_perception.biggest_worry":
        "She worries about losing her independence at home or tiring out her husband.",
    "7_self_perception.rehab_goal":
        "She wants to pace her morning errands so she keeps steady energy through the afternoon.",
    "7_self_perception.strategies_in_use":
        "She writes the day's main appointment on a wall calendar and rests briefly after lunch.",
    "8_personal_routines_and_style.everyday_rhythm":
        "She wakes early for tea and balcony plant care in the morning, then rests quietly indoors after lunch.",
    "8_personal_routines_and_style.familiar_moment":
        "Earlier this week she paused over the wall calendar before breakfast to double-check a morning clinic date.",
    "8_personal_routines_and_style.habitual_outlook":
        "She values keeping everyday home routines tidy, unhurried and self-reliant without fussing others.",
    "8_personal_routines_and_style.interpersonal_style":
        "She is warm and courteous, opening up easily when asked one plain everyday question at a time.",
}

SAMPLE_AGENDA_ITEMS = [
    "Keeping steady energy through the afternoon by pacing morning errands.",
    "Holding on to everyday independence without putting extra strain on your husband.",
]

EXPECTED_CLEAN_TRANSLATED_KEYS = [
    "id",
    "stratum",
    "1_basic_info",
    "2_stroke_severity_course",
    "3_cognition",
    "4_daily_life_func",
    "5_emotion_associated",
    "6_communication",
    "7_self_perception",
    "8_personal_routines_and_style",
    "patient_agenda",
]

# Profile-neutral Finalized Scenario template matching the 5-module layout of patient.txt & therapist.txt.
FINALIZED_PATIENT_TEMPLATE = """# 1 System prompt

- You are a trained standardized patient (SP).
- Your primary task is to portray the person described in Section 3 as faithfully as the profile allows.
- Stay in character throughout.
- Experience the situation in Section 2 from this person’s point of view.
- Reply to the therapist with only the next words this person would say.

# 2 Scenario for patient

## 2.1 Scenario info (also given to the therapist)

[Programme & session]
Train Your Brain (TYB) is an eight-session group programme for adults living with changes in thinking and memory after a stroke. Session 8, the last meeting.

[Setting & format]
In the second half of the morning, after the tea break, the participant is at home speaking one to one with the therapist by video. No materials are shown or tasks performed.

[Earlier material]
The programme has covered memory, health and lifestyle, mood and stress, attention, and planning and organisation.

# 3 Patient profile

Use this full record to portray the person. Old placeholder section 3 content to be replaced.

## 3.1 Basic information (background for the role)

- Identity: Old Placeholder

# 4 Patient rules

[General rules]

1. Speak as the person in Section 3.
- Let your concerns, abilities and usual outlook shape what you notice in Section 2.

[Patient Agenda]
Old agenda guidance line.
- Old placeholder agenda item one.
- Old placeholder agenda item two.

# 5 Session

[Output]

- The speaker labels identify who said each line.
- Return only your next turn, consisting of this person's actual spoken words.
"""

FINALIZED_THERAPIST_TEMPLATE = """# 1 System prompt

- You are the therapist on the Train Your Brain (TYB) programme. You are speaking with the participant described in Section 3.
- Your role here is to listen to feedback.
- Respond to the latest patient turn in the format required by Section 5.

# 2 Scenario for therapist

## 2.1 Scenario info (also given to the patient)

[Programme & session]
Train Your Brain (TYB) is an eight-session group programme for adults living with changes in thinking and memory after a stroke. Session 8, the last meeting.

## 2.2 Therapist task (given only to you)

[Activity]
Listen to the participant's own view of the programme.

# 3 Patient profile

Clinical information available to the therapist. Old placeholder therapist section 3 content to be replaced.

## 3.1 Basic information

- Identity: Old Placeholder

# 4 Therapist rules

[General rules]

1. LEAD THE TASK AND FOLLOW THE PERSON
- Follow Section 2.2 for the purpose, sequence, limits on help and when to finish.

# 5 Session

[Output & ending]

- The conversation is cut off after round 6, wherever it has got to.

[Opening utterance]
This is our last session. How was the programme for you?
"""


@contextlib.contextmanager
def clean_llm_env(**overrides):
    """Isolate LLM credential/provider env vars without wiping Windows SYSTEMROOT/APPDATA/TEMP."""
    keys = ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "OPENAI_MODEL", "PROFILE_TRANSLATOR_PROVIDER")
    saved = {k: os.environ.get(k) for k in keys}
    try:
        for k in keys:
            os.environ.pop(k, None)
        for k, v in overrides.items():
            os.environ[k] = v
        yield
    finally:
        for k, prev in saved.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


class OpenAIStrictMockTransport:
    """Verifies OpenAI-compatible payload & strict JSON Schema on every call."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, url, headers, payload, timeout):
        assert url == "https://api.openai.com/v1/chat/completions", f"unexpected URL {url}"
        assert "provider" not in payload, "OpenRouter 'provider' key must not be sent to OpenAI"
        assert "reasoning" not in payload, "OpenRouter 'reasoning' key must not be sent to OpenAI"
        assert "X-Title" not in headers, "OpenRouter 'X-Title' header must not be sent to OpenAI"
        assert headers.get("Content-Type") == "application/json"
        assert headers.get("Authorization", "").startswith("Bearer ")
        fmt = payload["response_format"]
        assert fmt["type"] == "json_schema"
        js = fmt["json_schema"]
        assert js["strict"] is True
        issues = validate_openai_strict_schema(js["schema"])
        assert issues == [], f"Schema {js['name']} failed OpenAI strict check: {issues}"
        self.calls.append((js["name"], url, headers, payload))
        body = self.responses.pop(0)
        if isinstance(body, BaseException):
            raise body
        return {
            "choices": [{"message": {"content": json.dumps(body, ensure_ascii=False)}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 45},
        }


class TestCleanTranslatedJsonAndSplicing(unittest.TestCase):
    def setUp(self):
        self.tmp_ctx = tempfile.TemporaryDirectory(prefix="pt_patient_json_test_")
        self.addCleanup(self.tmp_ctx.cleanup)
        self.tmp = Path(self.tmp_ctx.name)
        self.config = cli.load_config()
        self.config["paths"]["env_files"] = []
        self.scenario = cli.load_scenario("check_in_general", self.config)
        self.raw_profile = test_fixtures.build_synthetic_profiles(1)[0]
        for k, v in SAMPLE_SLOTS.items():
            set_path(self.raw_profile, k, v)
        offline = patch("socket.socket.connect", side_effect=AssertionError("unexpected network call"))
        offline.start()
        self.addCleanup(offline.stop)

    def test_single_patient_clean_translated_json_structure_and_no_wrapper_clutter(self):
        raw_copy = test_fixtures.build_synthetic_profiles(1)[0]
        self.assertIn("salient_bottleneck_hints", raw_copy["7_self_perception"])
        raw_file = self.tmp / "raw_one.json"
        raw_file.write_text(json.dumps(raw_copy), encoding="utf-8")

        patient_path = self.tmp / "single_out" / "syn_0001.translated.json"
        work_dir = self.tmp / "scratch_work"
        mock = OpenAIStrictMockTransport([
            {k.rsplit(".", 1)[-1]: v for k, v in SAMPLE_SLOTS.items()},
            {"items": SAMPLE_AGENDA_ITEMS},
        ])
        with clean_llm_env(OPENAI_API_KEY="translator-openai-test-token"):
            translator = cli.build_translator(self.config, "auto", transport=mock)
            summary = cli.run(
                [str(raw_file)],
                work_dir,
                self.scenario,
                translator,
                quiet=True,
                persona_mode="llm",
                agenda_mode="llm",
                patient_out=patient_path,
                patients_only=True,
            )

        self.assertTrue(summary["ready"])
        self.assertEqual(summary["api_calls"], 2)
        self.assertTrue(patient_path.is_file())
        self.assertFalse(work_dir.exists())
        self.assertEqual(list(patient_path.parent.iterdir()), [patient_path])

        doc = load_json(patient_path)
        self.assertEqual(list(doc.keys()), EXPECTED_CLEAN_TRANSLATED_KEYS)
        for forbidden_wrapper_key in (
            "schema", "raw_profile", "translated_profile", "hashes",
            "completeness", "persona_patch", "replacement", "cases", "persona_instantiation",
        ):
            self.assertNotIn(forbidden_wrapper_key, doc)

        self.assertEqual(doc["id"], "SYN-0001")
        self.assertEqual(doc["stratum"]["stroke_severity"], "moderate")
        self.assertEqual(doc["stratum"]["cognitive_status"], "mild_vci")
        self.assertEqual(doc["stratum"]["phase"], "chronic")

        # 7_self_perception has ONLY the 5 required keys in order (no salient_bottleneck_hints!)
        self.assertNotIn("salient_bottleneck_hints", doc["7_self_perception"])
        self.assertEqual(
            list(doc["7_self_perception"].keys()),
            ["awareness", "own_words_main_complaint", "biggest_worry", "rehab_goal", "strategies_in_use"],
        )

        # 8_personal_routines_and_style has all 4 mandatory Section 3.8 keys non-empty!
        self.assertEqual(
            list(doc["8_personal_routines_and_style"].keys()),
            ["everyday_rhythm", "familiar_moment", "habitual_outlook", "interpersonal_style"],
        )
        for k38, val38 in doc["8_personal_routines_and_style"].items():
            self.assertTrue(isinstance(val38, str) and val38.strip(), k38)

        # patient_agenda is embedded directly with guidance + items
        self.assertEqual(
            doc["patient_agenda"],
            {"guidance": agenda.GUIDANCE, "items": SAMPLE_AGENDA_ITEMS},
        )

    def test_exact_splicing_directly_from_clean_translated_json(self):
        prof_with_38 = copy.deepcopy(self.raw_profile)
        prof_with_38.pop("8_personal_routines_and_style", None)
        prof_with_38["persona_instantiation"] = {
            "daily_routine_and_habits": ["Checks the wall calendar after breakfast", "Takes a quiet rest after lunch."],
            "anchor_episode": "Paused on the stairs when carrying laundry and decided to ask for a hand.",
            "habitual_mindset": "Values keeping everyday routines tidy and unhurried.",
            "interpersonal_style": "Warm and courteous, preferring one plain question at a time.",
        }
        raw_file = self.tmp / "case38.json"
        raw_file.write_text(json.dumps(prof_with_38), encoding="utf-8")

        translator = cli.build_translator(self.config, "off")
        clean_dir = self.tmp / "clean_translated"
        rc = cli.main([
            "--input", str(raw_file),
            "--persona-mode", "check",
            "--llm-mode", "off",
            "--clean-dir", str(clean_dir),
        ])
        self.assertEqual(rc, 0)
        self.assertEqual(sorted(p.name for p in clean_dir.iterdir()), ["syn_0001.translated.json"])

        doc = load_json(clean_dir / "syn_0001.translated.json")
        self.assertEqual(list(doc.keys()), EXPECTED_CLEAN_TRANSLATED_KEYS)
        self.assertNotIn("salient_bottleneck_hints", doc["7_self_perception"])
        self.assertEqual(
            doc["8_personal_routines_and_style"]["everyday_rhythm"],
            "Checks the wall calendar after breakfast. Takes a quiet rest after lunch.",
        )

        # Splice directly from the clean translated JSON!
        spliced_p, spliced_t = bundle.splice_scenario_prompts(
            FINALIZED_PATIENT_TEMPLATE, FINALIZED_THERAPIST_TEMPLATE, doc
        )
        self.assertNotIn("\r", spliced_p + spliced_t)
        self.assertNotIn("Old Placeholder", spliced_p + spliced_t)
        self.assertNotIn("Old placeholder agenda", spliced_p)
        self.assertIn("## 3.1 Basic information (background for the role)", spliced_p)
        self.assertIn("## 3.4 Impact on daily life (patient only)", spliced_p)
        self.assertIn("## 3.8 Personal routines, experiences and interaction style (patient only)", spliced_p)
        self.assertIn("- Everyday rhythm: Checks the wall calendar after breakfast. Takes a quiet rest after lunch.", spliced_p)
        self.assertIn("- A familiar moment: Paused on the stairs when carrying laundry and decided to ask for a hand.", spliced_p)
        self.assertIn("- Habitual outlook: Values keeping everyday routines tidy and unhurried.", spliced_p)
        self.assertIn("- Interpersonal style: Warm and courteous, preferring one plain question at a time.", spliced_p)
        self.assertIn("- Recorded interval since the most recent stroke: 18 months.", spliced_p)

        # Therapist Section 3 has Finalized Scenarios intro and shared 3.1-3.3 only.
        self.assertIn("Clinical information available to the therapist.", spliced_t)
        self.assertIn("## 3.1 Basic information\n\n-", spliced_t)
        self.assertIn("## 3.3 Cognitive profile\n\n-", spliced_t)
        for private_heading in ("## 3.4", "## 3.5", "## 3.6", "## 3.7", "## 3.8", "[Patient Agenda]"):
            self.assertNotIn(private_heading, spliced_t)

        # Non-profile sections (# 1, # 2, # 4 General rules, # 5) preserved intact
        self.assertEqual(spliced_p.split("# 3 Patient profile")[0], FINALIZED_PATIENT_TEMPLATE.split("# 3 Patient profile")[0])
        self.assertEqual(spliced_p.split("# 5 Session")[1], FINALIZED_PATIENT_TEMPLATE.split("# 5 Session")[1])
        self.assertEqual(spliced_t.split("# 3 Patient profile")[0], FINALIZED_THERAPIST_TEMPLATE.split("# 3 Patient profile")[0])
        self.assertEqual(spliced_t.split("# 4 Therapist rules")[1], FINALIZED_THERAPIST_TEMPLATE.split("# 4 Therapist rules")[1])
        self.assertTrue(spliced_t.splitlines()[-1].startswith("This is our last session."))

        rep = bundle.build_replacement_blocks(doc)
        manifest_hashes = bundle.compute_finalized_manifest_hashes(spliced_p, spliced_t)
        self.assertEqual(manifest_hashes["agenda_sha256"], rep["hashes"]["agenda_sha256"])

        # Splicing when patient_agenda.items is empty removes old [Patient Agenda] cleanly without double blank gaps.
        no_ag_doc = copy.deepcopy(doc)
        no_ag_doc["patient_agenda"]["items"] = []
        spliced_no_ag, _ = bundle.splice_scenario_prompts(
            FINALIZED_PATIENT_TEMPLATE, FINALIZED_THERAPIST_TEMPLATE, no_ag_doc
        )
        self.assertNotIn("[Patient Agenda]", spliced_no_ag)
        self.assertNotIn("\n\n\n", spliced_no_ag)
        self.assertEqual(
            bundle.compute_finalized_manifest_hashes(spliced_no_ag, spliced_t)["agenda_sha256"],
            renderer.sha256_text(""),
        )

    def test_multi_patient_clean_dir_outputs_only_translated_files_and_rejects_single_file_out(self):
        cases = test_fixtures.build_synthetic_profiles(3)
        raw_file = self.tmp / "three.json"
        raw_file.write_text(json.dumps({"profiles": cases}), encoding="utf-8")
        translator = cli.build_translator(self.config, "off")

        with self.assertRaisesRegex(TranslationError, "single patient"):
            cli.run(
                [str(raw_file)],
                self.tmp / "rejected_work",
                self.scenario,
                translator,
                quiet=True,
                persona_mode="local",
                patient_out=self.tmp / "merged.json",
                patients_only=True,
            )
        self.assertFalse((self.tmp / "merged.json").exists())

        out_dir = self.tmp / "patients_out_3"
        summary = cli.run(
            [str(raw_file)],
            out_dir,
            self.scenario,
            translator,
            quiet=True,
            persona_mode="local",
            patients_only=True,
        )
        self.assertTrue(summary["ready"])
        self.assertEqual(
            sorted(p.name for p in out_dir.iterdir()),
            ["syn_0001.translated.json", "syn_0002.translated.json", "syn_0003.translated.json"],
        )

        for expected_id, expected_case in (("SYN-0001", "syn_0001"), ("SYN-0002", "syn_0002"), ("SYN-0003", "syn_0003")):
            doc = load_json(out_dir / f"{expected_case}.translated.json")
            self.assertEqual(list(doc.keys()), EXPECTED_CLEAN_TRANSLATED_KEYS)
            self.assertEqual(doc["id"], expected_id)
            self.assertNotIn("salient_bottleneck_hints", doc["7_self_perception"])
            for k38 in ("everyday_rhythm", "familiar_moment", "habitual_outlook", "interpersonal_style"):
                self.assertTrue(doc["8_personal_routines_and_style"][k38].strip())

    def test_patients_only_interrupted_llm_run_resumes_and_leaves_only_clean_translated_files(self):
        cases = test_fixtures.build_synthetic_profiles(2)
        raw_file = self.tmp / "two_llm.json"
        raw_file.write_text(json.dumps({"profiles": cases}), encoding="utf-8")
        out_dir = self.tmp / "resume_patients"

        neutral_slots = {
            **SAMPLE_SLOTS,
            "4_daily_life_func.mobility_and_social_change":
                "Spends quiet mornings indoors and keeps family visits shorter when tired.",
            "4_daily_life_func.who_helps_and_how":
                "A family member checks in on clinic dates and helps with heavier errands.",
            "7_self_perception.biggest_worry":
                "Worries about losing everyday independence or putting extra strain on family.",
        }
        neutral_agenda = [
            "Keeping steady energy through the afternoon by pacing morning routines.",
            "Holding on to everyday independence without putting extra strain on family.",
        ]

        mock1 = OpenAIStrictMockTransport([
            {k.rsplit(".", 1)[-1]: v for k, v in neutral_slots.items()},
            {"items": neutral_agenda},
            LLMError("OpenAI HTTP 401", status_code=401),
        ])
        with clean_llm_env(OPENAI_API_KEY="translator-openai-test-token"):
            tr1 = cli.build_translator(self.config, "auto", transport=mock1)
            sum1 = cli.run(
                [str(raw_file)], out_dir, self.scenario, tr1,
                quiet=True, persona_mode="llm", agenda_mode="llm", patients_only=True,
            )
        self.assertFalse(sum1["ready"])
        self.assertTrue((out_dir / "checkpoint.json").is_file())
        self.assertFalse((out_dir / "syn_0001.translated.json").exists())

        mock2 = OpenAIStrictMockTransport([
            {k.rsplit(".", 1)[-1]: v for k, v in neutral_slots.items()},
            {"items": neutral_agenda},
        ])
        with clean_llm_env(OPENAI_API_KEY="translator-openai-test-token"):
            tr2 = cli.build_translator(self.config, "auto", transport=mock2)
            sum2 = cli.run(
                [str(raw_file)], out_dir, self.scenario, tr2,
                quiet=True, persona_mode="llm", agenda_mode="llm", resume=True, patients_only=True,
            )
        self.assertTrue(sum2["ready"])
        self.assertEqual(len(mock2.calls), 2)
        self.assertEqual(
            sorted(p.name for p in out_dir.iterdir()),
            ["syn_0001.translated.json", "syn_0002.translated.json"],
        )

    def test_raw_stage1_profile_always_produces_mandatory_section38_in_local_and_llm_modes(self):
        raw_stage1 = test_fixtures.build_synthetic_profiles(1)[0]
        self.assertNotIn("persona_instantiation", raw_stage1)
        self.assertNotIn("8_personal_routines_and_style", raw_stage1)
        raw_file = self.tmp / "raw_stage1_no_38.json"
        raw_file.write_text(json.dumps(raw_stage1), encoding="utf-8")

        expected_38_labels = ["Everyday rhythm", "A familiar moment", "Habitual outlook", "Interpersonal style"]
        sec38_md_heading = "## 3.8 Personal routines, experiences and interaction style (patient only)"
        sec38_txt_heading = "## 3.8 Personal routines, experiences and interaction style (given only to you)"

        # 1. --persona-mode local
        local_dir = self.tmp / "mandatory38_local"
        tr_local = cli.build_translator(self.config, "off")
        sum_local = cli.run(
            [str(raw_file)], local_dir, self.scenario, tr_local,
            quiet=True, persona_mode="local", emit_instances=True,
        )
        self.assertTrue(sum_local["ready"])
        self.assertEqual(sum_local["filled_locally"], 13)

        # 2. --persona-mode llm (mocked OpenAI strict transport)
        llm_dir = self.tmp / "mandatory38_llm"
        mock = OpenAIStrictMockTransport([
            {k.rsplit(".", 1)[-1]: v for k, v in SAMPLE_SLOTS.items()},
            {"items": SAMPLE_AGENDA_ITEMS},
        ])
        with clean_llm_env(OPENAI_API_KEY="translator-openai-test-token"):
            tr_llm = cli.build_translator(self.config, "auto", transport=mock)
            sum_llm = cli.run(
                [str(raw_file)], llm_dir, self.scenario, tr_llm,
                quiet=True, persona_mode="llm", agenda_mode="llm", emit_instances=True,
            )
        self.assertTrue(sum_llm["ready"])
        self.assertEqual(len(mock.calls), 2)

        for label, folder in (("local", local_dir), ("llm", llm_dir)):
            with self.subTest(mode=label):
                tdoc = load_json(folder / "translated_profiles" / "syn_0001.translated.json")
                self.assertEqual(list(tdoc.keys()), EXPECTED_CLEAN_TRANSLATED_KEYS)
                self.assertNotIn("salient_bottleneck_hints", tdoc["7_self_perception"])
                sec3 = load_json(folder / "section3" / "syn_0001.section3.json")
                sec38 = next((s for s in sec3["sections"] if s["id"] == "3.8"), None)
                self.assertIsNotNone(sec38)
                self.assertEqual(sec38["audience"], "patient_only")
                self.assertEqual(sec38["title"], "Personal routines, experiences and interaction style")
                self.assertEqual([item["label"] for item in sec38["items"]], expected_38_labels)
                for item in sec38["items"]:
                    self.assertTrue(item["text"].strip())

                rep = bundle.build_replacement_blocks(tdoc)
                p_md = rep["patient_section3_markdown"]
                t_md = rep["therapist_section3_markdown"]
                self.assertEqual(p_md.count(sec38_md_heading), 1)
                for item in sec38["items"]:
                    self.assertIn(f"- {item['label']}: {item['text']}", p_md)
                    self.assertNotIn(item["text"], t_md)
                self.assertNotIn("3.8", t_md)

                p_txt = (folder / "instances" / "syn_0001" / "patient.txt").read_text(encoding="utf-8")
                t_txt = (folder / "instances" / "syn_0001" / "therapist.txt").read_text(encoding="utf-8")
                self.assertEqual(p_txt.count(sec38_txt_heading), 1)
                for item in sec38["items"]:
                    self.assertIn(f"- {item['label']}: {item['text']}", p_txt)
                    self.assertNotIn(item["text"], t_txt)
                self.assertNotIn("## 3.8", t_txt)

                spliced_p, spliced_t = bundle.splice_scenario_prompts(
                    FINALIZED_PATIENT_TEMPLATE, FINALIZED_THERAPIST_TEMPLATE, tdoc
                )
                self.assertEqual(spliced_p.count(sec38_md_heading), 1)
                self.assertNotIn("3.8", spliced_t)

    def test_twelve_diverse_dag_profiles_pass_local_mode_with_mandatory_section38(self):
        gen_script = WORKSPACE / "synthetic_profile_generator" / "synthetic.py"
        raw_batch_path = self.tmp / "twelve_raw.json"
        if gen_script.is_file() and gen_profiles.has_full_evidence_generator(gen_script):
            import generate_and_translate as gat
            quota_path = self.tmp / "quota_12.yaml"
            quota_path.write_text(gat.quota_yaml(1, 20261215, "rehab_eligible"), encoding="utf-8")
            res = subprocess.run(
                [sys.executable, "-B", str(gen_script), "--mode", "quota", "--quota-file", str(quota_path),
                 "--out", str(raw_batch_path)],
                cwd=str(WORKSPACE), capture_output=True, text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            raw_profiles = load_json(raw_batch_path)["profiles"]
        else:
            raw_profiles = test_fixtures.build_synthetic_profiles(12)
            raw_batch_path.write_text(json.dumps({"profiles": raw_profiles}), encoding="utf-8")

        self.assertEqual(len(raw_profiles), 12)
        for rp in raw_profiles:
            self.assertNotIn("persona_instantiation", rp)
            self.assertNotIn("8_personal_routines_and_style", rp)

        expected_38_labels = ["Everyday rhythm", "A familiar moment", "Habitual outlook", "Interpersonal style"]
        sec38_md_heading = "## 3.8 Personal routines, experiences and interaction style (patient only)"

        for backend_mode in ("stage2_exemplar_bank", "stdlib_fallback"):
            with self.subTest(backend_mode=backend_mode):
                out_dir = self.tmp / f"twelve_{backend_mode}"
                translator = cli.build_translator(self.config, "off")
                ctx = (
                    patch.object(local_persona, "_backend", return_value=None)
                    if backend_mode == "stdlib_fallback"
                    else contextlib.nullcontext()
                )
                with ctx:
                    summary = cli.run(
                        [str(raw_batch_path)], out_dir, self.scenario, translator,
                        quiet=True, persona_mode="local", patients_only=True,
                    )
                self.assertTrue(summary["ready"])
                self.assertEqual(summary["profiles"], 12)
                self.assertEqual(summary["missing_after"], 0)
                self.assertEqual(summary["filled_locally"], 12 * 13)
                written = sorted(out_dir.glob("*.translated.json"))
                self.assertEqual(len(written), 12)
                for pfile in written:
                    tdoc = load_json(pfile)
                    self.assertEqual(list(tdoc.keys()), EXPECTED_CLEAN_TRANSLATED_KEYS)
                    self.assertNotIn("salient_bottleneck_hints", tdoc["7_self_perception"])
                    self.assertIn(tdoc["stratum"]["stroke_severity"], ("mild", "moderate", "severe"))
                    self.assertIn(tdoc["stratum"]["cognitive_status"], ("mild_vci", "major_vci"))
                    self.assertIn(tdoc["stratum"]["phase"], ("subacute", "chronic"))
                    rep = bundle.build_replacement_blocks(tdoc)
                    sec3 = renderer.build_section3_json(tdoc, translator.routing)
                    sec38 = next(s for s in sec3["sections"] if s["id"] == "3.8")
                    self.assertEqual([i["label"] for i in sec38["items"]], expected_38_labels)
                    p_md = rep["patient_section3_markdown"]
                    t_md = rep["therapist_section3_markdown"]
                    self.assertEqual(p_md.count(sec38_md_heading), 1)
                    self.assertNotIn("3.8", t_md)
                    for item in sec38["items"]:
                        self.assertIn(f"- {item['label']}: {item['text']}", p_md)
                        self.assertNotIn(item["text"], t_md)


class TestOpenAIPayloadAndStrictSchemas(unittest.TestCase):
    def setUp(self):
        self.tmp_ctx = tempfile.TemporaryDirectory(prefix="pt_openai_test_")
        self.addCleanup(self.tmp_ctx.cleanup)
        self.tmp = Path(self.tmp_ctx.name)
        offline = patch("socket.socket.connect", side_effect=AssertionError("unexpected network call"))
        offline.start()
        self.addCleanup(offline.stop)

    def test_all_translator_schemas_pass_openai_strict_validation(self):
        routing = load_json(MODULE_DIR / "spec" / "field_routing.json")
        leaves = [k.rsplit(".", 1)[-1] for k in persona.slot_paths(routing)]
        self.assertEqual(len(leaves), 13)
        persona_schema = {
            "type": "object",
            "properties": {k: {"type": "string"} for k in leaves},
            "required": list(leaves),
            "additionalProperties": False,
        }
        agenda_schema = {
            "type": "object",
            "required": ["items"],
            "additionalProperties": False,
            "properties": {"items": {"type": "array", "items": {"type": "string"}, "maxItems": agenda.MAX_ITEMS}},
        }
        for name, raw_schema in (
            ("sp_phrase_draft", DRAFT_SCHEMA),
            ("sp_phrase_review", VERIFY_SCHEMA),
            ("persona_fill", persona_schema),
            ("patient_agenda", agenda_schema),
        ):
            strict_schema = to_openai_strict_schema(raw_schema)
            self.assertEqual(validate_openai_strict_schema(strict_schema), [], name)

    def test_credential_discovery_priority_and_openai_model_override(self):
        env_root = self.tmp / ".env"
        env_pt = self.tmp / "pt.env"
        env_sim = self.tmp / "sim.env"
        cfg = cli.load_config()
        cfg["paths"]["env_files"] = [str(env_root), str(env_pt), str(env_sim)]

        env_sim.write_text("OPENROUTER_API_KEY=translator-openrouter-test-token\n", encoding="utf-8")
        with clean_llm_env():
            prov, llm_cfg, key = cli.resolve_llm_config(cfg)
            self.assertEqual(prov, "openrouter")
            self.assertEqual(key, "translator-openrouter-test-token")
            self.assertEqual(llm_cfg["drafter_model"], "minimax/minimax-m4")

        env_root.write_text("OPENAI_API_KEY=translator-openai-test-token\nOPENAI_MODEL=gpt-4o-2024-11-20\n", encoding="utf-8")
        with clean_llm_env():
            prov, llm_cfg, key = cli.resolve_llm_config(cfg)
            self.assertEqual(prov, "openai")
            self.assertEqual(key, "translator-openai-test-token")
            self.assertEqual(llm_cfg["base_url"], "https://api.openai.com/v1/chat/completions")
            self.assertEqual(llm_cfg["drafter_model"], "gpt-4o-2024-11-20")
            self.assertEqual(llm_cfg["verifier_model"], "gpt-4o-2024-11-20")

            prov_or, _, key_or = cli.resolve_llm_config(cfg, provider="openrouter")
            self.assertEqual(prov_or, "openrouter")
            self.assertEqual(key_or, "translator-openrouter-test-token")

    def test_openai_end_to_end_self_review_persona_and_agenda_without_openrouter_fields(self):
        cfg = cli.load_config()
        cfg["paths"]["env_files"] = []
        cfg["paths"]["evidence_bank"] = str(self.tmp / "nonexistent_evidence_bank.yaml")
        dict_copy = self.tmp / "dict.json"
        shutil.copy(MODULE_DIR / "spec" / "clinical_sp_dictionary.json", dict_copy)

        new_phrase = "Extended replies: often speaks in several connected sentences on familiar topics and pauses when guided."
        mock = OpenAIStrictMockTransport([
            {k.rsplit(".", 1)[-1]: v for k, v in SAMPLE_SLOTS.items()},
            {"phrase": new_phrase},
            {"verdict": "pass", "issues": [], "revised_phrase": new_phrase},
            {"items": SAMPLE_AGENDA_ITEMS},
        ])

        prof = test_fixtures.build_synthetic_profiles(1)[0]
        prof["6_communication"]["turn_length"] = "extended_connected_turns"
        raw_file = self.tmp / "input.json"
        raw_file.write_text(json.dumps(prof), encoding="utf-8")
        out_patient = self.tmp / "openai_e2e_syn_0001.translated.json"

        with clean_llm_env(OPENAI_API_KEY="translator-openai-test-token"):
            translator = cli.build_translator(cfg, "auto", transport=mock, dictionary_path=dict_copy)
            self.assertEqual(translator.provider, "openai")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                summary = cli.run(
                    [str(raw_file)],
                    self.tmp / "work",
                    cli.load_scenario("check_in_general", cfg),
                    translator,
                    persona_mode="llm",
                    agenda_mode="llm",
                    patient_out=out_patient,
                    patients_only=True,
                )

        self.assertTrue(summary["ready"])
        self.assertEqual([c[0] for c in mock.calls], ["persona_fill", "sp_phrase_draft", "sp_phrase_review", "patient_agenda"])
        self.assertIn("Total OpenAI cost:", buf.getvalue())
        saved_entry = load_json(dict_copy)["entries"]["6_communication.turn_length"]["extended_connected_turns"]
        self.assertEqual(saved_entry["source"], "openai_self_review")
        patient_doc = load_json(out_patient)
        self.assertEqual(list(patient_doc.keys()), EXPECTED_CLEAN_TRANSLATED_KEYS)
        self.assertNotIn("salient_bottleneck_hints", patient_doc["7_self_perception"])


class TestTwoFoldersStratificationAndOneClickTool(unittest.TestCase):
    def setUp(self):
        self.tmp_ctx = tempfile.TemporaryDirectory(prefix="pt_resilience_")
        self.addCleanup(self.tmp_ctx.cleanup)
        self.tmp = Path(self.tmp_ctx.name)

    def test_missing_evidence_bank_returns_empty_metadata_gracefully(self):
        missing = self.tmp / "does_not_exist" / "evidence_bank.yaml"
        self.assertEqual(_load_yaml_params(missing), {})
        self.assertEqual(_fallback_params(missing), {})
        bank = EvidenceBank(missing)
        self.assertEqual(bank.params, {})
        defn = bank.definition("2_stroke_severity_course.subtype")
        self.assertEqual(defn["evidence_ids"], [])
        self.assertEqual(defn["kind"], "unknown")
        self.assertIn("No evidence_bank.yaml definition", defn["note"])
        self.assertEqual(EvidenceBank(None).params, {})

    def test_enrich_stratum_Populates_legacy_natural_profile(self):
        legacy = test_fixtures.build_synthetic_profiles(1)[0]
        legacy["stratum"] = {"cell": "natural", "locks": []}
        enriched = enrich_stratum(legacy)
        self.assertEqual(enriched["cell"], "moderate_stroke_mild_vci_chronic")
        self.assertEqual(enriched["stroke_severity"], "moderate")
        self.assertEqual(enriched["cognitive_status"], "mild_vci")
        self.assertEqual(enriched["phase"], "chronic")
        self.assertEqual(enriched["sampling_mode"], "natural")
        self.assertEqual(enriched["locks"], [])

    def test_generate_profiles_two_clean_folders_stratification_and_collision_safety(self):
        cfg_file = self.tmp / "cfg.json"
        cfg = cli.load_config()
        cfg["paths"]["env_files"] = []
        cfg_file.write_text(json.dumps(cfg), encoding="utf-8")

        # 1. Missing key in online mode gives friendly error and exit code 2 before spawning generator.
        err_buf = io.StringIO()
        with clean_llm_env(), contextlib.redirect_stderr(err_buf):
            rc, paths, _ = gen_profiles.generate_profiles(
                n=1, seed=42, out=self.tmp / "should_not_exist.json",
                persona_mode="llm", config_path=cfg_file, quiet=True,
            )
        self.assertEqual(rc, 2)
        self.assertEqual(paths, [])
        self.assertIn("OPENAI_API_KEY", err_buf.getvalue())
        self.assertFalse((self.tmp / "should_not_exist.json").exists())

        # 2. Reject --out (single file) when --n > 1.
        with self.assertRaisesRegex(ValueError, "--out is for a single patient"):
            gen_profiles.generate_profiles(
                n=3, seed=42, out=self.tmp / "bad_multi.json",
                persona_mode="local", config_path=cfg_file, quiet=True,
            )

        # 3. Repeated clicks into the SAME --out-dir create ONLY synthetic/ and translated/ and auto-advance syn_0001 -> syn_0002 -> syn_0003..0004!
        clicks_dir = self.tmp / "repeated_clicks"
        rc1, written1, sum1 = gen_profiles.generate_profiles(
            n=1, seed=20261215, out_dir=clicks_dir, persona_mode="local",
            config_path=cfg_file, quiet=True,
        )
        self.assertEqual(rc1, 0)
        self.assertTrue(sum1["ready"])
        self.assertEqual(sorted(p.name for p in clicks_dir.iterdir()), ["synthetic", "translated"])
        self.assertEqual(written1, [clicks_dir / "translated" / "syn_0001.translated.json"])
        self.assertTrue((clicks_dir / "synthetic" / "syn_0001.json").is_file())

        raw1 = load_json(clicks_dir / "synthetic" / "syn_0001.json")
        tr1 = load_json(clicks_dir / "translated" / "syn_0001.translated.json")
        self.assertEqual(raw1["id"], "SYN-0001")
        self.assertEqual(tr1["id"], "SYN-0001")
        self.assertEqual(list(tr1.keys()), EXPECTED_CLEAN_TRANSLATED_KEYS)
        self.assertNotIn("salient_bottleneck_hints", tr1["7_self_perception"])
        self.assertNotEqual(raw1["stratum"]["cell"], "natural")
        self.assertIn(raw1["stratum"]["stroke_severity"], ("mild", "moderate", "severe"))
        self.assertIn(raw1["stratum"]["cognitive_status"], ("mild_vci", "major_vci"))
        self.assertIn(raw1["stratum"]["phase"], ("subacute", "chronic"))
        if gen_profiles.has_full_evidence_generator():
            self.assertEqual(len(raw1["stratum"]["locks"]), 3)
            self.assertEqual(tr1["stratum"], raw1["stratum"])

        # Second click (--n 1) -> accumulates syn_0002 without overwriting syn_0001 or adding extra folders!
        rc2, written2, _ = one_bundle.generate_bundle(
            n=1, seed=20261216, out_dir=clicks_dir, persona_mode="local",
            config_path=cfg_file, quiet=True,
        )
        self.assertEqual(rc2, 0)
        self.assertEqual(written2, [clicks_dir / "translated" / "syn_0002.translated.json"])
        self.assertEqual(sorted(p.name for p in clicks_dir.iterdir()), ["synthetic", "translated"])

        # Third click (--n 2 with explicit --stratum mild_stroke_major_vci) -> accumulates syn_0003 and syn_0004!
        rc3, written3, _ = gen_profiles.generate_profiles(
            n=2, seed=77, out_dir=clicks_dir, stratum="mild_stroke_major_vci",
            persona_mode="local", config_path=cfg_file, quiet=True,
        )
        self.assertEqual(rc3, 0)
        self.assertEqual(
            [p.name for p in written3],
            ["syn_0003.translated.json", "syn_0004.translated.json"],
        )
        self.assertEqual(sorted(p.name for p in clicks_dir.iterdir()), ["synthetic", "translated"])
        self.assertEqual(
            sorted(p.name for p in (clicks_dir / "synthetic").iterdir()),
            ["syn_0001.json", "syn_0002.json", "syn_0003.json", "syn_0004.json"],
        )
        self.assertEqual(
            sorted(p.name for p in (clicks_dir / "translated").iterdir()),
            ["syn_0001.translated.json", "syn_0002.translated.json", "syn_0003.translated.json", "syn_0004.translated.json"],
        )
        if gen_profiles.has_full_evidence_generator():
            for name in ("syn_0003.translated.json", "syn_0004.translated.json"):
                td = load_json(clicks_dir / "translated" / name)
                self.assertEqual(td["stratum"]["stroke_severity"], "mild")
                self.assertEqual(td["stratum"]["cognitive_status"], "major_vci")
                self.assertTrue(td["stratum"]["cell"].startswith("mild_stroke_major_vci_"))

        # 4. Online dual-LLM mode into --out-dir creates ONLY synthetic/syn_0001.json and translated/syn_0001.translated.json!
        neutral_slots = {
            **SAMPLE_SLOTS,
            "4_daily_life_func.mobility_and_social_change":
                "Spends quiet mornings indoors and keeps family visits shorter when tired.",
            "4_daily_life_func.who_helps_and_how":
                "A family member checks in on clinic dates and helps with heavier errands.",
            "7_self_perception.biggest_worry":
                "Worries about losing everyday independence or putting extra strain on family.",
        }
        neutral_agenda = [
            "Keeping steady energy through the afternoon by pacing morning routines.",
            "Holding on to everyday independence without putting extra strain on family.",
        ]
        llm_dir = self.tmp / "llm_two_folders"
        mock = OpenAIStrictMockTransport([
            {k.rsplit(".", 1)[-1]: v for k, v in neutral_slots.items()},
            {"items": neutral_agenda},
        ])
        with clean_llm_env(OPENAI_API_KEY="translator-openai-test-token"):
            rc_llm, written_llm, summary_llm = gen_profiles.generate_profiles(
                n=1, seed=20261215, out_dir=llm_dir, persona_mode="llm", agenda_mode="llm",
                patients_only=True, config_path=cfg_file, transport=mock, quiet=True,
            )
        self.assertEqual(rc_llm, 0)
        self.assertEqual(sorted(p.name for p in llm_dir.iterdir()), ["synthetic", "translated"])
        self.assertEqual(written_llm, [llm_dir / "translated" / "syn_0001.translated.json"])
        self.assertTrue((llm_dir / "synthetic" / "syn_0001.json").is_file())
        self.assertEqual(summary_llm["api_calls"], 2)
        llm_doc = load_json(written_llm[0])
        self.assertEqual(list(llm_doc.keys()), EXPECTED_CLEAN_TRANSLATED_KEYS)
        self.assertNotIn("salient_bottleneck_hints", llm_doc["7_self_perception"])
        self.assertEqual(llm_doc["patient_agenda"]["items"], neutral_agenda)
        spliced_p, spliced_t = bundle.splice_scenario_prompts(
            FINALIZED_PATIENT_TEMPLATE, FINALIZED_THERAPIST_TEMPLATE, llm_doc
        )
        self.assertIn("## 3.8 Personal routines, experiences and interaction style (patient only)", spliced_p)
        self.assertNotIn("3.8", spliced_t)


if __name__ == "__main__":
    unittest.main()
