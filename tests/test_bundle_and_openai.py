"""Tests for per-patient clean JSON export (`psci_patient_profile/1.0`), Finalized Scenarios splicing,
native OpenAI API support / strict JSON Schemas, and standalone missing-file resilience.
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import shutil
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
from core import agenda, bundle, persona, renderer  # noqa: E402
from core.llm_reviewer import (DRAFT_SCHEMA, VERIFY_SCHEMA, EvidenceBank, LLMError,  # noqa: E402
                               _fallback_params, _load_yaml_params, to_openai_strict_schema,
                               validate_openai_strict_schema)
from core.translator import TranslationError, load_json, set_path  # noqa: E402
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
}

SAMPLE_AGENDA_ITEMS = [
    "Keeping steady energy through the afternoon by pacing morning errands.",
    "Holding on to everyday independence without putting extra strain on your husband.",
]

EXPECTED_PATIENT_TOP_KEYS = {
    "schema",
    "translator_version",
    "created_at_utc",
    "provider",
    "profile_id",
    "case_key",
    "replacement",
    "patient_agenda",
    "persona_patch",
    "section3",
    "translated_profile",
    "raw_profile",
    "hashes",
    "completeness",
}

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


class TestPerPatientJsonAndSplicing(unittest.TestCase):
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

    def test_single_patient_json_structure_and_patients_only_cleanup(self):
        raw_copy = copy.deepcopy(self.raw_profile)
        for k in SAMPLE_SLOTS:
            set_path(raw_copy, k, "")
        raw_file = self.tmp / "raw_one.json"
        raw_file.write_text(json.dumps(raw_copy), encoding="utf-8")

        patient_path = self.tmp / "single_out" / "syn_0001.json"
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
        # Scratch directory should have no leftover multi-folder artifacts or lock/checkpoint files.
        self.assertFalse(work_dir.exists())
        self.assertEqual(list(patient_path.parent.iterdir()), [patient_path])

        doc = load_json(patient_path)
        self.assertEqual(set(doc.keys()), EXPECTED_PATIENT_TOP_KEYS)
        self.assertEqual(doc["schema"], "psci_patient_profile/1.0")
        self.assertEqual(doc["provider"], "openai")
        self.assertEqual(doc["profile_id"], "SYN-0001")
        self.assertEqual(doc["case_key"], "syn_0001")
        self.assertNotIn("cases", doc)
        self.assertNotIn("cases", doc["completeness"])
        self.assertNotIn("profile_count", doc)
        self.assertNotIn("single_profile", doc)

        # Raw profile preserves empty Stage-1 narrative slots before completion; persona_patch holds the 9 completed slots.
        self.assertEqual(doc["raw_profile"]["7_self_perception"]["rehab_goal"], "")
        self.assertEqual(doc["persona_patch"]["patch"], SAMPLE_SLOTS)
        self.assertEqual(doc["patient_agenda"]["items"], SAMPLE_AGENDA_ITEMS)
        self.assertEqual(doc["patient_agenda"]["count"], 2)
        self.assertEqual(doc["patient_agenda"]["agenda_sha256"], doc["replacement"]["hashes"]["agenda_sha256"])
        self.assertTrue(doc["completeness"]["ready"])
        self.assertEqual(doc["completeness"]["id"], "SYN-0001")

    def test_exact_splicing_into_finalized_scenario_with_and_without_agenda_and_section38(self):
        prof_with_38 = copy.deepcopy(self.raw_profile)
        prof_with_38["persona_instantiation"] = {
            "daily_routine_and_habits": ["Checks the wall calendar after breakfast", "Takes a quiet rest after lunch."],
            "anchor_episode": "Paused on the stairs when carrying laundry and decided to ask for a hand.",
            "habitual_mindset": "Values keeping everyday routines tidy and unhurried.",
            "interpersonal_style": "Warm and courteous, preferring one plain question at a time.",
        }
        raw_file = self.tmp / "case38.json"
        raw_file.write_text(json.dumps(prof_with_38), encoding="utf-8")

        translator = cli.build_translator(self.config, "off")
        out_dir = self.tmp / "standard_out"
        summary = cli.run([str(raw_file)], out_dir, self.scenario, translator, quiet=True, persona_mode="check")
        self.assertTrue(summary["ready"])
        # Multi-patient translated_bundle.json must NEVER be written; instead patients/<case>.json is written.
        self.assertFalse((out_dir / "translated_bundle.json").exists())
        self.assertTrue((out_dir / "patients" / "syn_0001.json").is_file())

        doc = load_json(out_dir / "patients" / "syn_0001.json")
        self.assertEqual(doc["schema"], "psci_patient_profile/1.0")
        self.assertNotIn("cases", doc)
        rep = doc["replacement"]
        self.assertIn("## 3.1 Basic information (background for the role)", rep["patient_section3_markdown"])
        self.assertIn("## 3.4 Impact on daily life (patient only)", rep["patient_section3_markdown"])
        self.assertIn("## 3.8 Personal routines, experiences and interaction style (patient only)", rep["patient_section3_markdown"])
        self.assertIn("- Everyday rhythm: Checks the wall calendar after breakfast. Takes a quiet rest after lunch.", rep["patient_section3_markdown"])
        self.assertIn("- Recorded interval since the most recent stroke: 18 months.", rep["patient_section3_markdown"])

        # Therapist Section 3 has Finalized Scenarios intro and shared 3.1-3.3 only.
        self.assertIn("Clinical information available to the therapist.", rep["therapist_section3_markdown"])
        self.assertIn("## 3.1 Basic information\n\n-", rep["therapist_section3_markdown"])
        self.assertIn("## 3.3 Cognitive profile\n\n-", rep["therapist_section3_markdown"])
        for private_heading in ("## 3.4", "## 3.5", "## 3.6", "## 3.7", "## 3.8", "[Patient Agenda]"):
            self.assertNotIn(private_heading, rep["therapist_section3_markdown"])

        spliced_p, spliced_t = bundle.splice_scenario_prompts(
            FINALIZED_PATIENT_TEMPLATE, FINALIZED_THERAPIST_TEMPLATE, rep
        )
        self.assertNotIn("\r", spliced_p + spliced_t)
        self.assertNotIn("Old Placeholder", spliced_p + spliced_t)
        self.assertNotIn("Old placeholder agenda", spliced_p)
        # Non-profile sections (# 1, # 2, # 4 General rules, # 5) preserved intact
        self.assertEqual(spliced_p.split("# 3 Patient profile")[0], FINALIZED_PATIENT_TEMPLATE.split("# 3 Patient profile")[0])
        self.assertEqual(spliced_p.split("# 5 Session")[1], FINALIZED_PATIENT_TEMPLATE.split("# 5 Session")[1])
        self.assertEqual(spliced_t.split("# 3 Patient profile")[0], FINALIZED_THERAPIST_TEMPLATE.split("# 3 Patient profile")[0])
        self.assertEqual(spliced_t.split("# 4 Therapist rules")[1], FINALIZED_THERAPIST_TEMPLATE.split("# 4 Therapist rules")[1])
        self.assertTrue(spliced_t.splitlines()[-1].startswith("This is our last session."))

        manifest_hashes = bundle.compute_finalized_manifest_hashes(spliced_p, spliced_t)
        self.assertEqual(manifest_hashes["agenda_sha256"], rep["hashes"]["agenda_sha256"])

        # Also test splicing when agenda is empty (""): removes old [Patient Agenda] cleanly without double blank gaps.
        empty_rep = copy.deepcopy(rep)
        empty_rep["patient_agenda_markdown"] = ""
        spliced_no_ag, _ = bundle.splice_scenario_prompts(
            FINALIZED_PATIENT_TEMPLATE, FINALIZED_THERAPIST_TEMPLATE, empty_rep
        )
        self.assertNotIn("[Patient Agenda]", spliced_no_ag)
        self.assertNotIn("\n\n\n", spliced_no_ag)
        self.assertEqual(
            bundle.compute_finalized_manifest_hashes(spliced_no_ag, spliced_t)["agenda_sha256"],
            renderer.sha256_text(""),
        )

    def test_multi_patient_patients_only_outputs_separate_files_and_rejects_single_file_out(self):
        cases = test_fixtures.build_synthetic_profiles(3)
        raw_file = self.tmp / "three.json"
        raw_file.write_text(json.dumps({"profiles": cases}), encoding="utf-8")
        translator = cli.build_translator(self.config, "off")

        # Attempting to pack 3 patients into a single --patient-out / --bundle-out file is rejected immediately.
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
        self.assertEqual(sorted(p.name for p in out_dir.iterdir()), ["syn_0001.json", "syn_0002.json", "syn_0003.json"])

        for expected_id, expected_case in (("SYN-0001", "syn_0001"), ("SYN-0002", "syn_0002"), ("SYN-0003", "syn_0003")):
            doc = load_json(out_dir / f"{expected_case}.json")
            self.assertEqual(set(doc.keys()), EXPECTED_PATIENT_TOP_KEYS)
            self.assertEqual(doc["schema"], "psci_patient_profile/1.0")
            self.assertEqual(doc["profile_id"], expected_id)
            self.assertEqual(doc["case_key"], expected_case)
            self.assertNotIn("cases", doc)
            self.assertIn("# 3 Patient profile", doc["replacement"]["patient_section3_markdown"])

    def test_patients_only_interrupted_llm_run_resumes_and_leaves_only_clean_patient_files(self):
        cases = test_fixtures.build_synthetic_profiles(2)
        for c in cases:
            for k in SAMPLE_SLOTS:
                set_path(c, k, "")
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

        # First run succeeds on case 1, then hits fatal HTTP 401 on case 2.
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
        self.assertFalse((out_dir / "syn_0001.json").exists())

        # Second run with --resume finishes case 2 without re-requesting case 1 and cleans up checkpoint/progress/lock!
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
        self.assertEqual(sorted(p.name for p in out_dir.iterdir()), ["syn_0001.json", "syn_0002.json"])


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

        # 1. Only OPENROUTER_API_KEY in sim.env -> selects OpenRouter with minimax/qwen defaults.
        env_sim.write_text("OPENROUTER_API_KEY=translator-openrouter-test-token\n", encoding="utf-8")
        with clean_llm_env():
            prov, llm_cfg, key = cli.resolve_llm_config(cfg)
            self.assertEqual(prov, "openrouter")
            self.assertEqual(key, "translator-openrouter-test-token")
            self.assertEqual(llm_cfg["drafter_model"], "minimax/minimax-m4")

        # 2. Add OPENAI_API_KEY + OPENAI_MODEL in root .env -> automatically prioritizes OpenAI.
        env_root.write_text("OPENAI_API_KEY=translator-openai-test-token\nOPENAI_MODEL=gpt-4o-2024-11-20\n", encoding="utf-8")
        with clean_llm_env():
            prov, llm_cfg, key = cli.resolve_llm_config(cfg)
            self.assertEqual(prov, "openai")
            self.assertEqual(key, "translator-openai-test-token")
            self.assertEqual(llm_cfg["base_url"], "https://api.openai.com/v1/chat/completions")
            self.assertEqual(llm_cfg["drafter_model"], "gpt-4o-2024-11-20")
            self.assertEqual(llm_cfg["verifier_model"], "gpt-4o-2024-11-20")

            # Explicit --provider openrouter still selects OpenRouter when requested.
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
        out_patient = self.tmp / "openai_e2e_syn_0001.json"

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
        self.assertEqual(patient_doc["schema"], "psci_patient_profile/1.0")
        self.assertNotIn("cases", patient_doc)


class TestMissingEvidenceBankAndOneClickTool(unittest.TestCase):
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

    def test_generate_profiles_single_and_multi_patient_files_and_collision_safety(self):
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

        # 2. Reject --out (single file) when --n > 1 so multiple patients can never be stuffed into one file!
        with self.assertRaisesRegex(ValueError, "--out is for a single patient"):
            gen_profiles.generate_profiles(
                n=3, seed=42, out=self.tmp / "bad_multi.json",
                persona_mode="local", config_path=cfg_file, quiet=True,
            )

        # 3. --n 1 into --out-dir: first run creates syn_0001.json; second run preserves syn_0001.json and creates syn_0001_seed*.json!
        clicks_dir = self.tmp / "repeated_clicks"
        rc1, written1, sum1 = gen_profiles.generate_profiles(
            n=1, seed=20261215, out_dir=clicks_dir, persona_mode="local",
            config_path=cfg_file, quiet=True,
        )
        self.assertEqual(rc1, 0)
        self.assertEqual(len(written1), 1)
        self.assertEqual(written1[0], clicks_dir / "syn_0001.json")
        self.assertTrue(sum1["ready"])
        doc1 = load_json(written1[0])
        self.assertEqual(doc1["schema"], "psci_patient_profile/1.0")
        self.assertEqual(doc1["profile_id"], "SYN-0001")
        self.assertNotIn("cases", doc1)
        self.assertIn("# 3 Patient profile", doc1["replacement"]["patient_section3_markdown"])

        rc2, written2, _ = one_bundle.generate_bundle(
            n=1, seed=20261216, out_dir=clicks_dir, persona_mode="local",
            config_path=cfg_file, quiet=True,
        )
        self.assertEqual(rc2, 0)
        self.assertEqual(len(written2), 1)
        self.assertNotEqual(written2[0], written1[0])
        self.assertTrue(written2[0].name.startswith("syn_0001_seed20261216_"))
        self.assertTrue(written1[0].is_file())
        self.assertTrue(written2[0].is_file())

        # 4. --n 3 into an explicit empty --out-dir produces ONLY syn_0001.json, syn_0002.json, syn_0003.json!
        batch3_dir = self.tmp / "clean_batch_3"
        rc3, written3, sum3 = gen_profiles.generate_profiles(
            n=3, seed=20261215, out_dir=batch3_dir, persona_mode="local",
            where=["stroke.phase=chronic"], config_path=cfg_file, quiet=True,
        )
        self.assertEqual(rc3, 0)
        self.assertTrue(sum3["ready"])
        self.assertEqual([p.name for p in written3], ["syn_0001.json", "syn_0002.json", "syn_0003.json"])
        self.assertEqual(sorted(p.name for p in batch3_dir.iterdir()), ["syn_0001.json", "syn_0002.json", "syn_0003.json"])
        for idx, pfile in enumerate(written3, 1):
            pdoc = load_json(pfile)
            self.assertEqual(set(pdoc.keys()), EXPECTED_PATIENT_TOP_KEYS)
            self.assertEqual(pdoc["schema"], "psci_patient_profile/1.0")
            self.assertEqual(pdoc["profile_id"], f"SYN-000{idx}")
            self.assertEqual(pdoc["case_key"], f"syn_000{idx}")
            self.assertNotIn("cases", pdoc)
            self.assertEqual(pdoc["raw_profile"]["2_stroke_severity_course"]["phase"], "chronic")
            spliced_p, spliced_t = bundle.splice_scenario_prompts(
                FINALIZED_PATIENT_TEMPLATE, FINALIZED_THERAPIST_TEMPLATE, pdoc["replacement"]
            )
            self.assertIn(f"Case SYN-000{idx}", spliced_p)
            self.assertIn(f"Case SYN-000{idx}", spliced_t)

        # 5. --n 2 into a NON-EMPTY --out-dir creates batch_<stamp>_seed<seed>/ containing ONLY syn_0001.json, syn_0002.json!
        rc_sub, written_sub, _ = gen_profiles.generate_profiles(
            n=2, seed=77, out_dir=clicks_dir, persona_mode="local",
            config_path=cfg_file, quiet=True,
        )
        self.assertEqual(rc_sub, 0)
        self.assertEqual([p.name for p in written_sub], ["syn_0001.json", "syn_0002.json"])
        sub_folder = written_sub[0].parent
        self.assertEqual(sub_folder.parent, clicks_dir)
        self.assertTrue(sub_folder.name.startswith("batch_"))
        self.assertEqual(sorted(p.name for p in sub_folder.iterdir()), ["syn_0001.json", "syn_0002.json"])

        # 6. Online dual-LLM mode with mock OpenAI transport produces 1 clean JSON file per patient.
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
        llm_out = self.tmp / "llm_syn_0001.json"
        mock = OpenAIStrictMockTransport([
            {k.rsplit(".", 1)[-1]: v for k, v in neutral_slots.items()},
            {"items": neutral_agenda},
        ])
        with clean_llm_env(OPENAI_API_KEY="translator-openai-test-token"):
            rc_llm, written_llm, summary_llm = gen_profiles.generate_profiles(
                n=1, seed=20261215, out=llm_out, persona_mode="llm", agenda_mode="llm",
                patients_only=True, config_path=cfg_file, transport=mock, quiet=True,
            )
        self.assertEqual(rc_llm, 0)
        self.assertEqual(written_llm, [llm_out])
        self.assertTrue(llm_out.is_file())
        self.assertEqual(summary_llm["api_calls"], 2)
        llm_doc = load_json(llm_out)
        self.assertEqual(llm_doc["schema"], "psci_patient_profile/1.0")
        self.assertEqual(llm_doc["provider"], "openai")
        self.assertEqual(llm_doc["patient_agenda"]["items"], neutral_agenda)
        self.assertNotIn("cases", llm_doc)


if __name__ == "__main__":
    unittest.main()
