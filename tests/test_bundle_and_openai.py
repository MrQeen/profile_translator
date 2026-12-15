"""Tests for consolidated single-JSON bundle export, Finalized Scenarios splicing,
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
from core import agenda, bundle, persona, renderer  # noqa: E402
from core.llm_reviewer import (DRAFT_SCHEMA, VERIFY_SCHEMA, EvidenceBank, OpenRouterClient,  # noqa: E402
                               _fallback_params, _load_yaml_params, to_openai_strict_schema,
                               validate_openai_strict_schema)
from core.translator import load_json, set_path  # noqa: E402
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
        return {
            "choices": [{"message": {"content": json.dumps(body, ensure_ascii=False)}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 45},
        }


class TestConsolidatedBundleAndSplicing(unittest.TestCase):
    def setUp(self):
        self.tmp_ctx = tempfile.TemporaryDirectory(prefix="pt_bundle_test_")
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

    def test_single_case_bundle_structure_and_single_json_only_cleanup(self):
        raw_copy = copy.deepcopy(self.raw_profile)
        for k in SAMPLE_SLOTS:
            set_path(raw_copy, k, "")
        raw_file = self.tmp / "raw_one.json"
        raw_file.write_text(json.dumps(raw_copy), encoding="utf-8")

        bundle_path = self.tmp / "single_out" / "syn_0001_clean.json"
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
                bundle_out=bundle_path,
                single_json_only=True,
            )

        self.assertTrue(summary["ready"])
        self.assertTrue(bundle_path.is_file())
        # Scratch directory should have no leftover multi-folder artifacts or lock/checkpoint files.
        self.assertFalse(work_dir.exists())
        self.assertEqual(list(bundle_path.parent.iterdir()), [bundle_path])

        doc = load_json(bundle_path)
        self.assertEqual(doc["schema"], "psci_profile_bundle/1.0")
        self.assertEqual(doc["provider"], "openai")
        self.assertEqual(doc["profile_count"], 1)
        self.assertTrue(doc["single_profile"])
        self.assertEqual(doc["profile_id"], "SYN-0001")
        self.assertEqual(doc["case_key"], "syn_0001")
        self.assertEqual(len(doc["cases"]), 1)

        for top_key in (
            "profile_id", "case_key", "replacement", "patient_agenda", "persona_patch",
            "section3", "translated_profile", "raw_profile", "hashes", "completeness", "usage",
        ):
            self.assertIn(top_key, doc)

        # Raw profile preserves empty Stage-1 narrative slots before completion; persona_patch holds the 9 completed slots.
        self.assertEqual(doc["raw_profile"]["7_self_perception"]["rehab_goal"], "")
        self.assertEqual(doc["persona_patch"]["patch"], SAMPLE_SLOTS)
        self.assertEqual(doc["patient_agenda"]["items"], SAMPLE_AGENDA_ITEMS)
        self.assertEqual(doc["patient_agenda"]["count"], 2)
        self.assertEqual(doc["patient_agenda"]["agenda_sha256"], doc["replacement"]["hashes"]["agenda_sha256"])
        self.assertEqual(doc["usage"]["api_calls"], 2)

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
        self.assertTrue((out_dir / "translated_bundle.json").is_file())

        doc = load_json(out_dir / "translated_bundle.json")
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

    def test_multi_case_bundle_batch_iteration(self):
        cases = test_fixtures.build_synthetic_profiles(2)
        raw_file = self.tmp / "two.json"
        raw_file.write_text(json.dumps({"profiles": cases}), encoding="utf-8")
        translator = cli.build_translator(self.config, "off")
        out_bundle = self.tmp / "batch2.bundle.json"
        summary = cli.run(
            [str(raw_file)],
            self.tmp / "work2",
            self.scenario,
            translator,
            quiet=True,
            persona_mode="local",
            bundle_out=out_bundle,
            single_json_only=True,
        )
        self.assertTrue(summary["ready"])
        doc = load_json(out_bundle)
        self.assertEqual(doc["profile_count"], 2)
        self.assertFalse(doc["single_profile"])
        self.assertNotIn("replacement", doc)
        self.assertEqual([c["profile_id"] for c in doc["cases"]], ["SYN-0001", "SYN-0002"])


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
        out_bundle = self.tmp / "openai_e2e.bundle.json"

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
                    bundle_out=out_bundle,
                    single_json_only=True,
                )

        self.assertTrue(summary["ready"])
        self.assertEqual([c[0] for c in mock.calls], ["persona_fill", "sp_phrase_draft", "sp_phrase_review", "patient_agenda"])
        self.assertIn("Total OpenAI cost:", buf.getvalue())
        saved_entry = load_json(dict_copy)["entries"]["6_communication.turn_length"]["extended_connected_turns"]
        self.assertEqual(saved_entry["source"], "openai_self_review")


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

    def test_generate_one_bundle_local_and_mock_openai_and_missing_key_message(self):
        # 1. Missing key in online mode gives friendly error and exit code 2 before spawning generator.
        cfg_file = self.tmp / "cfg.json"
        cfg = cli.load_config()
        cfg["paths"]["env_files"] = []
        cfg_file.write_text(json.dumps(cfg), encoding="utf-8")
        err_buf = io.StringIO()
        with clean_llm_env(), contextlib.redirect_stderr(err_buf):
            rc, path, _ = one_bundle.generate_bundle(
                n=1, seed=42, out=self.tmp / "should_not_exist.json",
                persona_mode="llm", config_path=cfg_file, quiet=True,
            )
        self.assertEqual(rc, 2)
        self.assertIsNone(path)
        self.assertIn("OPENAI_API_KEY", err_buf.getvalue())
        self.assertFalse((self.tmp / "should_not_exist.json").exists())

        # 2. Offline --persona-mode local produces a single consolidated JSON file end-to-end.
        local_out = self.tmp / "local_one.json"
        rc_local, written_local, summary_local = one_bundle.generate_bundle(
            n=1, seed=20261215, out=local_out, persona_mode="local",
            bundle_only=True, config_path=cfg_file, quiet=True,
        )
        self.assertEqual(rc_local, 0)
        self.assertEqual(written_local, local_out)
        self.assertTrue(local_out.is_file())
        self.assertTrue(summary_local["ready"])
        local_doc = load_json(local_out)
        self.assertEqual(local_doc["schema"], "psci_profile_bundle/1.0")
        self.assertEqual(local_doc["profile_count"], 1)
        self.assertIn("# 3 Patient profile", local_doc["replacement"]["patient_section3_markdown"])

        # 3. Online dual-LLM mode with mock OpenAI transport produces one consolidated JSON file cleanly.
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
        llm_out = self.tmp / "llm_one.json"
        mock = OpenAIStrictMockTransport([
            {k.rsplit(".", 1)[-1]: v for k, v in neutral_slots.items()},
            {"items": neutral_agenda},
        ])
        with clean_llm_env(OPENAI_API_KEY="translator-openai-test-token"):
            rc_llm, written_llm, summary_llm = one_bundle.generate_bundle(
                n=1, seed=20261215, out=llm_out, persona_mode="llm", agenda_mode="llm",
                bundle_only=True, config_path=cfg_file, transport=mock, quiet=True,
            )
        self.assertEqual(rc_llm, 0)
        self.assertEqual(written_llm, llm_out)
        self.assertTrue(llm_out.is_file())
        self.assertEqual(summary_llm["api_calls"], 2)
        llm_doc = load_json(llm_out)
        self.assertEqual(llm_doc["provider"], "openai")
        self.assertEqual(llm_doc["patient_agenda"]["items"], neutral_agenda)

        # 4. Also verify against a public-repo-style generator script (no evidence_bank.yaml, strict CLI flags).
        pub_gen_dir = self.tmp / "public_gen"
        pub_gen_dir.mkdir()
        pub_gen_script = pub_gen_dir / "synthetic.py"
        sample_json = json.dumps(test_fixtures.build_synthetic_profiles(1)[0])
        pub_gen_script.write_text(
            "import argparse, json\n"
            "from pathlib import Path\n"
            "ap = argparse.ArgumentParser()\n"
            "ap.add_argument('--n', type=int, default=1)\n"
            "ap.add_argument('--seed', type=int, default=42)\n"
            "ap.add_argument('--out', type=Path, required=True)\n"
            "args = ap.parse_args()\n"
            f"prof = json.loads({sample_json!r})\n"
            "args.out.parent.mkdir(parents=True, exist_ok=True)\n"
            "args.out.write_text(json.dumps({'profiles': [prof]}), encoding='utf-8')\n",
            encoding="utf-8",
        )
        pub_out = self.tmp / "public_gen_bundle.json"
        mock_pub = OpenAIStrictMockTransport([
            {k.rsplit(".", 1)[-1]: v for k, v in SAMPLE_SLOTS.items()},
            {"items": SAMPLE_AGENDA_ITEMS},
        ])
        with clean_llm_env(OPENAI_API_KEY="translator-openai-test-token"):
            rc_pub, written_pub, _ = one_bundle.generate_bundle(
                n=1, seed=99, out=pub_out, persona_mode="llm", agenda_mode="llm",
                bundle_only=True, config_path=cfg_file, generator_script=pub_gen_script,
                transport=mock_pub, quiet=True,
            )
        self.assertEqual(rc_pub, 0)
        self.assertEqual(written_pub, pub_out)
        self.assertEqual(load_json(pub_out)["profile_id"], "SYN-0001")


if __name__ == "__main__":
    unittest.main()
