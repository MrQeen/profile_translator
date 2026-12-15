"""Offline tests for the thirteen mandatory personal narrative fields (including Section 3.8) in batch translation."""
from __future__ import annotations

import copy
import io
import json
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

MODULE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE))
sys.path.insert(0, str(MODULE / "tests"))

import translate as cli  # noqa: E402
from core.llm_reviewer import LLMError  # noqa: E402
from core.translator import get_path, load_json, set_path  # noqa: E402
import fixtures as test_fixtures  # noqa: E402

SCHEMA = "acl_sp_manual_6_seeds/1.0"
WORK = "1_basic_info.pre_stroke_work_and_roles"
COMPLAINT = "7_self_perception.own_words_main_complaint"
GOAL = "7_self_perception.rehab_goal"
LEGACY_9_SLOTS = {
    WORK: "He repaired bicycles in a small workshop before retiring.",
    "2_stroke_severity_course.residual_physical_problems": "His speech sounds less clear when he speaks quickly.",
    "4_daily_life_func.mobility_and_social_change": "He still walks to the market but chats less with the stallholders.",
    "4_daily_life_func.who_helps_and_how": "His wife manages his medicines and reminds him what to buy.",
    "5_emotion_associated.personality_or_behaviour_change": "He remains calm and enjoys a quiet joke at home.",
    COMPLAINT: "He says people sometimes have trouble making out his words.",
    "7_self_perception.biggest_worry": "He worries that people at the market may misunderstand him.",
    GOAL: "He would like to chat with the fishmonger again.",
    "7_self_perception.strategies_in_use": "He slows down and repeats a word if someone looks puzzled.",
}
SECTION38_SLOTS = {
    "8_personal_routines_and_style.everyday_rhythm":
        "He wakes early for tea and a short market walk, then rests quietly at home after lunch.",
    "8_personal_routines_and_style.familiar_moment":
        "Last week at the fish stall he paused when a price query came out slurred and repeated it slowly.",
    "8_personal_routines_and_style.habitual_outlook":
        "He values keeping a steady morning timetable and managing familiar errands without fuss.",
    "8_personal_routines_and_style.interpersonal_style":
        "He is courteous and good-humoured, opening up when given unhurried time to finish his point.",
}
SLOTS = {**LEGACY_9_SLOTS, **SECTION38_SLOTS}


class PersonaTransport:
    """Scripted structured responses with a known charge for every attempt."""

    def __init__(self, *responses, on_request=None):
        self.responses = iter(responses)
        self.on_request = on_request
        self.requests = []
        self.messages = []
        self.payloads = []

    def __call__(self, url, headers, payload, timeout):
        self.requests.append(payload["response_format"])
        self.messages.append(payload["messages"])
        self.payloads.append(payload)
        if self.on_request:
            self.on_request(len(self.requests))
        body = next(self.responses)
        if isinstance(body, BaseException):
            raise body
        return {"choices": [{"message": {"content": json.dumps(body)}}],
                "usage": {"prompt_tokens": 73, "completion_tokens": 31, "cost": 0.002}}


class TestPersonaCompletion(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.config = cli.load_config()
        self.config["paths"]["env_files"] = []
        self.config["openrouter"].update(api_key_env="PERSONA_TEST_KEY", max_repair_rounds=1,
                                         drafter_model="mock/strict", drafter_reasoning_effort="max")
        self.scenario = cli.load_scenario("check_in_general", self.config)
        self.dictionary = self.tmp / "dictionary.json"
        shutil.copyfile(MODULE / "spec/clinical_sp_dictionary.json", self.dictionary)
        self.before = self.dictionary.read_bytes()
        samples = MODULE.parent / "synthetic_profile_generator" / "output" / "profile"
        sample_files = sorted(samples.glob("*_SYN-0001_*.json")) if samples.is_dir() else []
        self.source = load_json(sample_files[0]) if sample_files else test_fixtures.build_synthetic_profiles(1)[0]
        for field in LEGACY_9_SLOTS:
            set_path(self.source, field, "")
        self.source.pop("persona_instantiation", None)
        self.source.pop("8_personal_routines_and_style", None)
        self.source["1_basic_info"].pop("name", None)
        self.source["1_basic_info"].pop("preferred_name", None)
        self.out = self.tmp / "out"

    def tearDown(self):
        self.assertEqual(self.dictionary.read_bytes(), self.before)

    def complete(self, pid="SYN-0001"):
        item = copy.deepcopy(self.source)
        item["id"] = pid
        for field, text in SLOTS.items():
            set_path(item, field, text)
        return item

    def write_patches(self, pid, fields):
        path = self.tmp / "manual.json"
        content = {"schema": SCHEMA, "profiles": [{"id": pid, "patch": fields}]}
        path.write_text(json.dumps(content), encoding="utf-8")
        return path

    def translate(self, cases, mode="check", *, patches=None, mock=None, resume=False, quiet=True):
        src = self.tmp / "input.json"
        src.write_text(json.dumps({"profiles": cases}), encoding="utf-8")
        original = src.read_bytes()
        with patch.dict("os.environ", {"PERSONA_TEST_KEY": "offline-test-only"}), \
                patch("socket.socket.connect", side_effect=AssertionError("unexpected network access")):
            translator = cli.build_translator(self.config, "auto" if mock else "off",
                                              transport=mock, dictionary_path=self.dictionary)
            summary = cli.run([str(src)], self.out, self.scenario, translator, persona_mode=mode,
                              patches_path=patches, quiet=quiet, emit_instances=True, resume=resume)
        self.assertEqual(src.read_bytes(), original)
        report = load_json(self.out / "completeness_report.json")
        self.assertIs(report["ready"], summary["ready"])
        return summary

    def assert_no_exports(self):
        for directory in ("translated_profiles", "section3", "instances"):
            self.assertFalse(any((self.out / directory).rglob("*.*")), directory)

    def test_any_single_missing_slot_blocks_batch_even_if_first_case_passes(self):
        for index, blank in enumerate(("", "   ", None, "deleted")):
            with self.subTest(blank=blank):
                self.out = self.tmp / str(index)
                case = self.complete("SYN-0002")
                if blank == "deleted":
                    del case["7_self_perception"]["rehab_goal"]
                else:
                    set_path(case, GOAL, blank)
                result = self.translate([self.complete(), case])
                self.assertFalse(result["ready"])
                self.assert_no_exports()

    def test_llm_fills_only_gaps_then_patches_can_be_reused_without_model(self):
        first = self.complete()
        first["1_basic_info"]["name"] = "Example Private Name"
        set_path(first, WORK, "He used to repair watches in a market stall.")
        set_path(first, COMPLAINT, "  ")
        set_path(first, GOAL, None)
        del first["4_daily_life_func"]["who_helps_and_how"]
        manual = self.write_patches(first["id"], {COMPLAINT: SLOTS[COMPLAINT]})
        mock = PersonaTransport({"rehab_goal": SLOTS[GOAL],
                                 "who_helps_and_how": SLOTS["4_daily_life_func.who_helps_and_how"]})
        result = self.translate([first], "llm", patches=manual, mock=mock)
        self.assertTrue(result["ready"])
        self.assertEqual(len(mock.requests), 1)
        sent = json.dumps(mock.messages)
        for token in ("Example Private Name", "SYN-0001", "repair watches", SLOTS[COMPLAINT],
                      "salient_bottleneck_hints"):
            self.assertNotIn(token, sent)
        self.assertEqual(mock.requests[0]["type"], "json_schema")
        request = mock.requests[0]["json_schema"]
        self.assertEqual(request["name"], "persona_fill")
        self.assertEqual(set(request["schema"]["properties"]), {"rehab_goal", "who_helps_and_how"})
        self.assertEqual(mock.payloads[0]["model"], "mock/strict")
        self.assertEqual(mock.payloads[0]["reasoning"], {"effort": "max"})
        usage = load_json(self.out / "usage_summary.json")
        self.assertEqual((usage["api_calls"], usage["prompt_tokens"], usage["completion_tokens"]), (1, 73, 31))
        self.assertAlmostEqual(usage["cost_usd"], 0.002)
        saved = self.out / "persona_patches.json"
        expected = {**SLOTS, WORK: get_path(first, WORK)}
        bundle = load_json(saved)
        self.assertEqual(bundle["schema"], SCHEMA)
        self.assertEqual(len(bundle["profiles"]), 1)
        self.assertEqual(bundle["profiles"][0]["patch"], expected)
        self.out = self.tmp / "replay"
        replay = self.translate([self.source], patches=saved)
        self.assertTrue(replay["ready"])
        self.assertEqual(replay["api_calls"], 0)
        translated = load_json(self.out / "translated_profiles" / "syn_0001.translated.json")
        role_dir = self.out / "instances" / "syn_0001"
        patient = (role_dir / "patient.txt").read_text(encoding="utf-8")
        therapist = (role_dir / "therapist.txt").read_text(encoding="utf-8")
        for path, value in expected.items():
            self.assertEqual(get_path(translated, path), value)
            self.assertIn(value, patient)
            self.assertEqual(value in therapist, path.startswith(("1_", "2_")), path)

    def test_fully_blank_case_requests_all_thirteen_fields_and_no_name(self):
        response = {k.split(".")[-1]: v for k, v in SLOTS.items()}
        self.assertEqual(len(response), 13)
        mock = PersonaTransport(response)
        result = self.translate([self.source], "llm", mock=mock)
        self.assertTrue(result["ready"])
        self.assertEqual(len(mock.requests), 1)
        self.assertEqual(set(mock.requests[0]["json_schema"]["schema"]["properties"]), set(response))
        sec3 = load_json(self.out / "section3" / "syn_0001.section3.json")
        sec38 = next(s for s in sec3["sections"] if s["id"] == "3.8")
        self.assertEqual(sec38["audience"], "patient_only")
        self.assertEqual(
            [item["label"] for item in sec38["items"]],
            ["Everyday rhythm", "A familiar moment", "Habitual outlook", "Interpersonal style"],
        )

    def test_missing_any_section38_slot_blocks_formal_export(self):
        for idx, key38 in enumerate(SECTION38_SLOTS):
            with self.subTest(key38=key38):
                self.out = self.tmp / f"missing_38_{idx}"
                case = self.complete()
                set_path(case, key38, "")
                result = self.translate([case], "check")
                self.assertFalse(result["ready"])
                self.assert_no_exports()
                report = load_json(self.out / "completeness_report.json")
                self.assertEqual(report["cases"][0]["missing_after"], [key38])

    def test_legacy_9_key_patch_backward_compatibility_and_filling_section38(self):
        legacy_patch = self.write_patches(self.source["id"], LEGACY_9_SLOTS)

        # 1. check mode accepts the 9-key patch and reports the 4 missing Section 3.8 slots.
        self.out = self.tmp / "legacy9_check"
        check_res = self.translate([self.source], "check", patches=legacy_patch)
        self.assertFalse(check_res["ready"])
        self.assertEqual(check_res["missing_after"], 4)
        check_rep = load_json(self.out / "completeness_report.json")
        self.assertEqual(check_rep["filled_from_patch"], 9)
        self.assertEqual(set(check_rep["cases"][0]["missing_after"]), set(SECTION38_SLOTS))
        self.assert_no_exports()

        # 2. local mode preserves the 9 patched fields verbatim and fills only the 4 missing Section 3.8 fields.
        self.out = self.tmp / "legacy9_local"
        local_res = self.translate([self.source], "local", patches=legacy_patch)
        self.assertTrue(local_res["ready"])
        self.assertEqual(local_res["filled_locally"], 4)
        self.assertEqual(local_res["missing_after"], 0)
        exported_local_patch = load_json(self.out / "persona_patches.json")["profiles"][0]["patch"]
        self.assertEqual(set(exported_local_patch), set(SLOTS))
        for k9, v9 in LEGACY_9_SLOTS.items():
            self.assertEqual(exported_local_patch[k9], v9)
        for k38 in SECTION38_SLOTS:
            self.assertTrue(exported_local_patch[k38].strip())

        # 3. llm mode requests ONLY the 4 missing Section 3.8 fields on top of the 9-key patch.
        self.out = self.tmp / "legacy9_llm"
        sec38_payload = {k.split(".")[-1]: v for k, v in SECTION38_SLOTS.items()}
        mock = PersonaTransport(sec38_payload)
        llm_res = self.translate([self.source], "llm", patches=legacy_patch, mock=mock)
        self.assertTrue(llm_res["ready"])
        self.assertEqual(len(mock.requests), 1)
        self.assertEqual(
            set(mock.requests[0]["json_schema"]["schema"]["properties"]),
            {"everyday_rhythm", "familiar_moment", "habitual_outlook", "interpersonal_style"},
        )
        exported_llm_patch = load_json(self.out / "persona_patches.json")["profiles"][0]["patch"]
        self.assertEqual(exported_llm_patch, SLOTS)

        # 4. Legacy persona_instantiation.* patch keys are also auto-mapped cleanly to 8_personal_routines_and_style.*.
        self.out = self.tmp / "legacy_pi_keys_patch"
        legacy_pi_patch = self.write_patches(self.source["id"], {
            **LEGACY_9_SLOTS,
            "persona_instantiation.daily_routine_and_habits": SECTION38_SLOTS["8_personal_routines_and_style.everyday_rhythm"],
            "persona_instantiation.anchor_episode": SECTION38_SLOTS["8_personal_routines_and_style.familiar_moment"],
            "persona_instantiation.habitual_mindset": SECTION38_SLOTS["8_personal_routines_and_style.habitual_outlook"],
            "persona_instantiation.interpersonal_style": SECTION38_SLOTS["8_personal_routines_and_style.interpersonal_style"],
        })
        pi_res = self.translate([self.source], "check", patches=legacy_pi_patch)
        self.assertTrue(pi_res["ready"])

    def test_existing_list_daily_routine_normalized_without_discarding_prose(self):
        case = self.complete()
        case.pop("8_personal_routines_and_style", None)
        case["persona_instantiation"] = {
            "daily_routine_and_habits": [
                "Wakes early for tea and simple stretching",
                "Takes a quiet rest after lunch.",
            ],
            "anchor_episode": SECTION38_SLOTS["8_personal_routines_and_style.familiar_moment"],
            "habitual_mindset": SECTION38_SLOTS["8_personal_routines_and_style.habitual_outlook"],
            "interpersonal_style": SECTION38_SLOTS["8_personal_routines_and_style.interpersonal_style"],
        }
        result = self.translate([case], "check")
        self.assertTrue(result["ready"])
        expected_rhythm = "Wakes early for tea and simple stretching. Takes a quiet rest after lunch."
        tr = load_json(self.out / "translated_profiles" / "syn_0001.translated.json")
        self.assertNotIn("persona_instantiation", tr)
        self.assertNotIn("salient_bottleneck_hints", tr["7_self_perception"])
        self.assertEqual(tr["8_personal_routines_and_style"]["everyday_rhythm"], expected_rhythm)
        patient_txt = (self.out / "instances" / "syn_0001" / "patient.txt").read_text(encoding="utf-8")
        therapist_txt = (self.out / "instances" / "syn_0001" / "therapist.txt").read_text(encoding="utf-8")
        self.assertIn(f"- Everyday rhythm: {expected_rhythm}", patient_txt)
        self.assertNotIn(expected_rhythm, therapist_txt)

    def test_minimax_prompt_has_schema_and_local_validation_rejects_wrong_response(self):
        self.config["openrouter"].update(drafter_model="minimax/minimax-m4", drafter_reasoning_effort="max")
        response = {k.split(".")[-1]: v for k, v in SLOTS.items()}
        # JSON mode can return any object. Extra fields must never reach the profile.
        mock = PersonaTransport({**response, "mrs_current": "0"}, response)
        self.assertTrue(self.translate([self.source], "llm", mock=mock)["ready"])
        self.assertEqual(len(mock.payloads), 2)
        for payload in mock.payloads:
            self.assertEqual(payload["model"], "minimax/minimax-m4")
            self.assertEqual(payload["reasoning"], {"effort": "max"})
            self.assertEqual(payload["response_format"], {"type": "json_object"})
            message = payload["messages"][-1]
            self.assertEqual(message["role"], "user")
            task = json.loads(message["content"])
            self.assertIn("JSON", task["instruction"].upper())
            self.assertEqual(task["name"], "persona_fill")
            self.assertEqual(set(task["schema"]["required"]), set(response))
            self.assertEqual(set(task["schema"]["properties"]), set(response))
            self.assertFalse(task["schema"]["additionalProperties"])
        result = load_json(self.out / "persona_patches.json")["profiles"][0]
        self.assertEqual(result["patch"], SLOTS)

    def test_qwen_retains_strict_schema_and_reasoning_effort(self):
        self.config["openrouter"].update(drafter_model="qwen/qwen4-max", drafter_reasoning_effort="xhigh")
        response = {k.split(".")[-1]: v for k, v in SLOTS.items()}
        mock = PersonaTransport(response)
        self.assertTrue(self.translate([self.source], "llm", mock=mock)["ready"])
        self.assertEqual(len(mock.payloads), 1)
        self.assertEqual(mock.payloads[0]["model"], "qwen/qwen4-max")
        self.assertEqual(mock.payloads[0]["reasoning"], {"effort": "xhigh"})
        self.assertEqual(mock.requests[0]["type"], "json_schema")
        schema = mock.requests[0]["json_schema"]
        self.assertTrue(schema["strict"])
        self.assertFalse(schema["schema"]["additionalProperties"])
        self.assertEqual(set(schema["schema"]["required"]), set(response))

    def _cases_for_resume(self):
        cases = []
        for i, path in enumerate((GOAL, COMPLAINT, WORK), 1):
            item = self.complete(f"SYN-{i:04d}")
            set_path(item, path, "")
            cases.append(item)
        return cases

    def test_http_errors_stop_immediately_and_replay_skips_saved_cases(self):
        cases = self._cases_for_resume()
        for code in (401, 402, 404):
            with self.subTest(code=code):
                self.out = self.tmp / f"stop_{code}"
                first_run = PersonaTransport({"rehab_goal": SLOTS[GOAL]},
                                             LLMError(f"HTTP {code}", status_code=code))
                stderr = io.StringIO()
                with redirect_stderr(stderr):
                    summary = self.translate(cases, "llm", mock=first_run, quiet=False)
                self.assertFalse(summary["ready"])
                self.assertEqual(len(first_run.requests), 2)
                self.assert_no_exports()
                self.assertIn(str(code), stderr.getvalue())
                self.assertIn("SYN-0001", stderr.getvalue())
                self.assertIn("SYN-0002", stderr.getvalue())
                self.assertNotIn(SLOTS[GOAL], stderr.getvalue())
                self.assertNotIn("offline-test-only", stderr.getvalue())
                progress = load_json(self.out / "progress.json")
                self.assertEqual(progress["status"], "stopped")
                self.assertEqual(progress["completed"], ["SYN-0001"])
                self.assertEqual(progress["usage"]["api_calls"], 2)
                preserved = load_json(self.out / "partial_persona_patches.json")
                self.assertEqual([e["id"] for e in preserved["profiles"]], ["SYN-0001"])
                self.assertEqual(preserved["profiles"][0]["patch"], SLOTS)

                retry = PersonaTransport({"own_words_main_complaint": SLOTS[COMPLAINT]},
                                         {"pre_stroke_work_and_roles": SLOTS[WORK]})
                resumed = self.translate(cases, "llm", mock=retry, resume=True)
                self.assertTrue(resumed["ready"])
                self.assertEqual(len(retry.requests), 2)
                self.assertEqual([x["json_schema"]["schema"]["required"] for x in retry.requests],
                                 [["own_words_main_complaint"], ["pre_stroke_work_and_roles"]])
                usage = load_json(self.out / "usage_summary.json")
                self.assertEqual(usage["api_calls"], 4)
                self.assertEqual(usage["cost_reported_calls"], 3)
                self.assertAlmostEqual(usage["cost_usd"], 0.006)
                self.assertEqual((usage["prompt_tokens"], usage["completion_tokens"]), (3 * 73, 3 * 31))
                finished = load_json(self.out / "progress.json")
                self.assertEqual(finished["status"], "completed")
                self.assertEqual(finished["completed"], [p["id"] for p in cases])
                patches = load_json(self.out / "persona_patches.json")["profiles"]
                self.assertEqual([p["id"] for p in patches], [p["id"] for p in cases])
                self.assertEqual(patches[0]["patch"], preserved["profiles"][0]["patch"])
                self.assertEqual(len(load_json(self.out / "instances/manifest.json")["instances"]), 3)

    def test_keyboard_interrupt_flushes_progress_and_changed_input_cannot_resume(self):
        cases = self._cases_for_resume()
        snapshots = []

        def watch_request(number):
            if number == 2 and (self.out / "progress.json").is_file():
                snapshots.append(load_json(self.out / "progress.json")["completed"])

        first_run = PersonaTransport({"rehab_goal": SLOTS[GOAL]}, KeyboardInterrupt(), on_request=watch_request)
        with self.assertRaises(KeyboardInterrupt):
            self.translate(cases, "llm", mock=first_run)
        self.assertEqual(len(first_run.requests), 2)
        self.assertEqual(snapshots, [["SYN-0001"]])
        self.assert_no_exports()
        progress = load_json(self.out / "progress.json")
        self.assertEqual(progress["status"], "interrupted")
        self.assertEqual(progress["completed"], ["SYN-0001"])
        changed = copy.deepcopy(cases)
        changed[0]["1_basic_info"]["age"] += 1
        forbidden = PersonaTransport()
        with self.assertRaises(ValueError):
            self.translate(changed, "llm", mock=forbidden, resume=True)
        self.assertFalse(forbidden.requests)
        self.assert_no_exports()
        retry = PersonaTransport({"own_words_main_complaint": SLOTS[COMPLAINT]},
                                 {"pre_stroke_work_and_roles": SLOTS[WORK]})
        self.assertTrue(self.translate(cases, "llm", mock=retry, resume=True)["ready"])
        self.assertEqual(len(retry.requests), 2)
        self.assertEqual(load_json(self.out / "progress.json")["status"], "completed")

    def test_reversed_patch_order_resolves_by_patient_id(self):
        first = self.complete()
        second = self.complete("SYN-0002")
        different = "He would like to spend more time talking to his neighbours."
        for case in (first, second):
            set_path(case, GOAL, "")
        manual = self.tmp / "two.json"
        manual.write_text(json.dumps({"schema": SCHEMA, "profiles": [
            {"id": second["id"], "patch": {GOAL: different}},
            {"id": first["id"], "patch": {GOAL: SLOTS[GOAL]}},
        ]}), encoding="utf-8")
        self.assertTrue(self.translate([first, second], patches=manual)["ready"])
        for case, wanted, other in (("syn_0001", SLOTS[GOAL], different), ("syn_0002", different, SLOTS[GOAL])):
            patient = (self.out / "instances" / case / "patient.txt").read_text(encoding="utf-8")
            self.assertIn(wanted, patient)
            self.assertNotIn(other, patient)

    def test_manual_conflict_cannot_replace_a_nonempty_value(self):
        original = self.complete()
        manual = self.write_patches(original["id"], {GOAL: "He would like to take up drawing again."})
        try:
            result = self.translate([original], patches=manual)
        except ValueError:
            pass
        else:
            self.assertFalse(result["ready"])
        self.assert_no_exports()

    def test_batch_scope_and_conflicts_checked_before_charges(self):
        cases = [self.source, self.complete("SYN-0002")]
        mock = PersonaTransport()
        set_path(cases[1], WORK, "")
        manual = self.write_patches("SYN-0001", {WORK: SLOTS[WORK]})
        with self.assertRaisesRegex(ValueError, "include-unpatched"):
            self.translate(cases, "llm", patches=manual, mock=mock)
        manual.write_text(json.dumps({"profiles": [
            {"id": "SYN-0001", "patch": {}},
            {"id": "SYN-0002", "patch": {GOAL: "He would like to go fishing."}},
        ]}), encoding="utf-8")
        self.assertFalse(self.translate(cases, "llm", patches=manual, mock=mock)["ready"])
        del cases[1]["6_communication"]
        with self.assertRaisesRegex(ValueError, "seven blocks"):
            self.translate(cases, "llm", mock=mock)
        self.assertFalse(mock.requests)
        self.assert_no_exports()

    def test_controls_rejected_and_unexpected_keys_never_written(self):
        for i, v in enumerate(["I cannot remember.", "He says his MoCA is 17.",
                               "He is unsure.\nHe asks for help.", "He mentions a care team."]):
            with self.subTest(v=v):
                self.out = self.tmp / str(i)
                case = self.complete()
                set_path(case, COMPLAINT, "")
                answer = {"own_words_main_complaint": SLOTS[COMPLAINT], "mrs_current": "0"}
                mock = PersonaTransport({"own_words_main_complaint": v}, answer)
                result = self.translate([case], "llm", mock=mock)
                self.assertFalse(result["ready"])
                self.assertEqual(result["api_calls"], 2)
                self.assert_no_exports()

    def test_per_case_patch_fingerprint_and_partial_recovery(self):
        good, bad = self.complete(), self.complete("SYN-0002")
        set_path(bad, GOAL, "")
        mock = PersonaTransport({}, {})
        self.assertFalse(self.translate([good, bad], "llm", mock=mock)["ready"])
        self.assert_no_exports()
        recovered = self.out / "partial_persona_patches.json"
        self.assertEqual([p["id"] for p in load_json(recovered)["profiles"]], ["SYN-0001"])
        self.out = self.tmp / "replay"
        changed = copy.deepcopy(self.source)
        changed["1_basic_info"]["age"] += 1
        with self.assertRaisesRegex(ValueError, "different structured profile"):
            self.translate([changed], patches=recovered)
        self.assertTrue(self.translate([self.source], patches=recovered)["ready"])

    def test_no_model_when_already_filled_or_offline(self):
        mock = PersonaTransport()
        result = self.translate([self.complete()], "llm", mock=mock)
        self.assertTrue(result["ready"])
        self.assertFalse(mock.requests)
        self.out = self.tmp / "offline"
        with self.assertRaisesRegex(ValueError, "llm-mode auto"):
            self.translate([self.source], "llm")

    def test_missing_credentials_do_not_count_as_a_successful_generation(self):
        mock = PersonaTransport()
        with patch.object(cli, "find_api_key", return_value=None):
            self.assertFalse(self.translate([self.source], "llm", mock=mock)["ready"])
        self.assert_no_exports()
        self.assertFalse(mock.requests)
        report = load_json(self.out / "completeness_report.json")
        self.assertEqual((report["persona_calls"], report["missing_after"]), (0, 13))
        self.assertIn("persona_client_unavailable", report["cases"][0]["issues"])

    def test_bad_enum_and_raw_household_contradiction_block_export(self):
        case = self.complete()
        case["6_communication"]["turn_length"] = "new_untranslated_code"
        self.assertFalse(self.translate([case])["ready"])
        self.assert_no_exports()
        report = load_json(self.out / "completeness_report.json")
        self.assertIn("6_communication.turn_length:unresolved_term", report["cases"][0]["issues"])
        case = self.complete()
        case["1_basic_info"]["married"] = False
        self.assertFalse(self.translate([case])["ready"])
        self.assert_no_exports()
        report = load_json(self.out / "completeness_report.json")
        self.assertIn("4_daily_life_func.who_helps_and_how:spouse_conflict", report["cases"][0]["issues"])

    def test_translated_input_rejected_before_requests(self):
        case = self.complete()
        self.assertTrue(self.translate([case])["ready"])
        tr = load_json(self.out / "translated_profiles" / "syn_0001.translated.json")
        self.out = self.tmp / "repeat"
        mock = PersonaTransport()
        with self.assertRaisesRegex(ValueError, "raw Stage 1"):
            self.translate([tr], "llm", mock=mock)
        self.assertFalse(mock.requests)

    def test_missing_rendered_line_is_detected(self):
        original = cli.renderer.build_section3_json
        def omit_goal(*args):
            doc = original(*args)
            own_view = doc["sections"][5]
            own_view["items"] = [item for item in own_view["items"] if item["text"] != SLOTS[GOAL]]
            return doc
        with patch.object(cli.renderer, "build_section3_json", side_effect=omit_goal):
            self.assertFalse(self.translate([self.complete()])["ready"])
        self.assert_no_exports()
        self.assertIn(GOAL + ":not_rendered_once",
                      load_json(self.out / "completeness_report.json")["cases"][0]["issues"])

    def test_repair_is_bounded_and_failed_run_preserves_previous_output(self):
        case = self.complete()
        set_path(case, GOAL, "")
        retry = PersonaTransport({"rehab_goal": ""}, {"rehab_goal": SLOTS[GOAL]})
        result = self.translate([case], "llm", mock=retry)
        self.assertTrue(result["ready"])
        self.assertEqual(len(retry.requests), 2)
        self.assertAlmostEqual(result["cost_usd"], 0.004)
        previous = {p: p.read_bytes() for folder in ("translated_profiles", "section3", "instances")
                    for p in (self.out / folder).rglob("*") if p.is_file()}
        self.assertTrue(previous)
        set_path(case, WORK, "He used to repair radios at the corner shop.")
        invalid = PersonaTransport({"rehab_goal": ""}, {"rehab_goal": "  "})
        # Existing patch bundles must be reused explicitly, not overwritten.
        with self.assertRaisesRegex(ValueError, "persona_patches"):
            self.translate([case], "llm", mock=invalid)
        self.assertFalse(invalid.requests)
        # A previous export without a patch bundle (e.g. v0.1.0) remains intact, too.
        (self.out / "persona_patches.json").rename(self.tmp / "saved.json")
        with self.assertRaisesRegex(ValueError, "patient_agendas"):
            self.translate([case], "llm", mock=invalid)
        self.assertFalse(invalid.requests)
        (self.out / "patient_agendas.json").rename(self.tmp / "saved_agendas.json")
        for name in ("checkpoint.json", "progress.json"):
            if (self.out / name).exists():
                (self.out / name).rename(self.tmp / name)
        result = self.translate([case], "llm", mock=invalid)
        self.assertFalse(result["ready"])
        self.assertEqual(len(invalid.requests), 2)
        for path, content in previous.items():
            self.assertEqual(path.read_bytes(), content)


if __name__ == "__main__":
    unittest.main()
