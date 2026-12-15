"""Exercise the raw-profile -> completion -> private agenda -> prompt boundary offline."""
from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

MODULE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE))
sys.path.insert(0, str(MODULE / "tests"))

import translate as cli  # noqa: E402
from core import agenda, persona, renderer  # noqa: E402
from core.llm_reviewer import LLMError  # noqa: E402
from core.translator import TranslationError, load_json, set_path  # noqa: E402
from test_persona_completion import PersonaTransport, SLOTS  # noqa: E402
import fixtures as test_fixtures  # noqa: E402

PRIORITIES = [
    "Enjoying a familiar chat at the fish stall.",
    "Having time to finish a thought.",
    "Feeling understood at the market.",
    "Making room for a quiet joke at home.",
    "Keeping a say in what goes on the shopping list.",
]


class AgendaTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.config = cli.load_config()
        self.engine = cli.build_translator(self.config, "off")
        samples = MODULE.parent / "synthetic_profile_generator/output/profile"
        sample_files = sorted(samples.glob("*_SYN-0001_*.json")) if samples.is_dir() else []
        self.profile = load_json(sample_files[0]) if sample_files else test_fixtures.build_synthetic_profiles(1)[0]
        self.paths = persona.slot_paths(self.engine.routing)
        for key in self.paths:
            if not key.startswith("8_personal_routines_and_style."):
                set_path(self.profile, key, "")
        self.profile.pop("persona_instantiation", None)
        self.profile.pop("8_personal_routines_and_style", None)
        self.goal = "He would like to chat with the fishmonger again."
        self.worry = "He worries that he might hold up the queue."
        self.raw = self.tmp / "raw.json"
        offline = patch("socket.socket.connect", side_effect=AssertionError("Unexpected network request"))
        offline.start()
        self.addCleanup(offline.stop)

    def translate(self, name, *, mode="local", scenario="check_in_general", emit=True, **kwargs):
        self.raw.write_text(json.dumps(self.profile), encoding="utf-8")
        before = self.raw.read_bytes()
        output = self.tmp / name
        result = cli.run([str(self.raw)], output, cli.load_scenario(scenario, self.config), self.engine,
                         quiet=True, persona_mode=mode, emit_instances=emit, **kwargs)
        self.assertEqual(result["api_calls"], 0)
        self.assertEqual(before, self.raw.read_bytes())
        return output, result

    def test_fill_only_missing_and_render_private_points(self):
        set_path(self.profile, agenda.GOAL, self.goal)
        del self.profile["7_self_perception"]["biggest_worry"]
        set_path(self.profile, self.paths[0], "  ")
        set_path(self.profile, self.paths[1], None)
        manual = self.tmp / "patch.json"
        manual.write_text(json.dumps({"profiles": [{"id": self.profile["id"],
                                                     "patch": {agenda.WORRY: self.worry}}]}), encoding="utf-8")
        out, result = self.translate("first", patches_path=manual)
        self.assertTrue(result["ready"])
        self.assertEqual((result["filled_locally"], result["missing_after"], result["patient_agendas"]), (11, 0, 1))
        slots = load_json(out / "persona_patches.json")["profiles"][0]["patch"]
        self.assertEqual(set(slots), set(self.paths))
        self.assertEqual((slots[agenda.GOAL], slots[agenda.WORRY]), (self.goal, self.worry))
        points = load_json(out / "patient_agendas.json")["profiles"][0]["items"]
        self.assertIn("fishmonger", " ".join(points))
        self.assertIn("queue", " ".join(points))
        text = agenda.render(points)
        self.assertLessEqual(len(points), 5)
        self.assertEqual([line[2:] for line in text.splitlines() if line.startswith("- ")], points)
        report = load_json(out / "completeness_report.json")["cases"][0]
        self.assertEqual(report["agenda_sha256"], renderer.sha256_text(text))
        self.assertEqual(report["from_patch"], [agenda.WORRY])
        self.assertEqual(set(report["from_local"]), set(self.paths) - {agenda.GOAL, agenda.WORRY})
        here = out / "instances/syn_0001"
        patient = (here / "patient.txt").read_text(encoding="utf-8")
        self.assertEqual(patient.count(agenda.HEADING), 1)
        self.assertIn(text + "\n\n# 5 Session", patient)
        self.assertIn(text, patient.split("# 4 Patient rules")[1])
        for path in [here / "therapist.txt", out / "section3/syn_0001.section3.json"]:
            for fragment in [agenda.HEADING, *points]:
                self.assertNotIn(fragment, path.read_text(encoding="utf-8"))
        tr_doc = load_json(out / "translated_profiles/syn_0001.translated.json")
        self.assertNotIn("salient_bottleneck_hints", tr_doc["7_self_perception"])
        self.assertEqual(tr_doc["patient_agenda"], {"guidance": agenda.GUIDANCE, "items": points})

    def test_stable_between_scenarios_review_replay_and_legacy(self):
        first, result = self.translate("first", emit=False)
        self.assertEqual(result["filled_locally"], 13)
        self.assertFalse((first / "instances").exists())
        bundle = first / "patient_agendas.json"
        patches = first / "persona_patches.json"
        second, _ = self.translate("other", mode="check", patches_path=patches, scenario="smart_goal_s5")
        self.assertEqual(bundle.read_bytes(), (second / "patient_agendas.json").read_bytes())
        reviewed = load_json(bundle)
        reviewed["profiles"][0]["items"] = ["The pleasure of greeting familiar people."]
        bundle.write_text(json.dumps(reviewed), encoding="utf-8")
        opts = dict(mode="check", patches_path=patches, scenario="smart_goal_s5")
        replay, _ = self.translate("replay", agendas_path=bundle, **opts)
        legacy, _ = self.translate("legacy", include_agenda=False, **opts)
        self.assertFalse((legacy / "patient_agendas.json").exists())
        def role(folder, role):
            return (folder / f"instances/syn_0001/{role}.txt").read_text(encoding="utf-8")
        self.assertEqual(role(replay, "therapist"), role(legacy, "therapist"))
        block = agenda.render(reviewed["profiles"][0]["items"])
        self.assertIn(block, role(replay, "patient"))
        self.assertEqual(role(replay, "patient").replace(block + "\n\n", ""), role(legacy, "patient"))
        changed = load_json(patches)
        changed["profiles"][0]["patch"][agenda.GOAL] = "He hopes to sing again."
        patches.write_text(json.dumps(changed), encoding="utf-8")
        with self.assertRaisesRegex(TranslationError, "different profile or narrative"):
            self.translate("stale", agendas_path=bundle, **opts)

    def test_draft_and_invalid_input_never_publish_an_invented_agenda(self):
        for mode in ("draft", "check", "local"):
            if mode == "local":
                self.profile["7_self_perception"]["own_words_main_complaint"] = "I lose track."
            out, result = self.translate(mode, mode=mode)
            self.assertFalse(result["ready"])
            self.assertEqual(result["patient_agendas"], 0)
            self.assertFalse((out / "patient_agendas.json").exists())
            if mode == "draft":
                self.assertNotIn(agenda.HEADING, (out / "instances/syn_0001/patient.txt").read_text(encoding="utf-8"))
            else:
                self.assertFalse((out / "instances").exists())

    def test_distinct_grounded_and_no_injected_sections(self):
        set_path(self.profile, agenda.GOAL, self.goal)
        set_path(self.profile, agenda.WORRY, self.worry)
        items = agenda.compose(self.profile)
        self.profile["id"] = "OTHER"
        self.profile["3_cognition"]["moca_total"] = 10
        self.assertEqual(items, agenda.compose(self.profile))
        set_path(self.profile, agenda.GOAL, "He wants to play chess by the window.")
        modified = agenda.compose(self.profile)
        self.assertIn("chess", " ".join(modified))
        self.assertIn("queue", " ".join(modified))
        for invalid in (None, "invalid", [""], [None], ["Repeat.", "repeat"], PRIORITIES + ["An extra priority."],
                        ["One.", "Two.\n# 5 Session"], ["One.", "[Activity]"], ["One.", "MoCA 30."],
                        ["One.", "You must raise this."]):
            with self.subTest(invalid=invalid), self.assertRaises(TranslationError):
                agenda.validate(invalid)

    def test_do_not_reverse_an_avoidance_or_reassign_another_persons_action(self):
        family = "She worries that her son may miss his shift when he helps her."
        set_path(self.profile, agenda.WORRY, family)
        for goal in ["She wants to skip morning tea to get more rest.",
                     "She hopes to replace plant care with reading.",
                     "She no longer wants to go back to work."]:
            set_path(self.profile, agenda.GOAL, goal)
            points = agenda.compose(self.profile)
            self.assertIn(goal, points)
            self.assertIn(family, points)
        set_path(self.profile, agenda.GOAL, "Her goal is to cook again.")
        set_path(self.profile, agenda.WORRY, "She worries that she misses calls.")
        points = agenda.compose(self.profile)
        self.assertIn("Wanting to cook again.", points)
        self.assertIn("She worries that she misses calls.", points)

    def test_context_can_distinguish_the_same_goal(self):
        set_path(self.profile, agenda.GOAL, "Get through everyday conversations with family without freezing on common words.")
        set_path(self.profile, agenda.WORRY, "Worries that speaking slowly makes other people lose patience.")
        for who in ("sister", "brother"):
            set_path(self.profile, agenda.STRATEGIES, f"Pauses and often lets his {who} step in to finish the sentence.")
            self.assertIn(f"your {who}", " ".join(agenda.compose(self.profile)))

    def test_local_count_follows_evidence_without_padding_or_repeating(self):
        set_path(self.profile, agenda.GOAL, "He has no particular goal.")
        set_path(self.profile, agenda.WORRY, "He reports no worries.")
        set_path(self.profile, agenda.STRATEGIES, "He marks dates on a calendar.")
        self.assertEqual(agenda.compose(self.profile), [])
        self.assertEqual(agenda.render([]), "")
        set_path(self.profile, agenda.GOAL, self.goal)
        self.assertEqual(len(agenda.compose(self.profile)), 1)
        set_path(self.profile, agenda.WORRY, self.worry)
        set_path(self.profile, agenda.STRATEGIES, self.goal + " He enjoys music.")
        self.assertEqual(len(agenda.compose(self.profile)), 3)
        set_path(self.profile, agenda.OUTINGS, "He enjoys gardening. He enjoys reading. He enjoys swimming.")
        result = agenda.compose(self.profile)
        self.assertEqual(len(set(result)), 5)
        self.assertEqual(result, agenda.compose(self.profile))

    def test_reviewed_agendas_accept_zero_to_five_without_padding(self):
        initial, _ = self.translate("initial", emit=False)
        bundle = load_json(initial / "patient_agendas.json")
        source = self.tmp / "reviewed.json"
        options = dict(mode="check", patches_path=initial / "persona_patches.json", agendas_path=source)
        for count in range(6):
            with self.subTest(count=count):
                items = PRIORITIES[:count]
                bundle["profiles"][0]["items"] = items
                source.write_text(json.dumps(bundle), encoding="utf-8")
                out, result = self.translate(f"reviewed_{count}", **options)
                self.assertTrue(result["ready"])
                self.assertEqual(load_json(out / "patient_agendas.json")["profiles"][0]["items"], items)
                folder = out / "instances/syn_0001"
                patient = (folder / "patient.txt").read_text(encoding="utf-8")
                therapist = (folder / "therapist.txt").read_text(encoding="utf-8")
                self.assertNotIn(agenda.HEADING, therapist)
                self.assertEqual(patient.count(agenda.HEADING), int(count > 0))
                if items:
                    section = patient.split(agenda.HEADING)[1].split("# 5 Session")[0]
                    self.assertEqual([s[2:] for s in section.splitlines() if s.startswith("- ")], items)
                    self.assertFalse(any(s in therapist for s in items))
        bundle["profiles"][0]["items"] = [*PRIORITIES, "An extra priority."]
        source.write_text(json.dumps(bundle), encoding="utf-8")
        with self.assertRaises(TranslationError):
            self.translate("too_many", **options)
        self.assertFalse((self.tmp / "too_many/instances").exists())

    def test_duplicate_scenario_heading_and_shared_priority_are_rejected(self):
        out, _ = self.translate("private", emit=False)
        scene = cli.load_scenario("check_in_general", self.config)
        scene["patient"]["rules"].append(agenda.HEADING)
        options = dict(quiet=True, emit_instances=True, patches_path=out / "persona_patches.json")
        with self.assertRaisesRegex(TranslationError, "scenario"):
            cli.run([str(self.raw)], self.tmp / "duplicate", scene, self.engine, **options)
        scene["patient"]["rules"].pop()
        scene["shared"]["activity"] = load_json(out / "patient_agendas.json")["profiles"][0]["items"][0]
        dest = self.tmp / "shared"
        summary = cli.run([str(self.raw)], dest, scene, self.engine, **options)
        self.assertFalse(summary["ready"])
        self.assertIn("invalid_patient_agenda", load_json(dest / "completeness_report.json")["cases"][0]["issues"])
        self.assertFalse((dest / "instances").exists())
        self.assertFalse((dest / "patient_agendas.json").exists())

    def complete_profile(self, pid="SYN-0001"):
        case = copy.deepcopy(self.profile)
        case["id"] = pid
        for key, value in SLOTS.items():
            set_path(case, key, value)
        return case

    def summarize(self, cases, transport, *, resume=False, mode="check"):
        self.config["openrouter"].update(max_repair_rounds=1, drafter_model="mock/strict")
        with patch.object(cli, "find_api_key", return_value="offline-test-only"):
            engine = cli.build_translator(self.config, "auto", transport=transport)
        self.raw.write_text(json.dumps({"profiles": cases}), encoding="utf-8")
        self.out = self.tmp / "summary"
        return cli.run([str(self.raw)], self.out, cli.load_scenario("check_in_general", self.config),
                       engine, agenda_mode="llm", persona_mode=mode, quiet=True, emit_instances=True, resume=resume)

    def test_api_summary_uses_completed_narratives_without_identifiers_scores_or_scenario(self):
        case = self.complete_profile()
        case["1_basic_info"].update(name="Private Example Name", preferred_name="Private Nickname")
        case["provenance"] = {"source": "Private source marker"}
        mock = PersonaTransport({"items": PRIORITIES[:3]})
        result = self.summarize([case], mock)
        self.assertTrue(result["ready"])
        self.assertEqual(result["api_calls"], 1)
        self.assertAlmostEqual(result["cost_usd"], 0.002)
        schema = mock.requests[0]["json_schema"]
        self.assertEqual(schema["name"], "patient_agenda")
        limits = schema["schema"]["properties"]["items"]
        self.assertEqual((limits["type"], limits.get("minItems", 0), limits["maxItems"]), ("array", 0, 5))
        payload = json.loads(mock.messages[0][1]["content"])
        self.assertEqual(payload, {"narratives": {k.rsplit(".", 1)[-1]: v for k, v in SLOTS.items()}})
        messages = " ".join(row["content"] for row in mock.messages[0])
        for forbidden in (case["id"], "Private Example Name", "Private Nickname", "Private source marker",
                          "moca_total", "nihss_score", "mrs_current", "check_in_general", "Train Your Brain"):
            self.assertNotIn(forbidden, messages)
        self.assertEqual(load_json(self.out / "patient_agendas.json")["profiles"][0]["items"], PRIORITIES[:3])
        therapist = (self.out / "instances/syn_0001/therapist.txt").read_text(encoding="utf-8")
        self.assertFalse(any(s in therapist for s in PRIORITIES))
        self.profile = case
        replay, _ = self.translate("api_replay", mode="check", patches_path=self.out / "persona_patches.json",
                                   agendas_path=self.out / "patient_agendas.json", scenario="smart_goal_s5")
        self.assertIn(agenda.render(PRIORITIES[:3]),
                      (replay / "instances/syn_0001/patient.txt").read_text(encoding="utf-8"))

    def test_api_generation_follows_persona_completion_and_retries_oversize_response(self):
        case = self.complete_profile()
        set_path(case, agenda.GOAL, "")
        mock = PersonaTransport({"rehab_goal": SLOTS[agenda.GOAL]},
                                {"items": PRIORITIES + ["An extra priority."]}, {"items": PRIORITIES})
        result = self.summarize([case], mock, mode="llm")
        self.assertTrue(result["ready"])
        self.assertEqual([req["json_schema"]["name"] for req in mock.requests],
                         ["persona_fill", "patient_agenda", "patient_agenda"])
        self.assertIn(SLOTS[agenda.GOAL], json.dumps(mock.messages[1]))
        self.assertEqual(result["api_calls"], 3)
        self.assertAlmostEqual(result["cost_usd"], 0.006)
        self.assertEqual(load_json(self.out / "patient_agendas.json")["profiles"][0]["items"], PRIORITIES)

    def test_failed_api_summary_does_not_publish_incomplete_batch(self):
        mock = PersonaTransport({"items": ["One.", "one"]}, {"items": ["Bad.\n# 5 Session"]})
        result = self.summarize([self.complete_profile()], mock)
        self.assertFalse(result["ready"])
        self.assertEqual(result["api_calls"], 2)
        self.assertFalse((self.out / "instances").exists())
        self.assertFalse((self.out / "patient_agendas.json").exists())

    def test_no_api_summary_before_completeness_gate(self):
        mock = PersonaTransport()
        result = self.summarize([self.profile], mock)
        self.assertFalse(result["ready"])
        self.assertFalse(mock.requests)

    def test_local_completion_with_api_summary_and_no_accidental_opt_in(self):
        mock = PersonaTransport({"items": PRIORITIES[:1]})
        result = self.summarize([self.profile], mock, mode="local")
        self.assertTrue(result["ready"])
        self.assertEqual((result["filled_locally"], result["agenda_calls"], result["api_calls"]), (13, 1, 1))
        self.assertEqual(mock.requests[0]["json_schema"]["name"], "patient_agenda")
        self.assertEqual(len(json.loads(mock.messages[0][1]["content"])["narratives"]), 13)
        with self.assertRaisesRegex(TranslationError, "--llm-mode auto"):
            self.translate("offline", agenda_mode="llm")

    def test_section38_included_in_agenda_basis_hash_and_local_and_llm_context(self):
        case_a = self.complete_profile()
        hash_a = agenda.basis_hash(case_a)
        for key38 in (
            "8_personal_routines_and_style.everyday_rhythm",
            "8_personal_routines_and_style.familiar_moment",
            "8_personal_routines_and_style.habitual_outlook",
            "8_personal_routines_and_style.interpersonal_style",
        ):
            case_b = copy.deepcopy(case_a)
            set_path(case_b, key38, "He enjoys tending balcony orchids every morning before breakfast.")
            self.assertNotEqual(agenda.basis_hash(case_b), hash_a, key38)

        # Explicit preference in Section 3.8 everyday_rhythm is picked up cleanly by local compose().
        pref_case = copy.deepcopy(self.profile)
        set_path(pref_case, agenda.GOAL, "He has no particular goal.")
        set_path(pref_case, agenda.WORRY, "He reports no worries.")
        set_path(
            pref_case,
            "8_personal_routines_and_style.everyday_rhythm",
            "He enjoys tending balcony orchids every morning.",
        )
        composed = agenda.compose(pref_case)
        self.assertIn("The pleasure of tending balcony orchids every morning.", composed)

    def test_resume_preserves_empty_agenda_and_does_not_bill_the_first_case_twice(self):
        cases = [self.complete_profile(), self.complete_profile("SYN-0002")]
        stopped = PersonaTransport({"items": []}, LLMError(status_code=402))
        result = self.summarize(cases, stopped)
        self.assertFalse(result["ready"])
        self.assertFalse((self.out / "instances").exists())
        self.assertEqual(load_json(self.out / "progress.json")["completed"], [cases[0]["id"]])
        retry = PersonaTransport({"items": PRIORITIES[:1]})
        result = self.summarize(cases, retry, resume=True)
        self.assertTrue(result["ready"])
        self.assertEqual(len(retry.requests), 1)
        self.assertEqual(result["api_calls"], 3)
        self.assertAlmostEqual(result["cost_usd"], 0.004)
        rows = load_json(self.out / "patient_agendas.json")["profiles"]
        self.assertEqual([row["items"] for row in rows], [[], PRIORITIES[:1]])
        self.assertNotIn(agenda.HEADING, (self.out / "instances/syn_0001/patient.txt").read_text(encoding="utf-8"))
        self.assertIn(agenda.render(PRIORITIES[:1]),
                      (self.out / "instances/syn_0002/patient.txt").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
