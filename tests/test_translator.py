"""unittest suite for profile_translator v0.1.0.

Run from the workspace root:  python -B -m unittest discover -s profile_translator/tests -v
Nothing here calls the network: LLM tests use a mock OpenRouter transport, and every write goes to a temporary
directory (the real dictionary and output folders are never modified by the tests).
"""
from __future__ import annotations

import copy
import json
import re
import shutil
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parents[1]
WORKSPACE = MODULE_DIR.parent
sys.path.insert(0, str(MODULE_DIR))
sys.path.insert(0, str(MODULE_DIR / "tests"))

import translate as cli  # noqa: E402
from core import renderer, scale_templates  # noqa: E402
from core.linter import find_gendered_words, lint_phrase  # noqa: E402
from core.llm_reviewer import EvidenceBank, LLMError, OpenRouterClient, _fallback_params, find_api_key  # noqa: E402
from core.translator import (SECTION8_KEY, SECTION_KEYS, DictionaryStore, UnresolvedValueError,  # noqa: E402
                             case_content, enrich_stratum, get_path, iter_leaves,
                             load_generator_vocabulary, load_json)
import fixtures as test_fixtures  # noqa: E402

_WS_PROFILE_DIR = WORKSPACE / "synthetic_profile_generator" / "output" / "profile"
if _WS_PROFILE_DIR.is_dir() and any(_WS_PROFILE_DIR.glob("*.json")):
    PROFILE_DIR = _WS_PROFILE_DIR
else:
    PROFILE_DIR = test_fixtures.populate_profile_dir(Path(tempfile.mkdtemp(prefix="pt_fixture_profiles_")))
CONFIG = cli.load_config()
ROUTING = load_json(MODULE_DIR / "spec" / "field_routing.json")
TIER0 = {"0A", "0B", "0C"}


def profiles():
    return [(n, p) for n, p, _ in cli.collect_profiles([str(PROFILE_DIR)])]


def section(text: str, num: str) -> str:
    m = re.search(rf"^## {re.escape(num)} .*?(?=^## |^# |\Z)", text, re.S | re.M)
    return m.group(0) if m else ""


def structure(obj):
    """Shape signature: key order, list lengths and nesting (values ignored)."""
    if isinstance(obj, dict):
        return ("dict", [(k, structure(v)) for k, v in obj.items()])
    if isinstance(obj, list):
        return ("list", len(obj))
    return "leaf"


class MockTransport:
    """Scripted OpenRouter: drafter / verifier answers are popped from queues; every call is recorded."""

    def __init__(self, drafts=(), verdicts=(), report_cost=True):
        self.report_cost = report_cost
        self.drafts = list(drafts)
        self.verdicts = list(verdicts)
        self.calls = []

    def __call__(self, url, headers, payload, timeout):
        assert payload["provider"] == {"require_parameters": True}
        fmt = payload["response_format"]
        if payload["model"] == "minimax/minimax-m4":
            assert fmt == {"type": "json_object"}
            spec = json.loads(payload["messages"][-1]["content"])
            assert "JSON" in spec["instruction"]
        else:
            assert fmt["type"] == "json_schema"
            spec = fmt["json_schema"]
            assert spec["strict"] is True
        name = spec["name"]
        self.calls.append((name, payload))
        if name == "sp_phrase_draft":
            content = {"phrase": self.drafts.pop(0)}
            usage = {"prompt_tokens": 500, "completion_tokens": 40, "cost": 0.0005}
        else:
            assert payload["temperature"] == 0
            content = self.verdicts.pop(0)
            usage = {"prompt_tokens": 700, "completion_tokens": 60, "cost": 0.0003}
        if not self.report_cost:
            usage.pop("cost")
        return {"choices": [{"message": {"content": json.dumps(content)}}], "usage": usage}


class TempWorkspaceMixin:
    def make_translator(self, transport=None, mode="auto"):
        self.tmp = Path(tempfile.mkdtemp(prefix="pt_test_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        dict_path = self.tmp / "clinical_sp_dictionary.json"
        shutil.copy(MODULE_DIR / "spec" / "clinical_sp_dictionary.json", dict_path)
        config = copy.deepcopy(CONFIG)
        config["paths"]["env_files"] = []
        import os
        old = os.environ.get("OPENROUTER_API_KEY")
        old_oa = os.environ.pop("OPENAI_API_KEY", None)
        os.environ["OPENROUTER_API_KEY"] = "translator-transport-test-token"
        self.addCleanup(lambda: os.environ.pop("OPENROUTER_API_KEY", None) if old is None
                        else os.environ.__setitem__("OPENROUTER_API_KEY", old))
        self.addCleanup(lambda: None if old_oa is None else os.environ.__setitem__("OPENAI_API_KEY", old_oa))
        t = cli.build_translator(config, mode, transport=transport, dictionary_path=dict_path, provider="openrouter")
        return t, dict_path


# --------------------------------------------------------------------------- dictionary and routing


class TestDictionaryAndRouting(unittest.TestCase):
    def test_routing_declares_all_60_clinical_leaves(self):
        self.assertEqual(len(ROUTING["fields"]), 64)
        clinical_fields = [p for p in ROUTING["fields"] if p.split(".", 1)[0] in SECTION_KEYS]
        persona_38_fields = [p for p in ROUTING["fields"] if p.startswith(SECTION8_KEY + ".")]
        self.assertEqual(len(clinical_fields), 60)
        self.assertEqual(len(persona_38_fields), 4)
        for name, prof in profiles():
            leaves = [p for b in SECTION_KEYS for p, _ in iter_leaves(prof[b], b)]
            self.assertEqual(sorted(leaves), sorted(clinical_fields), name)
        tiers = {}
        for f in ROUTING["fields"].values():
            tiers[f["tier"]] = tiers.get(f["tier"], 0) + 1
        self.assertEqual(tiers, {"0A": 11, "0B": 5, "0C": 13, "1": 3, "2": 32})

    def test_dictionary_covers_every_generator_tier2_value_and_passes_linter(self):
        vocab = load_generator_vocabulary(WORKSPACE)
        store = DictionaryStore(MODULE_DIR / "spec" / "clinical_sp_dictionary.json")
        tier2 = [p for p, f in ROUTING["fields"].items() if f["tier"] == "2"]
        self.assertEqual(len(tier2), 32)
        n = 0
        for path in tier2:
            self.assertIn(path, vocab, f"{path} missing from generator vocabulary")
            for value in sorted(vocab[path]):
                if value in store.sentinels(path):
                    continue
                entry = store.lookup(path, value)
                self.assertIsNotNone(entry, f"dictionary misses {path}={value}")
                self.assertEqual(lint_phrase(entry["phrase"], path, value), [], f"{path}={value}")
                n += 1
        self.assertGreaterEqual(n, 105)
        self.assertEqual(store.sentinels("2_stroke_severity_course.strategic_location"), ["none"])

    def test_key_clinical_definitions_are_explicit(self):
        store = DictionaryStore(MODULE_DIR / "spec" / "clinical_sp_dictionary.json")
        S = "2_stroke_severity_course."
        self.assertIn("blocked", store.lookup(S + "subtype", "ischaemic")["phrase"])
        self.assertIn("bled", store.lookup(S + "subtype", "haemorrhagic")["phrase"])
        svd = store.lookup(S + "hemisphere_archetype", "subcortical_svd")["phrase"]
        for word in ("processing", "attention", "executive", "no cortical aphasia"):
            self.assertIn(word, svd)
        post = store.lookup(S + "hemisphere_archetype", "posterior_circulation")["phrase"]
        for word in ("brainstem", "cerebellum", "balance", "visual field"):
            self.assertIn(word, post)
        dys = store.lookup(S + "residual_physical_signs", "dysarthria")["phrase"]
        self.assertIn("grammar stay intact", dys)
        self.assertIn("do not imitate aphasia", dys)
        follow = store.lookup("6_communication.follow_up", "needs_slower_or_repeated")["phrase"]
        self.assertIn("comprehension need", follow)
        self.assertIn("only sometimes", follow)


class TestLinter(unittest.TestCase):
    def test_rejections(self):
        cases = {
            "He always forgets the medicines and gets upset.": ("gendered", "per-turn"),
            "[sighs] Slow to answer after long questions.": ("stage directions",),
            "Patient: slow to answer after long questions.": ("speaker prefix",),
            "\"Slow to answer after long questions.\"": ("quotation",),
            "Too short": ("length",),
            "Answers constantly drift to unrelated topics in every turn.": ("per-turn",),
        }
        for phrase, expected in cases.items():
            issues = " ".join(lint_phrase(phrase))
            for e in expected:
                self.assertIn(e, issues, phrase)

    def test_negative_value_and_dysarthria_aphasia_checks(self):
        self.assertTrue(lint_phrase("Memory intact but severely unable to recall recent events.",
                                    "3_cognition.domains.memory", "none"))
        self.assertTrue(lint_phrase("Dysarthria: expressive aphasia with broken grammar and word errors.",
                                    "2_stroke_severity_course.residual_physical_signs", "dysarthria"))
        self.assertTrue(lint_phrase("Mild aphasia: speech sounds slurred because of weak mouth muscles.",
                                    "6_communication.aphasia", "mild"))
        self.assertEqual(lint_phrase("Memory intact: no recorded problem remembering recent events.",
                                     "3_cognition.domains.memory", "none"), [])


class TestScaleTemplates(unittest.TestCase):
    def test_templates(self):
        n = scale_templates.nihss_at_onset(25, "severe")
        self.assertIn("at acute stroke onset (hospital admission)", n)
        self.assertIn("not the present level of everyday disability", n)
        for k, d in scale_templates.MRS_DEFINITIONS.items():
            t = scale_templates.mrs_current(k)
            self.assertTrue(t.startswith(f"mRS {k} on the modified Rankin Scale"))
            self.assertIn(d, t)
        self.assertIn("not known to or recited by the patient", scale_templates.moca_screening(21))
        self.assertEqual(scale_templates.time_since_stroke(2, 0.17), "2 months ago")
        self.assertEqual(scale_templates.time_since_stroke(1, 0.08), "1 month ago")
        self.assertEqual(scale_templates.time_since_stroke(134, 11.2), "about 11 years ago")
        self.assertEqual(scale_templates.time_since_stroke(18, 1.5), "about 1.5 years ago")


# --------------------------------------------------------------------------- full batch, offline


class TestBatchOffline(unittest.TestCase, TempWorkspaceMixin):
    @classmethod
    def setUpClass(cls):
        cls.out = Path(tempfile.mkdtemp(prefix="pt_batch_"))
        cls.transport = MockTransport()  # any call would fail on the empty queues
        dict_path = cls.out / "dict.json"
        shutil.copy(MODULE_DIR / "spec" / "clinical_sp_dictionary.json", dict_path)
        cls.dict_before = dict_path.read_bytes()
        cls.dict_path = dict_path
        cls.translator = cli.build_translator(CONFIG, "off", transport=cls.transport, dictionary_path=dict_path)
        scenario = cli.load_scenario("check_in_general", CONFIG)
        cls.summary = cli.run([str(PROFILE_DIR)], cls.out, scenario, cls.translator, quiet=True,
                              emit_instances=True, persona_mode="draft")
        cls.inst = cls.out / "instances"

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.out, ignore_errors=True)

    def test_zero_api_calls_and_dictionary_untouched(self):
        self.assertEqual(self.summary["api_calls"], 0)
        self.assertEqual(self.summary["cost_usd"], 0.0)
        self.assertEqual(load_json(self.out / "usage_summary.json")["cost_usd"], 0.0)
        self.assertEqual(self.transport.calls, [])
        self.assertEqual(self.dict_path.read_bytes(), self.dict_before)
        self.assertEqual(self.summary["profiles"], len(profiles()))
        self.assertGreaterEqual(self.summary["profiles"], 10)

    def test_clinical_keys_order_lengths_and_types(self):
        for name, prof in profiles():
            case = renderer.instance_id_for(prof["id"])
            tr = load_json(self.out / "translated_profiles" / f"{case}.translated.json")
            expected_base = case_content(prof, strip_hints=True)
            expected_base["patient_agenda"] = {"guidance": cli.agenda.GUIDANCE, "items": []}
            self.assertEqual(list(tr), list(expected_base), name)
            self.assertEqual(structure(tr), structure(expected_base), name)
            self.assertEqual(tr["id"], prof["id"])
            self.assertEqual(tr["stratum"], enrich_stratum(prof))
            self.assertIn("stroke_severity", tr["stratum"])
            self.assertIn("cognitive_status", tr["stratum"])
            self.assertIn("phase", tr["stratum"])
            self.assertNotIn("salient_bottleneck_hints", tr["7_self_perception"])
            self.assertEqual(
                list(tr["7_self_perception"]),
                ["awareness", "own_words_main_complaint", "biggest_worry", "rehab_goal", "strategies_in_use"],
            )
            self.assertEqual(
                list(tr[SECTION8_KEY]),
                ["everyday_rhythm", "familiar_moment", "habitual_outlook", "interpersonal_style"],
            )
            self.assertNotIn("persona_instantiation", tr)
            for path, f in ROUTING["fields"].items():
                if path == "7_self_perception.salient_bottleneck_hints":
                    self.assertIsNone(get_path(tr, path))
                    continue
                raw = get_path(expected_base, path)
                new = get_path(tr, path)
                if f["tier"] in TIER0:
                    self.assertEqual(new, raw, path)
                    self.assertIs(type(new), type(raw), path)
                elif f["tier"] == "1":
                    self.assertIsInstance(new, str)
                    self.assertIn(str(raw), new)
                elif raw == "none" and path.endswith("strategic_location"):
                    self.assertEqual(new, "none")
                else:
                    self.assertNotEqual(new, raw, path)
            b1 = tr["1_basic_info"]
            self.assertIs(type(b1["age"]), int)
            self.assertIs(type(b1["diabetes"]), bool)
            self.assertIs(type(tr["2_stroke_severity_course"]["time_since_stroke_years"]), float)
            _, audit = self.translator.translate(prof, diagnostics=True)
            self.assertEqual(audit["api_calls"], 0)
            self.assertEqual(audit["clinical_leaf_count"], 60)
            self.assertEqual(audit["unregistered_fields"], [])

    def test_old_metadata_is_filtered_without_rewriting_clinical_extensions(self):
        prof = copy.deepcopy(profiles()[0][1])
        prof["provenance"] = {"source": "TOPLEVELMARKER"}
        prof["stratum"]["source"] = "STRATUMMARKER"
        prof["7_self_perception"]["expert_review_required"] = True
        prof["3_cognition"]["domains"]["source"] = "DOMAINMARKER"
        prof["4_daily_life_func"]["additional_notes"] = [
            {"observations": "Keeps a note of the source of a payment.", "evidence_ids": ["LISTMARKER"]}]
        prof["persona_instantiation"] = {"daily_routine_and_habits": ["Checks a paper diary each morning."],
                                         "backend": "PERSONAMARKER", "matched_exemplar_ids": ["EXEMPLARMARKER"]}
        original = copy.deepcopy(prof)
        tr, metrics = self.translator.translate(prof)
        self.assertEqual(set(metrics), {"api_calls", "cost_usd", "cost_reported_calls", "prompt_tokens", "completion_tokens"})
        self.assertEqual(prof, original)
        self.assertNotIn("persona_instantiation", tr)
        self.assertNotIn("salient_bottleneck_hints", tr["7_self_perception"])
        self.assertEqual(
            tr[SECTION8_KEY],
            {
                "everyday_rhythm": "Checks a paper diary each morning.",
                "familiar_moment": "",
                "habitual_outlook": "",
                "interpersonal_style": "",
            },
        )
        self.assertEqual(tr["4_daily_life_func"]["additional_notes"],
                         [{"observations": "Keeps a note of the source of a payment."}])
        scn = cli.load_scenario("check_in_general", CONFIG)
        dirty_legacy_translation = copy.deepcopy(tr)
        dirty_legacy_translation["3_cognition"]["domains"]["source"] = "DOMAINMARKER"
        for output in (json.dumps(tr), json.dumps(renderer.build_section3_json(dirty_legacy_translation, ROUTING)),
                       renderer.render_patient(dirty_legacy_translation, scn, ROUTING),
                       renderer.render_therapist(dirty_legacy_translation, scn, ROUTING)):
            for forbidden in ("TOPLEVELMARKER", "STRATUMMARKER", "DOMAINMARKER", "LISTMARKER", "PERSONAMARKER",
                              "EXEMPLARMARKER", "expert_review_required"):
                self.assertNotIn(forbidden, output)

    def test_legacy_manifest_merge_writes_only_usable_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "instances"
            shutil.copytree(self.inst, out)
            doc = load_json(out / "manifest.json")
            for e in doc["instances"]:
                e.update(generator="OLDGENERATOR", source_profile_id=e.pop("profile_id"), translated_sha256="OLDHASH")
            (out / "manifest.json").write_text(json.dumps(doc), encoding="utf-8")
            result = renderer.write_manifest(out, [], "role-prompts/1")
            self.assertEqual(len(result["instances"]), len(doc["instances"]))
            for e in result["instances"]:
                self.assertEqual(set(e), {"id", "profile_id", "scenario_id", "category", "mode", "max_rounds",
                                          "patient_sha256", "therapist_sha256"})

    def test_same_moca_cases_are_distinguished(self):
        p = {prof["id"]: prof for _, prof in profiles()}
        self.assertEqual(p["SYN-0001"]["3_cognition"]["moca_total"], p["SYN-0004"]["3_cognition"]["moca_total"])
        a = (self.inst / "syn_0001" / "patient.txt").read_text(encoding="utf-8")
        b = (self.inst / "syn_0004" / "patient.txt").read_text(encoding="utf-8")
        for num in ("3.4", "3.7", "3.2"):
            self.assertNotEqual(section(a, num), section(b, num), num)
        self.assertIn("Physically independent", section(a, "3.4"))
        self.assertIn("regular hands-on help", section(b, "3.4"))
        self.assertIn("slows down", section(a, "3.7"))
        self.assertIn("normal pace", section(b, "3.7"))

    def test_prompt_structure_visibility_and_format(self):
        for name, prof in profiles():
            iid = renderer.instance_id_for(prof["id"])
            pbytes = (self.inst / iid / "patient.txt").read_bytes()
            tbytes = (self.inst / iid / "therapist.txt").read_bytes()
            self.assertNotIn(b"\r", pbytes)
            self.assertNotIn(b"\r", tbytes)
            pt, tt = pbytes.decode("utf-8"), tbytes.decode("utf-8")
            for h in ("# 1 System prompt", "# 2 Scenario", "# 3 Patient profile", "# 4 Patient rules", "# 5 Session"):
                self.assertIn(f"\n{h}\n" if not h.startswith("# 1") else h + "\n", pt)
            for h in ("# 1 System prompt", "# 2 Scenario", "# 3 Patient profile", "# 4 Therapist rules", "# 5 Session"):
                self.assertIn(h + "\n", tt)
            for num in renderer.SECTION_ORDER:
                self.assertRegex(pt, rf"\n## {re.escape(num)} ")
            for num in renderer.SHARED:
                self.assertRegex(tt, rf"\n## {re.escape(num)} ")
                self.assertEqual(section(pt, num).split("\n", 1)[1], section(tt, num).split("\n", 1)[1], num)
            for num in renderer.PRIVATE:
                self.assertNotRegex(tt, rf"\n## {re.escape(num)} ")
                for line in section(pt, num).splitlines()[1:]:
                    if line.strip():
                        self.assertNotIn(line, tt, f"{iid}: private line leaked: {line}")
            self.assertIn("3.6 The patient's own view", pt)
            self.assertIn("Awareness of difficulties", section(pt, "3.6"))
            self.assertIn("Aphasia", section(pt, "3.7"))
            self.assertIn("has not seen this record", pt)
            self.assertIn("has not seen this record", tt)
            lines = tt.splitlines()
            self.assertEqual(lines.count("[Opening utterance]"), 1)
            self.assertEqual(lines[-2], "[Opening utterance]")
            self.assertTrue(lines[-1].strip())
            self.assertTrue(tt.endswith("\n") and not tt.endswith("\n\n"))
            self.assertNotRegex(pt + tt, r"\b0\.\d+ years\b")
            self.assertNotIn("MRS", pt + tt)
            self.assertRegex(section(pt, "3.2"), r"mRS \d on the modified Rankin Scale")
            months = prof["2_stroke_severity_course"]["time_since_stroke_months"]
            when = section(pt, "3.2")
            if months < 12:
                self.assertRegex(when, r"\d+ months? ago")
                self.assertNotRegex(when, r"years? ago")
            else:
                self.assertRegex(when, r"years? ago")
                self.assertNotRegex(when, r"months? ago")
            self.assertEqual(find_gendered_words(pt + tt), [], iid)
            self.assertIn("personal name not assigned", pt)
            self.assertNotRegex(tt.splitlines()[-1], r"SYN-\d+")
            self.assertNotIn("chronic_subphase", pt)
            for hidden in ("not_applicable", "salient", "major_vci_pathway", "index_stroke"):
                self.assertNotIn(hidden, pt + tt)
            if prof["2_stroke_severity_course"]["strategic_location"] == "none":
                self.assertNotIn("Key lesion site", pt)
            b1 = prof["1_basic_info"]
            if not any(b1[k] for k in ("hypertension", "hyperlipidaemia", "diabetes")):
                self.assertIn("No hypertension, hyperlipidaemia or diabetes recorded", pt)

    def test_simulator_loads_instances_subprocess(self):
        sim_dir = WORKSPACE / "patient_simulator"
        if (sim_dir / "core" / "instances.py").is_file():
            import subprocess
            code = ("import sys,json; sys.path.insert(0, sys.argv[1]); from core.instances import load_instances; "
                    "r = load_instances(sys.argv[2]); print(json.dumps([[i['id'], i['modified'], i['opening']] for i in r]))")
            res = subprocess.run([sys.executable, "-B", "-c", code, str(sim_dir), str(self.inst)],
                                 capture_output=True, text=True, cwd=str(sim_dir))
            self.assertEqual(res.returncode, 0, res.stderr)
            data = json.loads(res.stdout)
            self.assertEqual(len(data), self.summary["profiles"])
            for iid, modified, opening in data:
                self.assertFalse(modified)
                self.assertTrue(opening)
        else:
            import hashlib
            manifest = load_json(self.inst / "manifest.json")
            self.assertTrue(isinstance(manifest.get("version"), str) and manifest["version"].strip())
            self.assertEqual(len(manifest["instances"]), self.summary["profiles"])
            for entry in manifest["instances"]:
                iid = entry["id"]
                for role in ("patient", "therapist"):
                    raw = (self.inst / iid / f"{role}.txt").read_bytes()
                    self.assertEqual(hashlib.sha256(raw).hexdigest(), entry[f"{role}_sha256"])
                t_lines = (self.inst / iid / "therapist.txt").read_text(encoding="utf-8").splitlines()
                self.assertEqual(t_lines.count("[Opening utterance]"), 1)
                self.assertTrue(t_lines[-1].strip())

    def test_offline_unknown_value_is_strict(self):
        prof = copy.deepcopy(profiles()[0][1])
        prof["6_communication"]["turn_length"] = "very_long_monologues"
        with self.assertRaises(UnresolvedValueError):
            self.translator.translate(prof)


class TestSection3JsonDefault(unittest.TestCase):
    """Default CLI case files contain the translated clinical content and Section 3 only."""

    @classmethod
    def setUpClass(cls):
        cls.out = Path(tempfile.mkdtemp(prefix="pt_sec3_"))
        dict_path = cls.out / "dict.json"
        shutil.copy(MODULE_DIR / "spec" / "clinical_sp_dictionary.json", dict_path)
        cls.translator = cli.build_translator(CONFIG, "off", transport=MockTransport(), dictionary_path=dict_path)
        cls.scenario = cli.load_scenario("check_in_general", CONFIG)
        cls.summary = cli.run([str(PROFILE_DIR)], cls.out, cls.scenario, cls.translator,
                              quiet=True, persona_mode="draft")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.out, ignore_errors=True)

    def load(self, case):
        return load_json(self.out / "section3" / f"{case}.section3.json")

    def test_only_json_products_by_default(self):
        self.assertFalse((self.out / "instances").exists())
        self.assertEqual(self.summary["api_calls"], 0)
        n = len(profiles())
        self.assertFalse((self.out / "audits").exists())
        for sub, suffix in (("section3", ".section3.json"), ("translated_profiles", ".translated.json")):
            self.assertEqual(len(list((self.out / sub).glob("*" + suffix))), n, sub)

    def test_section_order_mapping_and_audience(self):
        expected = [("3.1", "1_basic_info", "shared"), ("3.2", "2_stroke_severity_course", "shared"),
                    ("3.3", "3_cognition", "shared"), ("3.4", "4_daily_life_func", "patient_only"),
                    ("3.5", "5_emotion_associated", "patient_only"), ("3.6", "7_self_perception", "patient_only"),
                    ("3.7", "6_communication", "patient_only"), ("3.8", SECTION8_KEY, "patient_only")]
        for _, prof in profiles():
            case = renderer.instance_id_for(prof["id"])
            d = self.load(case)
            self.assertEqual(d["profile_id"], prof["id"])
            self.assertEqual(set(d), {"schema", "profile_id", "patient_reference", "intro", "visibility", "sections"})
            self.assertEqual([(x["id"], x["audience"]) for x in d["sections"]], [(i, a) for i, _, a in expected])
            self.assertEqual(d["sections"][5]["title"], "The patient's own view")
            self.assertEqual(d["sections"][6]["title"], "Communication")
            self.assertEqual(d["sections"][7]["title"], "Personal routines, experiences and interaction style")
            self.assertIn("has not seen this record", d["intro"]["shared"])
            self.assertEqual(d["patient_reference"]["refer_to_as"], "the patient")
            self.assertFalse(d["patient_reference"]["has_name"])
            text = json.dumps(d, ensure_ascii=False)
            self.assertEqual(find_gendered_words(text), [])
            self.assertNotRegex(text, r"\b0\.\d+ years\b")
            for sec in d["sections"]:
                self.assertEqual(set(sec), {"id", "title", "audience", "items"})
                self.assertTrue(sec["items"], sec["id"])
                for item in sec["items"]:
                    self.assertEqual(set(item), {"label", "text"})
                    self.assertTrue(item["text"].endswith((".", "!", "?")))
                    self.assertNotIn("\n", item["text"])
            labels = [i["label"] for s in d["sections"] for i in s["items"]]
            self.assertIn("Current everyday function", labels)
            self.assertIn("Awareness of difficulties", labels)

    def test_section3_json_matches_rendered_prompts(self):
        for _, prof in profiles()[:3]:
            case = renderer.instance_id_for(prof["id"])
            d = self.load(case)
            tr = load_json(self.out / "translated_profiles" / f"{case}.translated.json")
            pt = renderer.render_patient(tr, self.scenario, ROUTING)
            tt = renderer.render_therapist(tr, self.scenario, ROUTING)
            for sec in d["sections"]:
                lines = [renderer.format_item(i) for i in sec["items"]]
                self.assertEqual(section(pt, sec["id"]).strip().splitlines()[1:], lines)
                for line in lines:
                    (self.assertIn if sec["audience"] == "shared" else self.assertNotIn)(line, tt)

    def test_same_moca_cases_differ_in_section3(self):
        a, b = self.load("syn_0001"), self.load("syn_0004")
        for i in (1, 3, 6):
            self.assertNotEqual(a["sections"][i]["items"], b["sections"][i]["items"], a["sections"][i]["id"])


# --------------------------------------------------------------------------- automatic self-review loop (mock)

GOOD_HOUSING = "Rental public housing flat: lives in a rented government flat; housing is stable and not a current concern."
GOOD_LENGTH = "Very long replies: tends to talk at length on familiar topics, sometimes beyond the question, and stops when gently guided."


class TestSelfReviewLoop(unittest.TestCase, TempWorkspaceMixin):
    def test_new_enum_drafted_verified_cached_then_zero_calls(self):
        mock = MockTransport(drafts=[GOOD_LENGTH],
                             verdicts=[{"verdict": "pass", "issues": [], "revised_phrase": GOOD_LENGTH}])
        t, dict_path = self.make_translator(mock)
        prof = copy.deepcopy(profiles()[0][1])
        prof["6_communication"]["turn_length"] = "very_long"
        tr, audit = t.translate(prof, diagnostics=True)
        self.assertEqual(tr["6_communication"]["turn_length"], GOOD_LENGTH)
        self.assertEqual(audit["api_calls"], 2)
        self.assertEqual([c[0] for c in mock.calls], ["sp_phrase_draft", "sp_phrase_review"])
        self.assertEqual(mock.calls[0][1]["model"], "minimax/minimax-m4")
        self.assertEqual(mock.calls[0][1]["reasoning"], {"effort": "max"})
        self.assertEqual(mock.calls[0][1]["response_format"], {"type": "json_object"})
        contract = json.loads(mock.calls[0][1]["messages"][-1]["content"])
        self.assertEqual(contract["schema"]["required"], ["phrase"])
        self.assertEqual(mock.calls[1][1]["model"], "qwen/qwen4-max")
        self.assertEqual(mock.calls[1][1]["reasoning"], {"effort": "xhigh"})
        self.assertEqual(mock.calls[1][1]["response_format"]["type"], "json_schema")
        self.assertIs(mock.calls[1][1]["response_format"]["json_schema"]["strict"], True)
        self.assertAlmostEqual(audit["usage"]["cost_usd"], 0.0008)
        self.assertEqual(audit["usage"]["cost_reported_calls"], 2)
        self.assertEqual(audit["usage"]["prompt_tokens"], 1200)
        self.assertEqual(set(audit["usage"]["by_step_and_model"]),
                         {f"drafter:{CONFIG['openrouter']['drafter_model']}", f"verifier:{CONFIG['openrouter']['verifier_model']}"})
        self.assertAlmostEqual(t.usage_summary()["cost_usd"], 0.0008)
        saved = load_json(dict_path)["entries"]["6_communication.turn_length"]["very_long"]
        self.assertEqual(saved["status"], "auto_verified")
        self.assertEqual(saved["phrase"], GOOD_LENGTH)
        self.assertTrue(saved["review_trace"])
        # A fresh translator reading the updated dictionary makes no API call for the same value.
        mock2 = MockTransport()
        t2 = cli.build_translator(CONFIG, "auto", transport=mock2, dictionary_path=dict_path, provider="openrouter")
        tr2, audit2 = t2.translate(prof)
        self.assertEqual(audit2["api_calls"], 0)
        self.assertEqual(mock2.calls, [])
        self.assertEqual(tr2["6_communication"]["turn_length"], GOOD_LENGTH)
        # Payload privacy: only the field, value, definition and style examples are sent; no key, no free text.
        sent = json.dumps([c[1] for c in mock.calls])
        self.assertNotIn("translator-transport-test-token", sent)
        self.assertIn("6_communication.turn_length", sent)
        self.assertNotIn("SYN-0001", sent)

    def test_permanent_provider_errors_propagate_without_fallback_or_cache(self):
        for status in (401, 402, 404):
            with self.subTest(status=status):
                def fail_step(url, headers, payload, timeout):
                    failure = {"error": {"code": str(status), "message": "private error text"}}
                    if status == 401:
                        return failure
                    if payload["model"] == "minimax/minimax-m4":
                        return {"choices": [{"message": {"content": json.dumps({"phrase": GOOD_LENGTH})}}],
                                "usage": {"cost": 0.004}}
                    return {"choices": [failure]} if status == 402 else failure

                t, path = self.make_translator(fail_step)
                before = path.read_bytes()
                prof = copy.deepcopy(profiles()[0][1])
                prof["6_communication"]["turn_length"] = "very_long"
                with self.assertRaises(LLMError) as caught:
                    t.translate(prof)
                self.assertTrue(caught.exception.fatal)
                self.assertEqual(caught.exception.status_code, status)
                self.assertNotIn("private error text", str(caught.exception))
                self.assertEqual(t.api_calls, 1 if status == 401 else 2)
                self.assertEqual(t.usage_summary()["api_calls"], t.api_calls)
                self.assertEqual(t.usage_summary()["cost_usd"], None if status == 401 else 0.004)
                self.assertFalse(t.usage_records[-1]["ok"])
                self.assertEqual(path.read_bytes(), before)

    def test_malformed_object_with_extra_field_cannot_be_cached(self):
        def invalid(url, headers, payload, timeout):
            content = json.dumps({"phrase": GOOD_LENGTH, "unrequested": "x"})
            return {"choices": [{"message": {"content": content}}]}
        t, path = self.make_translator(invalid)
        before = path.read_bytes()
        prof = copy.deepcopy(profiles()[0][1])
        prof["6_communication"]["turn_length"] = "very_long"
        tr, audit = t.translate(prof, diagnostics=True)
        self.assertNotEqual(tr["6_communication"]["turn_length"], GOOD_LENGTH)
        self.assertTrue(audit["flags"])
        self.assertEqual(path.read_bytes(), before)

    def test_violating_draft_is_caught_and_repaired_without_blocking(self):
        bad = "He always gives very long answers in every reply."
        mock = MockTransport(
            drafts=[bad, "Very long replies, often several sentences, rambling."],
            verdicts=[{"verdict": "revise", "issues": ["vague; no soft tendency or redirection cue"],
                       "revised_phrase": GOOD_LENGTH},
                      {"verdict": "pass", "issues": [], "revised_phrase": GOOD_LENGTH}])
        t, dict_path = self.make_translator(mock)
        prof = copy.deepcopy(profiles()[1][1])
        prof["6_communication"]["turn_length"] = "very_long"
        tr, audit = t.translate(prof, diagnostics=True)
        self.assertEqual(tr["6_communication"]["turn_length"], GOOD_LENGTH)
        self.assertEqual(audit["api_calls"], 4)
        self.assertAlmostEqual(audit["usage"]["cost_usd"], 0.0016)
        rec = next(r for r in audit["fields"] if r["path"] == "6_communication.turn_length")
        steps = [s["step"] for s in rec["review_traces"][0]["trace"]]
        self.assertEqual(steps[:3], ["draft", "gate_a", "repair_draft"])
        self.assertIn("adopt_verifier_revision", steps)
        gate = rec["review_traces"][0]["trace"][1]
        self.assertFalse(gate["pass"])
        self.assertTrue(any("gendered" in i for i in gate["issues"]))
        self.assertEqual(load_json(dict_path)["entries"]["6_communication.turn_length"]["very_long"]["phrase"], GOOD_LENGTH)
        scenario = cli.load_scenario("check_in_general", CONFIG)
        pt = renderer.render_patient(tr, scenario, t.routing)
        self.assertIn(GOOD_LENGTH, section(pt, "3.7"))
        self.assertNotIn("He always", pt)

    def test_failed_review_falls_back_without_caching(self):
        mock = MockTransport(drafts=["He always talks.", "She always talks.", "His replies always run long."])
        t, dict_path = self.make_translator(mock)
        prof = copy.deepcopy(profiles()[0][1])
        prof["6_communication"]["turn_length"] = "very_long"
        tr, audit = t.translate(prof, diagnostics=True)
        self.assertEqual(tr["6_communication"]["turn_length"], "Turn length recorded as very long.")
        self.assertNotIn("very_long", load_json(dict_path)["entries"]["6_communication.turn_length"])
        self.assertTrue(audit["flags"])

    def test_future_personal_fields_name_free_text_and_new_enum(self):
        mock = MockTransport(drafts=[GOOD_HOUSING],
                             verdicts=[{"verdict": "pass", "issues": [], "revised_phrase": GOOD_HOUSING}])
        t, dict_path = self.make_translator(mock)
        prof = copy.deepcopy(profiles()[0][1])
        b1 = prof["1_basic_info"]
        b1["name"] = "Tan Ah Kow"
        b1["preferred_name"] = "Uncle Tan"
        b1["pre_stroke_work_and_roles"] = "Worked as a bus captain for 30 years and looked after the grandchildren after school."
        b1["housing_type"] = "rental_public_flat"
        b1["hobby_note"] = "Enjoys morning walks at the park connector with neighbours."
        b1["children_count"] = 3
        tr, audit = t.translate(prof, diagnostics=True)
        self.assertEqual(list(tr["1_basic_info"]), list(b1))
        self.assertEqual(tr["1_basic_info"]["name"], "Tan Ah Kow")
        self.assertEqual(tr["1_basic_info"]["children_count"], 3)
        self.assertEqual(tr["1_basic_info"]["hobby_note"], b1["hobby_note"])
        self.assertEqual(tr["1_basic_info"]["housing_type"], GOOD_HOUSING)
        self.assertEqual(audit["api_calls"], 2)
        self.assertEqual(sorted(audit["unregistered_fields"]),
                         ["1_basic_info.children_count", "1_basic_info.hobby_note", "1_basic_info.housing_type"])
        saved = load_json(dict_path)["entries"]["1_basic_info.housing_type"]["rental_public_flat"]
        self.assertEqual(saved["status"], "auto_verified")
        sent = json.dumps([c[1] for c in mock.calls])
        self.assertNotIn("Tan Ah Kow", sent)
        self.assertNotIn("bus captain", sent)
        scenario = cli.load_scenario("check_in_general", CONFIG)
        pt = renderer.render_patient(tr, scenario, t.routing)
        tt = renderer.render_therapist(tr, scenario, t.routing)
        s31 = section(pt, "3.1")
        self.assertIn("- Name: Tan Ah Kow, addressed as Uncle Tan (case SYN-0001).", s31)
        self.assertIn("- Work and roles before the stroke: Worked as a bus captain", s31)
        self.assertIn(f"- Housing type: {GOOD_HOUSING}", s31)
        self.assertIn("- Hobby note: Enjoys morning walks", s31)
        self.assertIn("- Children count: 3.", s31)
        self.assertTrue(s31.rstrip().endswith("- Children count: 3."))
        self.assertIn("You play Uncle Tan", pt)
        self.assertEqual(section(pt, "3.1").split("\n", 1)[1], section(tt, "3.1").split("\n", 1)[1])
        self.assertTrue(tt.splitlines()[-1].startswith("Hello, Uncle Tan,"))
        self.assertIn("Uncle Tan is one of your participants", tt)
        self.assertNotIn("personal name not assigned", pt)


class TestSecretsAndSvg(unittest.TestCase):
    def test_urllib_status_classification_never_exposes_http_body_or_reason(self):
        from io import BytesIO
        from urllib.error import HTTPError
        from unittest.mock import patch
        for status in (401, 402, 404, 429, 503):
            body = BytesIO(b'{"error":{"message":"private error text"}}')
            failure = HTTPError("https://example.invalid", status, "private reason", {}, body)
            with self.subTest(status=status), patch("urllib.request.urlopen", side_effect=failure):
                client = OpenRouterClient("test-token", base_url="https://example.invalid")
                with self.assertRaises(LLMError) as caught:
                    client.structured(model="m", messages=[], schema_name="x", schema={}, temperature=0)
                error = caught.exception
                self.assertEqual(error.status_code, status)
                self.assertEqual(error.fatal, status in (401, 402, 404))
                self.assertIn(f"HTTP {status}", str(error))
                self.assertNotIn("private", str(error))
                self.assertEqual(client.calls, 1)
                self.assertFalse(client.usage_records[-1]["ok"])

    def test_legacy_configured_on_never_contacts_network_for_dictionary_hits(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch
        src = profiles()[0][1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = copy.deepcopy(CONFIG)
            cfg["defaults"]["llm_mode"] = "on"
            cfg["paths"]["env_files"] = []
            (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            (root / "case.json").write_text(json.dumps(src), encoding="utf-8")
            with patch.dict("os.environ", {}, clear=True), patch("socket.socket.connect", side_effect=AssertionError("network")), redirect_stdout(StringIO()):
                argv = ["--config", str(root / "config.json"), "--input", str(root / "case.json"),
                        "--output", str(root / "out"), "--emit-instances"]
                # No new calls for legacy "on". Missing narratives now block a formal export.
                self.assertEqual(cli.main(argv), 2)
                self.assertFalse((root / "out" / "instances").exists())
                self.assertEqual(load_json(root / "out" / "usage_summary.json")["api_calls"], 0)
                rc = cli.main([*argv, "--persona-mode", "draft"])
            self.assertEqual(rc, 0)
            self.assertEqual(load_json(root / "out" / "usage_summary.json")["api_calls"], 0)

    def test_api_key_never_in_errors(self):
        secret = "translator-error-redaction-test-token"

        def boom(url, headers, payload, timeout):
            raise RuntimeError(f"connection refused for {headers['Authorization']}")

        client = OpenRouterClient(secret, transport=boom)
        with self.assertRaises(LLMError) as ctx:
            client.structured(model="m", messages=[], schema_name="x", schema={}, temperature=0)
        self.assertNotIn(secret, str(ctx.exception))
        self.assertNotIn(secret, repr(client))

    def test_reasoning_effort_omitted_when_unset_and_validated(self):
        seen = []

        def ok_transport(url, headers, payload, timeout):
            seen.append(payload)
            return {"choices": [{"message": {"content": "{}"}}], "usage": {}}

        client = OpenRouterClient("translator-effort-test-token", transport=ok_transport)
        client.structured(model="m", messages=[], schema_name="x", schema={}, temperature=0)
        self.assertNotIn("reasoning", seen[-1])
        client.structured(model="m", messages=[], schema_name="x", schema={}, temperature=0, reasoning_effort="max")
        self.assertEqual(seen[-1]["reasoning"], {"effort": "max"})
        with self.assertRaises(ValueError):
            client.structured(model="m", messages=[], schema_name="x", schema={}, temperature=0,
                              reasoning_effort="ultra")

    def test_cost_summary_and_terminal_line(self):
        from core.llm_reviewer import format_cost_line, summarize_usage
        recs = [{"model": "m", "step": "drafter", "prompt_tokens": 10, "completion_tokens": 2, "cost_usd": 0.1},
                {"model": "m", "step": "verifier", "prompt_tokens": 10, "completion_tokens": 2, "cost_usd": 0.2}]
        s = summarize_usage(recs)
        self.assertEqual(s["cost_usd"], 0.3)  # Decimal sum, no float drift
        self.assertIn("$0.300000 USD", format_cost_line(s))
        s2 = summarize_usage(recs + [{"model": "m", "step": "drafter", "prompt_tokens": None,
                                      "completion_tokens": None, "cost_usd": None}])
        self.assertIn("subtotal: cost reported for 2/3 calls", format_cost_line(s2))
        none = summarize_usage([{"model": "m", "step": "drafter", "cost_usd": None}])
        self.assertIsNone(none["cost_usd"])
        self.assertIn("N/A", format_cost_line(none))
        zero = summarize_usage([])
        self.assertEqual(zero["cost_usd"], 0.0)
        self.assertIn("$0.000000 USD | 0 API call(s)", format_cost_line(zero))

    def test_cli_prints_total_cost_and_writes_usage_file(self):
        import contextlib
        import io
        out = Path(tempfile.mkdtemp(prefix="pt_cost_"))
        self.addCleanup(shutil.rmtree, out, ignore_errors=True)
        dict_path = out / "dict.json"
        shutil.copy(MODULE_DIR / "spec" / "clinical_sp_dictionary.json", dict_path)
        mock = MockTransport(drafts=[GOOD_LENGTH],
                             verdicts=[{"verdict": "pass", "issues": [], "revised_phrase": GOOD_LENGTH}])
        import os
        old = os.environ.get("OPENROUTER_API_KEY")
        os.environ["OPENROUTER_API_KEY"] = "translator-usage-test-token"
        self.addCleanup(lambda: os.environ.pop("OPENROUTER_API_KEY", None) if old is None
                        else os.environ.__setitem__("OPENROUTER_API_KEY", old))
        t = cli.build_translator(CONFIG, "auto", transport=mock, dictionary_path=dict_path, provider="openrouter")
        src = out / "in"
        src.mkdir()
        prof = copy.deepcopy(profiles()[0][1])
        prof["6_communication"]["turn_length"] = "very_long"
        (src / "p1.json").write_text(json.dumps(prof), encoding="utf-8")
        (src / "p2.json").write_text(json.dumps(profiles()[1][1]), encoding="utf-8")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            summary = cli.run([str(src)], out / "o", cli.load_scenario("check_in_general", CONFIG), t,
                              persona_mode="draft")
        last = buf.getvalue().strip().splitlines()[-1]
        self.assertTrue(last.startswith("[profile_translator] Total OpenRouter cost: $0.000800 USD | 2 API call(s)"), last)
        usage = load_json(out / "o" / "usage_summary.json")
        self.assertAlmostEqual(usage["cost_usd"], 0.0008)
        self.assertEqual(usage["api_calls"], 2)
        self.assertEqual(set(usage), {"profiles", "api_calls", "cost_usd", "cost_reported_calls",
                                      "prompt_tokens", "completion_tokens"})
        self.assertAlmostEqual(summary["cost_usd"], 0.0008)

    def test_env_file_lookup(self):
        import os
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        (tmp / ".env").write_text("# c\nOPENROUTER_API_KEY='translator-env-file-test-token'\n", encoding="utf-8")
        old = os.environ.pop("OPENROUTER_API_KEY", None)
        try:
            self.assertEqual(find_api_key([tmp / "missing.env", tmp / ".env"]), "translator-env-file-test-token")
        finally:
            if old is not None:
                os.environ["OPENROUTER_API_KEY"] = old

    def test_evidence_bank_definitions_with_and_without_pyyaml(self):
        path = WORKSPACE / "synthetic_profile_generator" / "evidence_bank.yaml"
        if not path.is_file():
            tmp = Path(tempfile.mkdtemp(prefix="pt_eb_"))
            self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
            path = tmp / "evidence_bank.yaml"
            path.write_text(
                "parameters:\n"
                "  stroke.strategic_location:\n"
                "    field: 2_stroke_severity_course.strategic_location\n"
                "    kind: table\n"
                "    note: 'WEAVER2021 strategic infarct locations'\n",
                encoding="utf-8",
            )
        bank = EvidenceBank(path)
        d = bank.definition("2_stroke_severity_course.strategic_location")
        self.assertIn("table", d["kind"])
        self.assertIn("WEAVER2021", d["note"])
        fb = _fallback_params(path)
        self.assertEqual(fb["stroke.strategic_location"]["field"], "2_stroke_severity_course.strategic_location")
        self.assertTrue(any("WEAVER2021" in n for n in fb["stroke.strategic_location"]["notes"]))

    def test_architecture_svg_parses(self):
        tree = ET.parse(MODULE_DIR / "architecture.svg")
        self.assertTrue(tree.getroot().tag.endswith("svg"))
        text = "".join(tree.getroot().itertext())
        for word in ("Tier 0A", "Tier 1", "Tier 2", "Drafter", "Gate A", "Verifier"):
            self.assertIn(word, text)


if __name__ == "__main__":
    unittest.main()
