"""Translate synthetic PSCI profiles and optionally render paired role prompts.

Check thirteen narrative slots (including Section 3.8) and derive up to five patient-only priorities before publishing.
Use --persona-mode local to fill blanks offline, or draft for incomplete previews.

Examples (run from the LLM Study workspace root):
  python -B profile_translator/translate.py --input path/to/raw --persona-mode local --clean-dir Output/translated
  python -B profile_translator/translate.py --input path/to/one.json --persona-mode llm --agenda-mode llm --patients-only --patient-out Output/translated/syn_0001.translated.json
  python -B profile_translator/translate.py --input path/to/raw --persona-mode local --emit-instances --output Output/local
  python -B profile_translator/translate.py --persona-mode draft --llm-mode off --output Output/draft
  python -B profile_translator/translate.py --input path/to/raw --patches reviewed.json --llm-mode off --output Output/replay
  python -B profile_translator/translate.py --check-coverage
"""
from __future__ import annotations

import argparse
from copy import copy, deepcopy
from contextlib import nullcontext
import json
import os
import sys
from time import monotonic
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
WORKSPACE = MODULE_DIR.parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from core import agenda, bundle, persona, renderer  # noqa: E402
from core.linter import lint_phrase  # noqa: E402
from core.llm_reviewer import (DEFAULT_OPENAI_CONFIG, EvidenceBank, LLMError, OpenRouterClient, SelfReviewer,  # noqa: E402
                               find_api_key, format_cost_line, has_configured_var, is_openrouter_url)
from core.progress import Progress, exclusive_run, heartbeat  # noqa: E402
from core.translator import (SECTION_KEYS, DictionaryStore, ProfileTranslator, TranslationError,  # noqa: E402
                             atomic_write_bytes, billing_totals, dump_json_bytes, get_path,
                             load_generator_vocabulary, load_json, sha256_bytes)


def ws_path(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else (WORKSPACE / p)


def load_config(path: Path | None = None) -> dict:
    return load_json(path or MODULE_DIR / "config.json")


def load_scenario(name_or_path: str, config: dict) -> dict:
    p = Path(name_or_path)
    if not p.suffix:
        p = ws_path(config["paths"]["scenarios_dir"]) / f"{name_or_path}.json"
    elif not p.is_absolute():
        p = ws_path(p) if not p.exists() else p
    scn = load_json(p)
    for key in ("id", "category", "mode", "max_rounds", "therapist_identity", "shared", "patient", "therapist"):
        if key not in scn:
            raise ValueError(f"scenario {p.name} is missing '{key}'")
    if scn["mode"] not in ("continuation", "new_activity") or not renderer.SAFE_ID_RE.fullmatch(scn["category"]):
        raise ValueError(f"scenario {p.name} has an invalid mode or category")
    return scn


def collect_profiles(inputs: list[str], *, strict: bool = False) -> list[tuple[str, dict, str]]:
    """Single files are read as given (a batch file with a 'profiles' list is accepted when passed explicitly).
    Directories are read non-recursively, so output/profile/batches/ is skipped unless passed explicitly."""
    items = []
    for raw in inputs:
        p = ws_path(raw) if not Path(raw).exists() else Path(raw)
        files = sorted(x for x in p.glob("*.json") if x.is_file()) if p.is_dir() else [p]
        for f in files:
            data = f.read_bytes()
            obj = json.loads(data.decode("utf-8"))
            digest = sha256_bytes(data)
            if isinstance(obj, dict) and all(isinstance(obj.get(k), dict) for k in SECTION_KEYS):
                items.append((f.name, obj, digest))
            elif not p.is_dir():
                profiles = obj.get("profiles") if isinstance(obj, dict) else obj if isinstance(obj, list) else None
                if not isinstance(profiles, list):
                    raise ValueError(f"{f.name}: not a profile or a batch with a 'profiles' list")
                for i, prof in enumerate(profiles):
                    if isinstance(prof, dict) and all(isinstance(prof.get(k), dict) for k in SECTION_KEYS):
                        items.append((f"{f.name}#{i}", prof, digest))
                    elif strict:
                        raise TranslationError(f"{f.name}#{i}: invalid profile, expected all seven blocks")
            elif strict:
                raise TranslationError(f"{f.name}: expected one raw profile per file, or pass the batch file directly")
    return items


def resolve_llm_config(config: dict, provider: str | None = None) -> tuple[str, dict, str | None]:
    """Select OpenAI or OpenRouter credentials and settings.

    Discovery priority (when provider is auto/None):
    1. Explicit custom `openrouter.api_key_env` (used by unit test fixtures).
    2. `OPENAI_API_KEY` across environment variables and configured `.env` files
       (unless `openai.base_url` was explicitly pointed at OpenRouter).
    3. `OPENROUTER_API_KEY` across environment variables and configured `.env` files.
    4. Default to OpenAI (`key=None`) when neither credential is set.
    """
    paths = config["paths"]
    env_paths = [ws_path(p) for p in paths.get("env_files", [])]
    orc = dict(config["openrouter"])
    oac = {**DEFAULT_OPENAI_CONFIG, **(config.get("openai") or {})}
    if has_configured_var(env_paths, "OPENAI_MODEL"):
        model_override = find_api_key(env_paths, "OPENAI_MODEL")
        if model_override:
            oac["drafter_model"] = model_override
            oac["verifier_model"] = model_override

    chosen = (provider or os.environ.get("PROFILE_TRANSLATOR_PROVIDER") or config.get("provider") or "auto").strip().lower()
    if chosen not in ("auto", "openai", "openrouter"):
        raise ValueError(f"Unsupported LLM provider {chosen!r}; expected 'auto', 'openai' or 'openrouter'")

    oa_env = oac.get("api_key_env", "OPENAI_API_KEY")
    or_env = orc.get("api_key_env", "OPENROUTER_API_KEY")

    if chosen == "openai":
        return "openai", oac, find_api_key(env_paths, oa_env)
    if chosen == "openrouter":
        return "openrouter", orc, find_api_key(env_paths, or_env)

    if or_env != "OPENROUTER_API_KEY":
        return "openrouter", orc, find_api_key(env_paths, or_env)
    if is_openrouter_url(oac.get("base_url", "")):
        return "openrouter", orc, find_api_key(env_paths, or_env)

    oa_key = find_api_key(env_paths, oa_env)
    or_key = find_api_key(env_paths, or_env)
    if oa_key and (not or_key or oa_key != or_key or has_configured_var(env_paths, oa_env)):
        return "openai", oac, oa_key
    if or_key:
        return "openrouter", orc, or_key
    return "openai", oac, None


def build_translator(config: dict, llm_mode: str, *, transport=None, dictionary_path: Path | None = None,
                     allow_unresolved: bool = False, provider: str | None = None) -> ProfileTranslator:
    paths, orc = config["paths"], config["openrouter"]
    routing = load_json(ws_path(paths["field_routing"]))
    store = DictionaryStore(dictionary_path or ws_path(paths["dictionary"]))
    reviewer = None
    active_provider = "offline"
    drafter_model = orc["drafter_model"]
    verifier_model = orc["verifier_model"]
    if llm_mode == "auto":
        active_provider, llm_cfg, key = resolve_llm_config(config, provider=provider)
        drafter_model = llm_cfg["drafter_model"]
        verifier_model = llm_cfg["verifier_model"]
        client = OpenRouterClient(key, base_url=llm_cfg["base_url"], transport=transport,
                                  timeout=llm_cfg["timeout_seconds"], provider=active_provider)
        eb_path = ws_path(paths["evidence_bank"]) if paths.get("evidence_bank") else None
        is_or = active_provider == "openrouter"
        reviewer = SelfReviewer(client, EvidenceBank(eb_path),
                                drafter_model=drafter_model, verifier_model=verifier_model,
                                max_repair_rounds=int(llm_cfg["max_repair_rounds"]),
                                drafter_temperature=float(llm_cfg["drafter_temperature"]),
                                drafter_reasoning_effort=llm_cfg.get("drafter_reasoning_effort") if is_or else None,
                                verifier_reasoning_effort=llm_cfg.get("verifier_reasoning_effort") if is_or else None)
    return ProfileTranslator(routing, store, llm_mode=llm_mode, reviewer=reviewer,
                             drafter_model=drafter_model, verifier_model=verifier_model,
                             allow_unresolved=allow_unresolved, provider=active_provider)


def run(inputs: list[str], output: Path, scenario: dict, translator: ProfileTranslator, *,
        id_template: str = "{case}", manifest_version: str = "role-prompts/1", quiet: bool = False,
        emit_instances: bool = False, persona_mode: str = "check", patches_path: Path | None = None,
        include_unpatched: bool = False, resume: bool = False, include_agenda: bool = True,
        agendas_path: Path | None = None, agenda_mode: str = "local",
        patient_out: Path | None = None, bundle_out: Path | None = None,
        patients_only: bool = False, single_json_only: bool = False) -> dict:
    """Validate the whole batch before publishing. Incomplete previews require draft mode."""
    patients_only = bool(patients_only or single_json_only)
    if patient_out is not None and bundle_out is not None and Path(patient_out).resolve() != Path(bundle_out).resolve():
        raise TranslationError("Conflicting --patient-out and --bundle-out paths")
    target_patient_file = Path(patient_out) if patient_out is not None else (
        Path(bundle_out) if bundle_out is not None else None
    )
    if patients_only and emit_instances:
        raise TranslationError("--patients-only cannot be combined with --emit-instances")
    if agenda_mode not in ("local", "llm"):
        raise TranslationError("Invalid agenda mode")
    if agenda_mode == "llm":
        if not include_agenda or agendas_path or persona_mode == "draft":
            raise TranslationError("--agenda-mode llm requires a formal export without --no-agenda or --agendas")
        if translator.llm_mode != "auto" or not translator.reviewer:
            raise TranslationError("--agenda-mode llm requires --llm-mode auto")
    online = persona_mode == "llm" or agenda_mode == "llm"
    if resume and not online:
        raise TranslationError("--resume requires --persona-mode llm or --agenda-mode llm")
    if persona_mode == "local" and not online and translator.llm_mode != "off":
        raise TranslationError("--persona-mode local requires --llm-mode off")
    if agendas_path and not include_agenda:
        raise TranslationError("Cannot combine --agendas and --no-agenda")
    with exclusive_run(output) if online else nullcontext():
        summary = _run(inputs, output, scenario, translator, id_template, manifest_version, quiet,
                       emit_instances, persona_mode, patches_path, include_unpatched, resume, include_agenda,
                       agendas_path, agenda_mode, target_patient_file, patients_only)
    if patients_only and summary.get("patient_files"):
        (output / ".run.lock").unlink(missing_ok=True)
        (output / "checkpoint.json").unlink(missing_ok=True)
        (output / "progress.json").unlink(missing_ok=True)
        try:
            if output.is_dir() and not any(output.iterdir()):
                output.rmdir()
        except OSError:
            pass
    return summary


def _run(inputs, output, scenario, translator, id_template, manifest_version, quiet,
         emit_instances, persona_mode, patches_path, include_unpatched, resume, include_agenda,
         agendas_path, agenda_mode, target_patient_file, patients_only):
    if persona_mode not in persona.MODES:
        raise TranslationError("Invalid persona mode")
    if persona_mode == "llm" and (translator.llm_mode != "auto" or not translator.reviewer):
        raise TranslationError("--persona-mode llm requires --llm-mode auto")
    if emit_instances and agenda.HEADING in json.dumps(scenario):
        raise TranslationError("Remove [Patient Agenda] from the scenario. It belongs to the patient profile.")
    profiles = collect_profiles(inputs, strict=persona_mode != "draft")
    if not profiles:
        raise TranslationError("no profile JSON found in the input")
    paths = persona.slot_paths(translator.routing)
    patch_out = output / "persona_patches.json"
    partial_out = output / "partial_persona_patches.json"
    agenda_out = output / "patient_agendas.json"
    for target in ([patch_out] if resume else [patch_out, partial_out]):
        if target.exists():
            raise TranslationError(f"Existing {target.name}. Use --patches and a fresh --output to preserve it.")
    if agenda_out.exists():
        raise TranslationError("Existing patient_agendas.json. Use --agendas and a fresh --output to preserve it.")
    if not resume and (output / "checkpoint.json").exists():
        raise TranslationError("Found an existing checkpoint. Use --resume or a fresh output directory.")
    patches = persona.read_patches(patches_path, paths)
    seen, seen_ids, cases = set(), set(), []
    for ordinal, (_, prof, _) in enumerate(profiles, 1):
        if any(isinstance(get_path(prof, key), str) for key, rule in translator.fields.items()
               if rule["tier"] == "1"):
            raise TranslationError("Expected raw Stage 1 profiles with numeric scores, not previously translated JSON")
        if not isinstance(prof.get("id"), str) or not prof["id"].strip():
            if persona_mode != "draft" or patches:
                raise TranslationError("A stable id is required for persona completion")
            prof = {**prof, "id": f"case_{ordinal:04d}"}
        case = renderer.instance_id_for(prof["id"], "{case}")
        iid = renderer.instance_id_for(prof["id"], id_template, scenario["id"])
        if case in seen or iid.casefold() in seen_ids:
            raise TranslationError(f"Duplicate case or instance id: {iid}")
        seen.add(case)
        seen_ids.add(iid.casefold())
        cases.append((prof, case, iid))
        if target_patient_file is not None and len(cases) > 1:
            raise TranslationError(
                f"--patient-out is for a single patient (got {len(cases)} patients); "
                "use --clean-dir <DIR> (or --output <DIR> --patients-only) so each patient gets its own <case>.translated.json file."
            )
    if patches_path and not any(p["id"] in patches for p, _, _ in cases):
        raise TranslationError("No patch id matches the selected cases")
    if (persona_mode == "llm" or agenda_mode == "llm") and patches_path and not include_unpatched:
        uncovered = [p for p, _, _ in cases if p["id"] not in patches
                     and (agenda_mode == "llm" or any(persona.missing(get_path(p, k)) for k in paths))]
        if uncovered:
            raise TranslationError(f"{len(uncovered)} input cases have no matching patch id. Narrow --input "
                                   "or use --include-unpatched to request completion for them too.")
    tdir, idir, sdir = output / "translated_profiles", output / "instances", output / "section3"
    exports, staged, entries, agendas, patient_docs = [], [], [], [], []
    start_call = len(translator.usage_records)
    # Check the whole input before any model call, including conflicts late in a batch.
    prepared = [(*persona.prepare(raw, translator, patches.get(raw["id"])), case, iid)
                for raw, case, iid in cases]
    supplied_agendas = agenda.read_bundle(agendas_path) if agendas_path else {}
    if agendas_path:
        for prof, _, _, _ in prepared:
            if prof["id"] not in supplied_agendas:
                raise TranslationError(f"{prof['id']}: missing from --agendas")
            if any(persona.missing(get_path(prof, key)) for key in paths):
                raise TranslationError("Replay --agendas with complete profiles or their original --patches")
            if agenda.basis_hash(prof) != supplied_agendas[prof["id"]]["basis_sha256"]:
                raise TranslationError(f"{prof['id']}: agenda belongs to a different profile or narrative")
    reports = [r for _, r, _, _ in prepared]
    invalid_input = any(r["issues"] for r in reports)
    if agenda_mode == "llm" and persona_mode == "check":
        invalid_input |= any(persona.missing(get_path(p, key)) for p, _, _, _ in prepared for key in paths)
    progress = None
    if persona_mode == "llm" or agenda_mode == "llm":
        options = {"scenario": scenario, "manifest_version": manifest_version, "emit_instances": emit_instances}
        if agenda_mode == "llm":
            options.update(agenda_mode=agenda_mode, persona_mode=persona_mode, agenda_prompt=agenda.INSTRUCTIONS)
        if not include_agenda or supplied_agendas:
            options.update(include_agenda=include_agenda, agendas=supplied_agendas)
        progress = Progress(output, prepared, translator, paths, resume=resume, options=options)
        progress.save("running")
        if not quiet:
            print(f"Checkpoint: {progress.file} | {len(progress.completed)}/{len(cases)} already completed",
                  file=sys.stderr, flush=True)

    # Rebuild completed cases locally only. An edited dictionary must never
    # trigger a new charge for a previously completed case.
    local = copy(translator)
    local.llm_mode, local.reviewer = "off", None
    stopped = None
    interrupted = False
    for index, (prof, report, case, iid) in enumerate(prepared, 1):
        pid = report["id"]
        if stopped:
            report["missing_after"] = [k for k in paths if persona.missing(get_path(prof, k))]
            report["issues"].append("not_processed_after_stop")
            continue
        started = monotonic()

        def notify(message):
            if not quiet:
                print(f"[{index}/{len(cases)}] {pid} | {message}", file=sys.stderr, flush=True)

        cached = progress is not None and pid in progress.completed
        priorities = []
        notify("restoring saved case" if cached else "checking fields")
        if progress:
            progress.save("running", prof, report)
        try:
            with heartbeat(notify) if translator.reviewer and not quiet else nullcontext():
                persona.complete(prof, translator, report,
                                 allow_llm=persona_mode == "llm" and not invalid_input and not cached,
                                 allow_local=persona_mode == "local" and not invalid_input,
                                 notify=notify)
                if "persona_client_unavailable" in report["issues"]:
                    prov_lbl = translator.reviewer.client.provider_label if translator.reviewer else "LLM"
                    stopped = f"No {prov_lbl} credentials available to the translator (set OPENAI_API_KEY or OPENROUTER_API_KEY)"
                if persona_mode == "draft" or not (invalid_input or report["issues"]):
                    if report["generated"] and not report.get("restored"):
                        # Preserve a paid response even if translation subsequently stops.
                        progress.save("translating", prof, report)
                    engine = local if cached or persona_mode == "local" else translator
                    translated, audit = engine.translate(prof, diagnostics=True)
                    sec3 = renderer.build_section3_json(translated, translator.routing)
                    report["issues"].extend(persona.verify_rendered(prof, translated, sec3, translator.routing, audit))
                    if include_agenda and (persona_mode != "draft" or emit_instances) and not report["issues"]:
                        supplied = supplied_agendas.get(pid)
                        if agenda_mode == "llm":
                            basis = agenda.basis_hash(prof)
                            if pid in progress.agendas:
                                record = progress.agendas[pid]
                                if record["basis_sha256"] != basis:
                                    raise agenda.AgendaError("Cached agenda belongs to a different profile")
                                priorities = record["items"]
                            elif cached:
                                raise agenda.AgendaError("Completed case missing its cached agenda")
                            else:
                                priorities = agenda.generate(prof, translator, report, notify)
                                progress.agendas[pid] = {"basis_sha256": basis, "items": priorities}
                                progress.save("rendering", prof, report)
                        else:
                            priorities = supplied["items"] if supplied else agenda.compose(prof)
                        report["agenda_source"] = "file" if supplied else agenda_mode
                        report["agenda_items"] = len(priorities)
                        report["agenda_sha256"] = renderer.sha256_text(agenda.render(priorities))
                    translated["patient_agenda"] = {
                        "guidance": agenda.GUIDANCE,
                        "items": list(priorities) if (include_agenda and persona_mode != "draft" and not report["issues"]) else [],
                    }
                    if persona_mode != "draft" and not report["issues"]:
                        bundle.build_replacement_blocks(
                            translated,
                            sec3,
                            agenda_items=priorities,
                            routing=translator.routing,
                            require_section38=True,
                        )
                    if emit_instances:
                        patient = renderer.render_patient(translated, scenario, translator.routing, agenda_items=priorities)
                        therapist = renderer.render_therapist(translated, scenario, translator.routing)
                        if (patient.count(agenda.HEADING) != int(bool(priorities)) or agenda.HEADING in therapist
                                or any(text in therapist for text in priorities)):
                            raise agenda.AgendaError("Duplicate or shared Patient Agenda. Check the profile and scenario.")
        except LLMError as exc:
            prov_lbl = translator.reviewer.client.provider_label if translator.reviewer else "OpenRouter"
            stopped = str(exc) if exc.fatal else f"{prov_lbl} request failed"
            report["issues"].append(f"http_{exc.status_code}" if exc.status_code else "model_unavailable")
        except KeyboardInterrupt:
            stopped, interrupted = "interrupted by user", True
            report["issues"].append("interrupted")
        except TranslationError as exc:
            if persona_mode == "draft":
                raise
            field = str(exc).split(" = ", 1)[0]
            if isinstance(exc, agenda.AgendaError):
                report["issues"].append("invalid_patient_agenda")
            elif persona_mode == "local" and "missing_after" not in report:
                report["missing_after"] = [k for k in paths if persona.missing(get_path(prof, k))]
                report["issues"].append("local_persona_failed")
                notify(str(exc))
            else:
                report["issues"].append(f"{field}:unresolved_term" if field in translator.fields else "translation_failed")

        if stopped:
            report["missing_after"] = [k for k in paths if persona.missing(get_path(prof, k))]
            notify(f"STOP | {stopped}")
            if progress:
                progress.save("interrupted" if interrupted else "stopped", prof, report, error=stopped)
            continue
        if persona_mode != "draft" and (invalid_input or report["issues"]):
            if not report["issues"]:
                report["issues"].append("blocked_by_other_input")
            notify("not saved | " + ", ".join(report["issues"]))
            if progress:
                progress.save("running", prof, report, error=report["issues"][0])
            continue
        staged.append((tdir / f"{case}.translated.json", dump_json_bytes(translated)))
        staged.append((sdir / f"{case}.section3.json", dump_json_bytes(sec3)))
        if "agenda_source" in report:
            agendas.append({"id": pid, "basis_sha256": agenda.basis_hash(prof), "items": priorities})
        if emit_instances:
            staged.extend([(idir / iid / "patient.txt", patient.encode("utf-8")),
                           (idir / iid / "therapist.txt", therapist.encode("utf-8"))])
            entries.append(renderer.manifest_entry(iid, scenario, patient, therapist, profile_id=pid))
        patch_record = {"id": pid, "basis_sha256": report["basis_sha256"],
                        "patch": {k: get_path(prof, k) for k in paths}}
        if not report["issues"]:
            exports.append(patch_record)
        patient_docs.append((case, deepcopy(translated)))
        if progress:
            progress.save("running", prof, report, passed=True)
        notify(f"{'checkpoint saved' if progress else 'checked'} | {monotonic()-started:.1f}s")

    # An incomplete case blocks the entire formal export. Keep the field-level
    # report and the cost of rejected calls, even when no instance is released.
    ready = all(not r["issues"] for r in reports)
    publish = ready or (persona_mode == "draft" and not stopped)
    usage = progress.usage() if progress else billing_totals(translator.usage_summary(start_call))
    quality = {
        "mode": persona_mode, "ready": ready, "profiles": len(cases),
        "missing_before": sum(len(r["missing_before"]) for r in reports),
        "missing_after": sum(len(r["missing_after"]) for r in reports),
        "filled_from_patch": sum(len(r["from_patch"]) for r in reports),
        "filled_locally": sum(len(r["from_local"]) for r in reports),
        "filled_by_llm": sum(len(r["generated"]) for r in reports),
        "agenda_mode": ("file" if agendas_path else agenda_mode) if include_agenda else "off",
        "agenda_calls": sum(r["agenda_calls"] for r in reports),
        "agenda_items": sum(len(row["items"]) for row in agendas) if publish else 0,
        "patient_agendas": len(agendas) if publish else 0,
        "distinct_patient_agendas": len({tuple(row["items"]) for row in agendas}) if publish else 0,
        "persona_calls": sum(r["persona_calls"] for r in reports),
        "failed_profiles": sum(bool(r["issues"]) and "not_processed_after_stop" not in r["issues"]
                               for r in reports),
        "not_processed": sum("not_processed_after_stop" in r["issues"] for r in reports),
        "cases": reports,
    }
    if persona_mode == "llm":
        quality["persona_model"] = translator.reviewer.drafter_model
    if agenda_mode == "llm":
        quality["agenda_model"] = translator.reviewer.drafter_model
    if stopped:
        quality["stopped_reason"] = stopped
    manifest = None
    written_patient_files: list[Path] = []
    usage_doc = {"profiles": len(cases), **usage}
    if publish:
        if patients_only:
            if target_patient_file is not None:
                _, tdoc = patient_docs[0]
                atomic_write_bytes(target_patient_file, dump_json_bytes(tdoc))
                written_patient_files.append(target_patient_file)
            else:
                for case_name, tdoc in patient_docs:
                    p_path = output / f"{case_name}.translated.json"
                    atomic_write_bytes(p_path, dump_json_bytes(tdoc))
                    written_patient_files.append(p_path)
            if progress:
                (output / "checkpoint.json").unlink(missing_ok=True)
                (output / "progress.json").unlink(missing_ok=True)
        else:
            for path, body in staged:
                atomic_write_bytes(path, body)
            if emit_instances:
                manifest = renderer.write_manifest(idir, entries, manifest_version)
            written_patient_files.extend(tdir / f"{case_name}.translated.json" for case_name, _ in patient_docs)
            if target_patient_file is not None:
                _, tdoc = patient_docs[0]
                if not written_patient_files or target_patient_file.resolve() != written_patient_files[0].resolve():
                    atomic_write_bytes(target_patient_file, dump_json_bytes(tdoc))
                    written_patient_files = [target_patient_file]
    if not patients_only:
        if ready and persona_mode != "draft":
            atomic_write_bytes(patch_out, dump_json_bytes({"schema": persona.PATCH_SCHEMA, "profiles": exports}))
            if agendas:
                atomic_write_bytes(agenda_out, dump_json_bytes({
                    "schema": agenda.SCHEMA, "audience": "patient_only", "guidance": agenda.GUIDANCE,
                    "profiles": agendas}))
        elif not ready and progress and exports:
            # Reuse successful cases explicitly on retry without paying for them twice.
            atomic_write_bytes(partial_out, dump_json_bytes({"schema": persona.PATCH_SCHEMA, "profiles": exports}))
        atomic_write_bytes(output / "completeness_report.json", dump_json_bytes(quality))
        atomic_write_bytes(output / "usage_summary.json", dump_json_bytes(usage_doc))
        if progress and not stopped:
            progress.save("completed" if ready else "incomplete")
    elif progress and not publish and not stopped:
        progress.save("incomplete")
    out_display = (
        written_patient_files[0]
        if (patients_only and target_patient_file is not None and written_patient_files)
        else output
    )
    summary = {"profiles": len(cases), "api_calls": usage["api_calls"],
               "section3_files": (0 if patients_only else len(cases)) if publish else 0,
               "patient_files": [str(p) for p in written_patient_files],
               "cost_usd": usage["cost_usd"],
               "patient_agendas": quality["patient_agendas"], "filled_locally": quality["filled_locally"],
               "agenda_calls": quality["agenda_calls"], "agenda_items": quality["agenda_items"],
               "output": str(out_display),
               "ready": ready, "missing_after": quality["missing_after"],
               "failed_profiles": quality["failed_profiles"], "not_processed": quality["not_processed"],
               "usage": usage}
    if len(written_patient_files) == 1:
        summary["patient_file"] = str(written_patient_files[0])
    if stopped:
        summary["stopped_reason"] = stopped
    if manifest is not None:
        summary["manifest_instances"] = len(manifest["instances"])
    if not quiet:
        if not ready:
            detail = (
                f". Stopped: {stopped}" if stopped else ""
            ) if patients_only else f". See {output / 'completeness_report.json'}"
            print("INCOMPLETE: " + ("draft only" if publish else "formal export blocked") + detail, file=sys.stderr)
        print(json.dumps({k: v for k, v in summary.items() if k != "usage"}, ensure_ascii=False))
        cost_label = "OpenAI" if translator.provider == "openai" else "OpenRouter"
        print(format_cost_line(usage, provider_label=cost_label), flush=True)
    if interrupted:
        raise KeyboardInterrupt
    return summary


def check_coverage(config: dict) -> int:
    routing = load_json(ws_path(config["paths"]["field_routing"]))
    store = DictionaryStore(ws_path(config["paths"]["dictionary"]))
    vocab = load_generator_vocabulary(WORKSPACE)
    missing, bad = [], []
    for path, values in sorted(vocab.items()):
        if routing["fields"].get(path, {}).get("tier") != "2":
            continue
        for v in sorted(values):
            if v in store.sentinels(path):
                continue
            e = store.lookup(path, v)
            if e is None:
                missing.append(f"{path}={v}")
            elif lint_phrase(e["phrase"], path, v):
                bad.append(f"{path}={v}: {lint_phrase(e['phrase'], path, v)}")
    print(json.dumps({"missing": missing, "lint_failures": bad}, indent=2, ensure_ascii=False))
    return 1 if (missing or bad) else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--input", action="append", help="Profile JSON file or directory (repeatable).")
    ap.add_argument("--output", default=None, help="Output directory (default from config.json).")
    ap.add_argument("--scenario", default=None,
                    help="Scenario name in spec/scenarios/ or a path to a scenario JSON (used with --emit-instances).")
    ap.add_argument("--emit-instances", action="store_true",
                    help="Also render full patient.txt / therapist.txt + manifest.json for patient_simulator. "
                         "Default case outputs are translated JSON and section3 JSON.")
    ap.add_argument("--llm-mode", choices=("auto", "off"), default=None)
    ap.add_argument("--provider", choices=("auto", "openai", "openrouter"), default="auto",
                    help="LLM provider when --llm-mode auto: auto-detect OPENAI_API_KEY then OPENROUTER_API_KEY.")
    ap.add_argument("--persona-mode", choices=persona.MODES, default="check",
                    help="check (default) blocks incomplete cases. local fills blanks offline. llm sends structured synthetic facts "
                         "to draft missing slots. draft allows incomplete previews.")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--agenda-mode", choices=("local", "llm"), default="local",
                       help="Derive up to five priorities locally, or use llm to send the thirteen synthetic narrative fields to OpenAI/OpenRouter.")
    group.add_argument("--no-agenda", action="store_true", help="Omit the private agenda for legacy exports.")
    group.add_argument("--agendas", type=Path, help="Replay reviewed patient_agendas.json for matching complete cases.")
    ap.add_argument("--clean-dir", type=Path, default=None,
                    help="Write ONLY clean per-patient <case>.translated.json files into this directory with no extra subfolders or sidecar files.")
    ap.add_argument("--patient-out", "--bundle-out", dest="patient_out", type=Path, default=None,
                    help="Write ONE single patient's clean translated JSON to this file (requires 1 input patient).")
    ap.add_argument("--patients-only", "--single-json", "--single-json-only", dest="patients_only", action="store_true",
                    help="Emit ONLY one clean translated JSON file per patient (<output>/<case>.translated.json, or --patient-out for 1 patient) with no extra subfolders or batch files.")
    ap.add_argument("--patches", type=Path, help="Apply case-specific free text before checking completeness.")
    ap.add_argument("--resume", action="store_true",
                    help="Continue from checkpoint.json in the same --output with the same cases and options.")
    ap.add_argument("--include-unpatched", action="store_true",
                    help="Also request LLM completion for input IDs absent from --patches.")
    ap.add_argument("--instance-id-template", default=None, help="Default '{case}'; '{case}_{scenario}' keeps scenarios apart.")
    ap.add_argument("--allow-unresolved", action="store_true",
                    help="With --llm-mode off, render unknown enum values with a neutral fallback instead of failing.")
    ap.add_argument("--check-coverage", action="store_true",
                    help="Check that the dictionary covers every Tier 2 value in the generator and passes Gate A.")
    args = ap.parse_args(argv)
    config = load_config(args.config)
    if args.check_coverage:
        return check_coverage(config)
    d = config["defaults"]
    try:
        scenario = load_scenario(args.scenario or d["scenario"], config)
        configured_mode = "auto" if d["llm_mode"] == "on" else d["llm_mode"]
        mode = args.llm_mode or ("auto" if args.agenda_mode == "llm" else
                                 "off" if args.persona_mode == "local" else configured_mode)
        translator = build_translator(config, mode, allow_unresolved=args.allow_unresolved, provider=args.provider)
        patient_out = ws_path(args.patient_out) if args.patient_out else None
        target_output = ws_path(args.clean_dir) if args.clean_dir else ws_path(args.output or config["paths"]["output"])
        patients_only = bool(args.patients_only or args.clean_dir is not None)
        summary = run(args.input or [config["paths"]["input"]], target_output,
                      scenario, translator, id_template=args.instance_id_template or d["instance_id_template"],
                      manifest_version=d["manifest_version"], emit_instances=args.emit_instances,
                      persona_mode=args.persona_mode, patches_path=ws_path(args.patches) if args.patches else None,
                      include_unpatched=args.include_unpatched, resume=args.resume,
                      include_agenda=not args.no_agenda, agendas_path=ws_path(args.agendas) if args.agendas else None,
                      agenda_mode=args.agenda_mode, patient_out=patient_out, patients_only=patients_only)
        if summary.get("stopped_reason") or (not summary["ready"] and args.persona_mode != "draft"):
            return 2
    except KeyboardInterrupt:
        print("Stopped. Use --resume for this output directory if checkpoint.json is present.", file=sys.stderr)
        return 130
    except (TranslationError, ValueError, OSError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
