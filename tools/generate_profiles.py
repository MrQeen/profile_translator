#!/usr/bin/env python3
"""One-click pipeline: generate stratified synthetic PSCI patient(s) and translate into two clean folders.

Under `<out_dir>` (default: `output/`), creates strictly TWO folders and zero extra files:
  1. `<out_dir>/synthetic/<case>.json`            — raw Stage-1 generator profile per patient (with Axis A x Axis B stratum)
  2. `<out_dir>/translated/<case>.translated.json` — clean translated profile per patient (`1_basic_info`..`8_personal_routines_and_style` + `patient_agenda`, without `salient_bottleneck_hints`)

By default, samples across the 12 canonical Axis A (`stroke.severity`: mild/moderate/severe) x
Axis B (`cognition.overall`: mild_vci/major_vci) x `phase` (subacute/chronic) strata so `stratum`
is always informative and non-empty.

Examples:
  python -B profile_translator/tools/generate_profiles.py
  python -B profile_translator/tools/generate_profiles.py --n 3 --seed 20261215 --out-dir output
  python -B profile_translator/tools/generate_profiles.py --n 2 --stratum mild_stroke_major_vci --out-dir output
  python -B profile_translator/tools/generate_profiles.py --n 12 --persona-mode local --out-dir output/offline_12
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import random
import re
import secrets
import subprocess
import sys
import tempfile
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
TRANSLATOR_DIR = TOOLS_DIR.parent
WORKSPACE = TRANSLATOR_DIR.parent
GENERATOR_SCRIPT = WORKSPACE / "synthetic_profile_generator" / "synthetic.py"

if str(TRANSLATOR_DIR) not in sys.path:
    sys.path.insert(0, str(TRANSLATOR_DIR))

import translate as cli  # noqa: E402
from core import renderer  # noqa: E402
from core.translator import (SECTION_KEYS, TranslationError, atomic_write_bytes,  # noqa: E402
                             dump_json_bytes, enrich_stratum, load_json)

SEVERITIES = ("mild", "moderate", "severe")
VCI_LEVELS = ("mild_vci", "major_vci")
PHASES = ("subacute", "chronic")
CELLS_12 = tuple((s, v, p) for s in SEVERITIES for v in VCI_LEVELS for p in PHASES)
CELL_BY_12_ID = {f"{s}_stroke_{v}_{p}": (s, v, p) for s, v, p in CELLS_12}
CELLS_BY_6_ID: dict[str, list[tuple[str, str, str]]] = {}
for _s in SEVERITIES:
    for _v in VCI_LEVELS:
        _pair = [(_s, _v, "subacute"), (_s, _v, "chronic")]
        CELLS_BY_6_ID[f"{_s}_stroke_{_v}"] = _pair
        CELLS_BY_6_ID[f"a_{_s}__b_{_v}"] = _pair


def has_full_evidence_generator(generator_script: Path = GENERATOR_SCRIPT) -> bool:
    """True when paired with the full 5-layer DAG generator (`evidence_bank.yaml`)."""
    return (generator_script.parent / "evidence_bank.yaml").is_file()


def parse_stratum_spec(stratum: str) -> list[tuple[str, str, str]]:
    """Resolve a 6-cell Axis A x Axis B name or 12-cell name into canonical (severity, vci, phase) tuple(s)."""
    norm = stratum.strip().lower().replace("-", "_")
    norm = re.sub(r"_+", "_", norm)
    if norm in CELL_BY_12_ID:
        return [CELL_BY_12_ID[norm]]
    if norm in CELLS_BY_6_ID:
        return list(CELLS_BY_6_ID[norm])
    valid_6 = ", ".join(f"{s}_stroke_{v}" for s in SEVERITIES for v in VCI_LEVELS)
    raise ValueError(
        f"Unknown --stratum {stratum!r}. Expected a 6-cell Axis A x Axis B name ({valid_6}) "
        "or a 12-cell name ending in _subacute / _chronic (e.g. mild_stroke_major_vci_chronic)."
    )


def build_auto_quota_yaml(
    *,
    n: int,
    seed: int,
    population_mode: str | None = "rehab_eligible",
    stratum: str | None = None,
) -> str:
    """Build a deterministic Axis A x Axis B x Phase stratified quota YAML for N patients."""
    candidates = parse_stratum_spec(stratum) if stratum else list(CELLS_12)
    rng = random.Random(seed)
    shuffled = list(candidates)
    rng.shuffle(shuffled)
    m = len(shuffled)
    base, rem = divmod(n, m)
    lines = [
        "# Auto-generated Axis A (stroke.severity) x Axis B (cognition.overall) x phase stratified quota",
        f"population_mode: {population_mode or 'rehab_eligible'}",
        f"seed: {seed}",
        "cells:",
    ]
    for idx, (s, v, p) in enumerate(shuffled):
        cell_n = base + (1 if idx < rem else 0)
        if cell_n <= 0:
            continue
        cid = f"{s}_stroke_{v}_{p}"
        lines.extend([
            f"  - id: {cid}",
            f"    n: {cell_n}",
            f"    where: {{stroke.severity: {s}, cognition.overall: {v}, stroke.phase: {p}}}",
        ])
    return "\n".join(lines) + "\n"


def _clean_raw_synthetic_profile(profile: dict) -> dict:
    """Keep clean Stage-1 generator structure (`id`, enriched `stratum`, 7 blocks, optional Stage-2 `persona_instantiation`)."""
    out: dict = {}
    if "id" in profile:
        out["id"] = profile["id"]
    out["stratum"] = enrich_stratum(profile)
    for block in SECTION_KEYS:
        if block in profile:
            out[block] = copy.deepcopy(profile[block])
    if isinstance(profile.get("persona_instantiation"), dict):
        out["persona_instantiation"] = copy.deepcopy(profile["persona_instantiation"])
    return out


def _next_available_syn_index(syn_dir: Path, tr_dir: Path) -> int:
    max_idx = 0
    for folder in (syn_dir, tr_dir):
        if not folder.is_dir():
            continue
        for f in folder.iterdir():
            if not f.is_file():
                continue
            m = re.match(r"^syn_(\d+)(?:\.translated)?\.json$", f.name, re.I)
            if m:
                max_idx = max(max_idx, int(m.group(1)))
    return max_idx + 1


def _assign_collision_safe_ids(profiles: list[dict], syn_dir: Path, tr_dir: Path, seed: int) -> list[tuple[str, dict]]:
    """Ensure repeated runs into the same `<out_dir>` accumulate paired files in `synthetic/` and `translated/` without overwriting."""
    next_idx = _next_available_syn_index(syn_dir, tr_dir)
    used_stems: set[str] = set()
    assigned: list[tuple[str, dict]] = []
    for prof in profiles:
        p = _clean_raw_synthetic_profile(prof)
        raw_id = str(p.get("id") or "").strip()
        if not raw_id or re.fullmatch(r"SYN-\d+", raw_id, re.I):
            while (
                f"syn_{next_idx:04d}" in used_stems
                or (syn_dir / f"syn_{next_idx:04d}.json").exists()
                or (tr_dir / f"syn_{next_idx:04d}.translated.json").exists()
            ):
                next_idx += 1
            p["id"] = f"SYN-{next_idx:04d}"
            stem = f"syn_{next_idx:04d}"
            next_idx += 1
        else:
            base_stem = renderer.instance_id_for(raw_id, "{case}")
            stem = base_stem
            if (
                stem in used_stems
                or (syn_dir / f"{stem}.json").exists()
                or (tr_dir / f"{stem}.translated.json").exists()
            ):
                stem = f"{base_stem}_seed{seed}"
                suffix = 2
                while (
                    stem in used_stems
                    or (syn_dir / f"{stem}.json").exists()
                    or (tr_dir / f"{stem}.translated.json").exists()
                ):
                    stem = f"{base_stem}_seed{seed}_{suffix}"
                    suffix += 1
                p["id"] = stem.upper().replace("_", "-")
        used_stems.add(stem)
        assigned.append((stem, p))
    return assigned


def build_generator_command(
    *,
    generator_script: Path,
    n: int,
    seed: int,
    raw_batch_file: Path,
    population_mode: str | None = "rehab_eligible",
    cognition: str | None = None,
    where: list[str] | None = None,
    quota_file: Path | None = None,
    stratum: str | None = None,
    mode: str | None = None,
    with_persona: bool = False,
    auto_quota_file: Path | None = None,
) -> list[str]:
    cmd = [sys.executable, "-B", str(generator_script)]
    full_gen = has_full_evidence_generator(generator_script)
    conditions = list(where or [])
    if cognition:
        where_val = f"cognition.overall={cognition}_vci" if full_gen else f"cognition.overall={cognition}"
        conditions.append(where_val)

    if stratum and (quota_file is not None or conditions or mode in ("natural", "query")):
        raise ValueError("--stratum cannot be combined with --quota-file, --where, --cognition, or --mode natural/query")

    resolved_mode = mode
    active_quota_file = quota_file
    if resolved_mode is None:
        if quota_file is not None:
            resolved_mode = "quota"
        elif conditions:
            resolved_mode = "query"
        elif full_gen and auto_quota_file is not None:
            auto_quota_file.write_text(
                build_auto_quota_yaml(n=n, seed=seed, population_mode=population_mode, stratum=stratum),
                encoding="utf-8",
            )
            active_quota_file = auto_quota_file
            resolved_mode = "quota"
    elif resolved_mode == "quota" and active_quota_file is None and full_gen and auto_quota_file is not None:
        auto_quota_file.write_text(
            build_auto_quota_yaml(n=n, seed=seed, population_mode=population_mode, stratum=stratum),
            encoding="utf-8",
        )
        active_quota_file = auto_quota_file

    if resolved_mode == "quota" and active_quota_file is not None:
        qf = active_quota_file if active_quota_file.is_absolute() else (WORKSPACE / active_quota_file)
        cmd.extend(["--mode", "quota", "--quota-file", str(qf), "--seed", str(seed), "--out", str(raw_batch_file)])
    elif resolved_mode == "quota" and not full_gen:
        cmd.extend(["--n", str(n), "--seed", str(seed), "--out", str(raw_batch_file)])
    else:
        if resolved_mode == "quota":
            raise ValueError("--mode quota requires --quota-file")
        cmd.extend(["--n", str(n), "--seed", str(seed), "--out", str(raw_batch_file)])
        if resolved_mode == "query" or conditions:
            cmd.extend(["--mode", "query", "--where", *conditions])
        elif resolved_mode == "natural" and full_gen:
            cmd.extend(["--mode", "natural"])

    if full_gen and population_mode:
        cmd.extend(["--population-mode", population_mode])
    if with_persona:
        cmd.append("--with-persona")
    return cmd


def _print_missing_key_help(provider_choice: str) -> None:
    target = "OPENROUTER_API_KEY" if provider_choice == "openrouter" else "OPENAI_API_KEY"
    msg = (
        f"[ERROR] No API key found for online LLM translation ({target} is not configured).\n\n"
        "Configure your key using ONE of the following options:\n"
        "  1. Create a `.env` file in the repository root containing:\n"
        f"       {target}=your_api_key_here\n"
        f"  2. Or export `{target}` in your terminal environment before running.\n"
        "     (Both OPENAI_API_KEY for OpenAI and OPENROUTER_API_KEY for OpenRouter are supported.)\n"
    )
    print(msg, file=sys.stderr, flush=True)


def generate_profiles(
    *,
    n: int = 1,
    seed: int | None = None,
    out: Path | None = None,
    out_dir: Path | None = None,
    persona_mode: str = "llm",
    agenda_mode: str = "auto",
    no_agenda: bool = False,
    provider: str = "auto",
    population_mode: str | None = "rehab_eligible",
    cognition: str | None = None,
    where: list[str] | None = None,
    quota_file: Path | None = None,
    stratum: str | None = None,
    mode: str | None = None,
    with_persona: bool = False,
    scenario: str | None = None,
    patients_only: bool = True,
    bundle_only: bool | None = None,
    config_path: Path | None = None,
    generator_script: Path = GENERATOR_SCRIPT,
    transport=None,
    quiet: bool = False,
) -> tuple[int, list[Path], dict]:
    """Generate and translate N synthetic patients into `<out_dir>/synthetic/` and `<out_dir>/translated/`."""
    if bundle_only is not None:
        patients_only = bool(bundle_only)
    if n < 1:
        raise ValueError("--n must be at least 1")
    if out is not None and (n > 1 or quota_file is not None):
        raise ValueError("--out is for a single patient (--n 1); use --out-dir so each patient gets its own JSON file")
    if stratum:
        parse_stratum_spec(stratum)
    if not generator_script.is_file():
        print(f"[ERROR] Generator script not found: {generator_script}", file=sys.stderr)
        return 1, [], {}

    resolved_agenda_mode = ("llm" if persona_mode == "llm" else "local") if agenda_mode == "auto" else agenda_mode
    include_agenda = not no_agenda
    online = persona_mode == "llm" or (include_agenda and resolved_agenda_mode == "llm")

    config = cli.load_config(config_path)
    if online:
        active_provider, llm_cfg, key = cli.resolve_llm_config(config, provider=provider)
        if not key and transport is None:
            _print_missing_key_help(provider)
            return 2, [], {}
        provider_banner = f"{active_provider.upper()} ({llm_cfg['drafter_model']})"
    else:
        provider_banner = f"OFFLINE (persona={persona_mode}, agenda={'off' if no_agenda else resolved_agenda_mode})"

    actual_seed = int(seed) if seed is not None else (secrets.randbelow(900_000_000) + 100_000_000)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    scn_obj = cli.load_scenario(scenario or config["defaults"]["scenario"], config)

    target_root = out_dir if out_dir is not None else (WORKSPACE / "output")
    if not target_root.is_absolute():
        target_root = WORKSPACE / target_root
    explicit_out = None
    if out is not None:
        explicit_out = out if out.is_absolute() else (WORKSPACE / out)

    syn_dir = target_root / "synthetic"
    tr_dir = target_root / "translated"

    count_label = f"quota ({quota_file.name})" if quota_file is not None else str(n)
    strat_label = (
        f"quota-file ({quota_file.name})" if quota_file is not None else
        f"stratum ({stratum})" if stratum else
        f"query ({' '.join(where or [])})" if (where or cognition) else
        "natural (unconstrained)" if mode == "natural" else
        "Axis A x Axis B x phase stratified (12 cells)"
    )
    if not quiet:
        print("========================================================================", flush=True)
        print(" PSCI Synthetic Patient Generator + Translator (synthetic/ & translated/)", flush=True)
        print("========================================================================", flush=True)
        print(f" Patients        : {count_label}", flush=True)
        print(f" Stratification  : {strat_label}", flush=True)
        print(f" Seed            : {actual_seed}", flush=True)
        print(f" Provider / Mode : {provider_banner}", flush=True)
        print(f" Persona / Agenda: {persona_mode} / {'off' if no_agenda else resolved_agenda_mode}", flush=True)
        print("========================================================================", flush=True)

    temp_ctx = tempfile.TemporaryDirectory(prefix="psci_profiles_") if patients_only else None
    try:
        if patients_only and temp_ctx is not None:
            work_root = Path(temp_ctx.name)
        else:
            base = explicit_out.parent if explicit_out is not None else target_root
            work_root = base / f"run_{stamp}_seed{actual_seed}"
            work_root.mkdir(parents=True, exist_ok=True)

        raw_batch_file = work_root / "stage1_raw_profiles.json"
        prepared_batch_file = work_root / "stage1_prepared_profiles.json"
        auto_quota_file = work_root / "auto_stratified_quota.yaml"
        trans_work_dir = work_root / "translated_work"

        if not quiet:
            print(f"\n[1/2] Generating Stage-1 synthetic profile(s) (seed={actual_seed})...", flush=True)
        gen_cmd = build_generator_command(
            generator_script=generator_script,
            n=n,
            seed=actual_seed,
            raw_batch_file=raw_batch_file,
            population_mode=population_mode,
            cognition=cognition,
            where=where,
            quota_file=quota_file,
            stratum=stratum,
            mode=mode,
            with_persona=with_persona,
            auto_quota_file=auto_quota_file,
        )
        res = subprocess.run(gen_cmd, cwd=str(WORKSPACE), capture_output=quiet, text=True)
        if res.returncode != 0:
            if quiet and res.stderr:
                print(res.stderr, file=sys.stderr)
            print(f"[ERROR] Synthetic profile generation failed (exit code {res.returncode}).", file=sys.stderr)
            return 1, [], {}

        raw_doc = load_json(raw_batch_file)
        raw_profiles = raw_doc.get("profiles") if isinstance(raw_doc, dict) else raw_doc
        if not isinstance(raw_profiles, list) or not raw_profiles:
            print("[ERROR] Generator output did not contain a valid 'profiles' list.", file=sys.stderr)
            return 1, [], {}
        if explicit_out is not None and len(raw_profiles) > 1:
            raise ValueError("--out is for a single patient (--n 1); use --out-dir so each patient gets its own JSON file")

        if explicit_out is not None and out_dir is None:
            cleaned_single = _clean_raw_synthetic_profile(raw_profiles[0])
            stem = renderer.instance_id_for(str(cleaned_single.get("id") or "syn_0001"), "{case}")
            assigned = [(stem, cleaned_single)]
        else:
            assigned = _assign_collision_safe_ids(raw_profiles, syn_dir, tr_dir, actual_seed)

        prepared_profiles = [prof for _, prof in assigned]
        atomic_write_bytes(prepared_batch_file, dump_json_bytes({"profiles": prepared_profiles}))

        if not quiet:
            print(f"\n[2/2] Translating {len(prepared_profiles)} patient(s) into clean translated JSON...", flush=True)
        llm_mode = "auto" if online else "off"
        translator = cli.build_translator(config, llm_mode, transport=transport, provider=provider)
        summary = cli.run(
            [str(prepared_batch_file)],
            trans_work_dir,
            scn_obj,
            translator,
            id_template=config["defaults"]["instance_id_template"],
            manifest_version=config["defaults"]["manifest_version"],
            quiet=quiet,
            emit_instances=not patients_only,
            persona_mode=persona_mode,
            include_agenda=include_agenda,
            agenda_mode=resolved_agenda_mode if include_agenda else "local",
            patient_out=explicit_out if not patients_only else None,
            patients_only=patients_only,
        )
        if summary.get("stopped_reason") or (not summary.get("ready") and persona_mode != "draft"):
            return 2, [], summary

        written_synthetic: list[Path] = []
        written_translated: list[Path] = []
        if patients_only:
            if explicit_out is not None and out_dir is None:
                stem, raw_prof = assigned[0]
                src_tr = trans_work_dir / f"{stem}.translated.json"
                atomic_write_bytes(explicit_out, src_tr.read_bytes())
                written_translated.append(explicit_out)
            else:
                syn_dir.mkdir(parents=True, exist_ok=True)
                tr_dir.mkdir(parents=True, exist_ok=True)
                for stem, raw_prof in assigned:
                    syn_path = syn_dir / f"{stem}.json"
                    src_tr = trans_work_dir / f"{stem}.translated.json"
                    tr_path = explicit_out if (explicit_out is not None and len(assigned) == 1) else (tr_dir / f"{stem}.translated.json")
                    atomic_write_bytes(syn_path, dump_json_bytes(raw_prof))
                    atomic_write_bytes(tr_path, src_tr.read_bytes())
                    written_synthetic.append(syn_path)
                    written_translated.append(tr_path)
            summary["synthetic_files"] = [str(p) for p in written_synthetic]
            summary["translated_files"] = [str(p) for p in written_translated]
            summary["patient_files"] = [str(p) for p in written_translated]
            if len(written_translated) == 1:
                summary["patient_file"] = str(written_translated[0])
            summary["output"] = str(explicit_out if (explicit_out is not None and out_dir is None) else target_root)
        else:
            written_translated = [Path(p) for p in summary.get("patient_files", [])]

        if not quiet:
            print("\n========================================================================", flush=True)
            print(f" DONE! {len(written_translated)} Patient(s) Saved:", flush=True)
            print("========================================================================", flush=True)
            if written_synthetic:
                for idx, ((_, prof), s_path, t_path) in enumerate(zip(assigned, written_synthetic, written_translated), 1):
                    cell = (prof.get("stratum") or {}).get("cell", "")
                    print(f" [{idx}/{len(written_translated)}] {prof.get('id')} ({cell})", flush=True)
                    print(f"     synthetic : {s_path}", flush=True)
                    print(f"     translated: {t_path}", flush=True)
            else:
                for idx, ((_, prof), t_path) in enumerate(zip(assigned, written_translated), 1):
                    cell = (prof.get("stratum") or {}).get("cell", "")
                    print(f" [{idx}/{len(written_translated)}] {prof.get('id')} ({cell}) -> {t_path}", flush=True)
            print(f" Seed  : {actual_seed}", flush=True)
            print("========================================================================", flush=True)
        return 0, written_translated, summary
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=1,
                    help="Number of patients to generate; each patient gets paired synthetic/ and translated/ JSON files (default: 1).")
    ap.add_argument("--seed", type=int, default=None, help="Reproducible integer seed (default: random 9-digit seed).")
    ap.add_argument("--out", "--patient-out", "--bundle-out", dest="out", type=Path, default=None,
                    help="Explicit output .json file path for a SINGLE translated patient (--n 1 only).")
    ap.add_argument("--out-dir", "--out-root", dest="out_dir", type=Path, default=None,
                    help="Output root folder containing synthetic/ and translated/ subfolders (default: output/).")
    ap.add_argument("--stratum", type=str, default=None,
                    help="Target a specific Axis A x Axis B stratum (e.g. mild_stroke_major_vci or mild_stroke_major_vci_chronic).")
    ap.add_argument("--persona-mode", choices=("llm", "local", "check", "draft"), default="llm",
                    help="Narrative completion mode for all 13 mandatory narrative fields including Section 3.8 (default: llm).")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--agenda-mode", choices=("auto", "llm", "local"), default="auto",
                       help="Patient agenda derivation mode (default: auto -> llm when persona-mode=llm, else local).")
    group.add_argument("--no-agenda", action="store_true", help="Leave patient_agenda.items empty.")
    ap.add_argument("--provider", choices=("auto", "openai", "openrouter"), default="auto",
                    help="LLM provider: auto-detect OPENAI_API_KEY first, then OPENROUTER_API_KEY.")
    ap.add_argument("--population-mode", choices=("rehab_eligible", "clinical_spectrum"), default="rehab_eligible",
                    help="Population prior when running with the 5-layer DAG generator.")
    ap.add_argument("--mode", choices=("natural", "query", "quota"), default=None,
                    help="Generator sampling mode (default: Axis A x Axis B x phase stratified quota; pass 'natural' for unconstrained sampling).")
    ap.add_argument("--where", nargs="+", default=None,
                    help="Conditional sampling constraints for the 5-layer DAG generator (e.g. stroke.phase=chronic).")
    ap.add_argument("--quota-file", type=Path, default=None,
                    help="Quota YAML file for custom stratum sampling (e.g. synthetic_profile_generator/presets/quota_3x2_backbone.yaml).")
    ap.add_argument("--cognition", choices=("mild", "major"), default=None,
                    help="Optional cognition filter shorthand (mild or major VCI).")
    ap.add_argument("--with-persona", action="store_true",
                    help="Run Stage-2 template instantiation in the generator before translation.")
    ap.add_argument("--scenario", default=None, help="Scenario name for metadata validation (default: check_in_general).")
    ap.add_argument("--patients-only", "--bundle-only", dest="patients_only", action="store_true", default=True,
                    help="Clean up intermediate files and keep ONLY synthetic/ and translated/ per-patient JSON files (default).")
    ap.add_argument("--keep-intermediate", dest="patients_only", action="store_false",
                    help="Also retain intermediate run work folder and sidecar reports.")
    ap.add_argument("--config", type=Path, default=None, help="Optional path to profile_translator/config.json.")
    ap.add_argument("--quiet", action="store_true", help="Suppress progress banners.")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        rc, _, _ = generate_profiles(
            n=args.n,
            seed=args.seed,
            out=args.out,
            out_dir=args.out_dir,
            stratum=args.stratum,
            persona_mode=args.persona_mode,
            agenda_mode=args.agenda_mode,
            no_agenda=args.no_agenda,
            provider=args.provider,
            population_mode=args.population_mode,
            cognition=args.cognition,
            where=args.where,
            quota_file=args.quota_file,
            mode=args.mode,
            with_persona=args.with_persona,
            scenario=args.scenario,
            patients_only=args.patients_only,
            config_path=args.config,
            quiet=args.quiet,
        )
        return rc
    except KeyboardInterrupt:
        print("\nStopped by user.", file=sys.stderr)
        return 130
    except (TranslationError, ValueError, OSError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
