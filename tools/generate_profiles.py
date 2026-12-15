#!/usr/bin/env python3
"""One-click pipeline: generate synthetic PSCI patient(s) and export ONE clean JSON file per patient.

Every patient is written to its own standalone `.json` file (`schema: "psci_patient_profile/1.0"`).
Multiple patients are NEVER merged into a single JSON file or `"cases"` array.

Automatically discovers `OPENAI_API_KEY` (OpenAI API) or `OPENROUTER_API_KEY` (OpenRouter)
from environment variables or `.env` files.

Examples:
  python -B profile_translator/tools/generate_profiles.py
  python -B profile_translator/tools/generate_profiles.py --seed 42 --out output/syn_0001.json
  python -B profile_translator/tools/generate_profiles.py --n 3 --out-dir output/batch_3
  python -B profile_translator/tools/generate_profiles.py --n 5 --where stroke.phase=chronic cognition.overall=major_vci
  python -B profile_translator/tools/generate_profiles.py --n 3 --persona-mode local --out-dir output/offline_demo
"""
from __future__ import annotations

import argparse
import datetime as dt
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
from core.translator import TranslationError, atomic_write_bytes, load_json  # noqa: E402


def has_full_evidence_generator(generator_script: Path = GENERATOR_SCRIPT) -> bool:
    """True when paired with the full 5-layer DAG generator (`evidence_bank.yaml`)."""
    return (generator_script.parent / "evidence_bank.yaml").is_file()


def _resolve_single_patient_path(out_dir: Path, case_stem: str, seed: int, stamp: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    candidate = out_dir / f"{case_stem}.json"
    if not candidate.exists():
        return candidate
    stamped = out_dir / f"{case_stem}_seed{seed}_{stamp}.json"
    if not stamped.exists():
        return stamped
    idx = 2
    while True:
        alt = out_dir / f"{case_stem}_seed{seed}_{stamp}_{idx}.json"
        if not alt.exists():
            return alt
        idx += 1


def _resolve_multi_patient_dir(out_dir: Path, *, out_dir_explicit: bool, seed: int, stamp: str) -> Path:
    if out_dir_explicit and (not out_dir.exists() or not any(out_dir.iterdir())):
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir
    batch_dir = out_dir / f"batch_{stamp}_seed{seed}"
    if not batch_dir.exists() or not any(batch_dir.iterdir()):
        batch_dir.mkdir(parents=True, exist_ok=True)
        return batch_dir
    idx = 2
    while True:
        alt = out_dir / f"batch_{stamp}_seed{seed}_{idx}"
        if not alt.exists() or not any(alt.iterdir()):
            alt.mkdir(parents=True, exist_ok=True)
            return alt
        idx += 1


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
    mode: str | None = None,
    with_persona: bool = False,
) -> list[str]:
    cmd = [sys.executable, "-B", str(generator_script)]
    full_gen = has_full_evidence_generator(generator_script)
    conditions = list(where or [])
    if cognition:
        where_val = f"cognition.overall={cognition}_vci" if full_gen else f"cognition.overall={cognition}"
        conditions.append(where_val)

    resolved_mode = mode
    if resolved_mode is None:
        if quota_file is not None:
            resolved_mode = "quota"
        elif conditions:
            resolved_mode = "query"

    if resolved_mode == "quota":
        if quota_file is None:
            raise ValueError("--mode quota requires --quota-file")
        qf = quota_file if quota_file.is_absolute() else (WORKSPACE / quota_file)
        cmd.extend(["--mode", "quota", "--quota-file", str(qf), "--seed", str(seed), "--out", str(raw_batch_file)])
    else:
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
    """Generate and translate N synthetic patients, saving strictly ONE clean `.json` file per patient."""
    if bundle_only is not None:
        patients_only = bool(bundle_only)
    if n < 1:
        raise ValueError("--n must be at least 1")
    if out is not None and (n > 1 or quota_file is not None):
        raise ValueError("--out is for a single patient (--n 1); use --out-dir so each patient gets its own JSON file")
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

    out_dir_explicit = out_dir is not None
    target_dir = out_dir if out_dir is not None else (WORKSPACE / "output")
    if not target_dir.is_absolute():
        target_dir = WORKSPACE / target_dir
    explicit_out = None
    if out is not None:
        explicit_out = out if out.is_absolute() else (WORKSPACE / out)

    count_label = f"quota ({quota_file.name})" if quota_file is not None else str(n)
    if not quiet:
        print("========================================================================", flush=True)
        print(" PSCI Synthetic Patient Profile + Translator -> Per-Patient Clean JSON", flush=True)
        print("========================================================================", flush=True)
        print(f" Patients        : {count_label}", flush=True)
        print(f" Seed            : {actual_seed}", flush=True)
        print(f" Provider / Mode : {provider_banner}", flush=True)
        print(f" Persona / Agenda: {persona_mode} / {'off' if no_agenda else resolved_agenda_mode}", flush=True)
        print("========================================================================", flush=True)

    temp_ctx = tempfile.TemporaryDirectory(prefix="psci_profiles_") if patients_only else None
    try:
        if patients_only and temp_ctx is not None:
            work_root = Path(temp_ctx.name)
        else:
            base = explicit_out.parent if explicit_out is not None else target_dir
            work_root = base / f"run_{stamp}_seed{actual_seed}"
            work_root.mkdir(parents=True, exist_ok=True)

        raw_batch_file = work_root / "stage1_raw_profiles.json"
        trans_work_dir = work_root / "translated"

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
            mode=mode,
            with_persona=with_persona,
        )
        res = subprocess.run(gen_cmd, cwd=str(WORKSPACE), capture_output=quiet, text=True)
        if res.returncode != 0:
            if quiet and res.stderr:
                print(res.stderr, file=sys.stderr)
            print(f"[ERROR] Synthetic profile generation failed (exit code {res.returncode}).", file=sys.stderr)
            return 1, [], {}

        raw_doc = load_json(raw_batch_file)
        profiles = raw_doc.get("profiles") if isinstance(raw_doc, dict) else raw_doc
        if not isinstance(profiles, list) or not profiles:
            print("[ERROR] Generator output did not contain a valid 'profiles' list.", file=sys.stderr)
            return 1, [], {}
        if explicit_out is not None and len(profiles) > 1:
            raise ValueError("--out is for a single patient (--n 1); use --out-dir so each patient gets its own JSON file")

        if not quiet:
            print(f"\n[2/2] Translating {len(profiles)} patient(s) into individual per-patient JSON file(s)...", flush=True)
        llm_mode = "auto" if online else "off"
        translator = cli.build_translator(config, llm_mode, transport=transport, provider=provider)
        summary = cli.run(
            [str(raw_batch_file)],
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

        staged_files = [Path(p) for p in summary.get("patient_files", [])]
        written_files: list[Path] = []
        if patients_only:
            if len(staged_files) == 1:
                src = staged_files[0]
                dest = explicit_out or _resolve_single_patient_path(target_dir, src.stem, actual_seed, stamp)
                atomic_write_bytes(dest, src.read_bytes())
                written_files.append(dest)
            else:
                dest_dir = _resolve_multi_patient_dir(
                    target_dir, out_dir_explicit=out_dir_explicit, seed=actual_seed, stamp=stamp
                )
                for src in staged_files:
                    dest = dest_dir / src.name
                    atomic_write_bytes(dest, src.read_bytes())
                    written_files.append(dest)
            summary["patient_files"] = [str(p) for p in written_files]
            if len(written_files) == 1:
                summary["patient_file"] = str(written_files[0])
                summary["output"] = str(written_files[0])
            else:
                summary["output"] = str(written_files[0].parent)
        else:
            written_files = staged_files

        if not quiet:
            print("\n========================================================================", flush=True)
            print(f" DONE! {len(written_files)} Clean Per-Patient JSON File(s) Created:", flush=True)
            print("========================================================================", flush=True)
            for idx, (prof, path) in enumerate(zip(profiles, written_files), 1):
                print(f" [{idx}/{len(written_files)}] {prof.get('id')} -> {path}", flush=True)
            print(f" Seed        : {actual_seed}", flush=True)
            print(" Schema      : psci_patient_profile/1.0 (1 file per patient)", flush=True)
            print(" Ready blocks: replacement.patient_section3_markdown", flush=True)
            print("               replacement.patient_agenda_markdown", flush=True)
            print("               replacement.therapist_section3_markdown", flush=True)
            print("========================================================================", flush=True)
        return 0, written_files, summary
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=1,
                    help="Number of patients to generate; each patient gets its own .json file (default: 1).")
    ap.add_argument("--seed", type=int, default=None, help="Reproducible integer seed (default: random 9-digit seed).")
    ap.add_argument("--out", "--patient-out", "--bundle-out", dest="out", type=Path, default=None,
                    help="Explicit output .json file path for a SINGLE patient (--n 1 only).")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="Output directory for per-patient <case>.json file(s) (default: output/).")
    ap.add_argument("--persona-mode", choices=("llm", "local", "check", "draft"), default="llm",
                    help="Narrative completion mode (default: llm).")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--agenda-mode", choices=("auto", "llm", "local"), default="auto",
                       help="Patient agenda derivation mode (default: auto -> llm when persona-mode=llm, else local).")
    group.add_argument("--no-agenda", action="store_true", help="Omit [Patient Agenda].")
    ap.add_argument("--provider", choices=("auto", "openai", "openrouter"), default="auto",
                    help="LLM provider: auto-detect OPENAI_API_KEY first, then OPENROUTER_API_KEY.")
    ap.add_argument("--population-mode", choices=("rehab_eligible", "clinical_spectrum"), default="rehab_eligible",
                    help="Population prior when running with the 5-layer DAG generator.")
    ap.add_argument("--mode", choices=("natural", "query", "quota"), default=None,
                    help="Optional generator sampling mode (auto-inferred when --where or --quota-file is given).")
    ap.add_argument("--where", nargs="+", default=None,
                    help="Conditional sampling constraints for the 5-layer DAG generator (e.g. stroke.phase=chronic).")
    ap.add_argument("--quota-file", type=Path, default=None,
                    help="Quota YAML file for exact stratum sampling with the 5-layer DAG generator.")
    ap.add_argument("--cognition", choices=("mild", "major"), default=None,
                    help="Optional cognition filter shorthand (mild or major VCI).")
    ap.add_argument("--with-persona", action="store_true",
                    help="Run Stage-2 template instantiation in the generator before translation.")
    ap.add_argument("--scenario", default=None, help="Scenario name for metadata validation (default: check_in_general).")
    ap.add_argument("--patients-only", "--bundle-only", dest="patients_only", action="store_true", default=True,
                    help="Clean up intermediate files and keep ONLY one clean .json file per patient (default).")
    ap.add_argument("--keep-intermediate", dest="patients_only", action="store_false",
                    help="Also retain intermediate Stage-1 raw JSON and legacy subfolder translation files.")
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
