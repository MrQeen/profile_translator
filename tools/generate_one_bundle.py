#!/usr/bin/env python3
"""One-click pipeline: generate synthetic PSCI profile(s) and export ONE consolidated JSON bundle.

Works with both the research workspace `synthetic_profile_generator` and the public GitHub
`synthetic_profile_generator` (`demo_profiles.py`), using only the Python standard library.
Automatically discovers `OPENAI_API_KEY` (OpenAI API) or `OPENROUTER_API_KEY` (OpenRouter)
from environment variables or `.env` files.

Examples:
  python -B profile_translator/tools/generate_one_bundle.py
  python -B profile_translator/tools/generate_one_bundle.py --seed 42 --out output/syn_0001_profile_bundle.json
  python -B profile_translator/tools/generate_one_bundle.py --n 3 --persona-mode local --out output/demo_3_bundle.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import secrets
import shutil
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
from core.translator import TranslationError, load_json  # noqa: E402


def has_full_evidence_generator(generator_script: Path = GENERATOR_SCRIPT) -> bool:
    """True when paired with the full evidence-bank generator rather than the public demo generator."""
    return (generator_script.parent / "evidence_bank.yaml").is_file()


def default_bundle_path(out_dir: Path, profiles: list[dict], seed: int, stamp: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    if len(profiles) == 1:
        pid = str(profiles[0].get("id") or "syn_0001")
        case_key = renderer.instance_id_for(pid, "{case}")
        candidate = out_dir / f"{case_key}_profile_bundle.json"
        if not candidate.exists():
            return candidate
        return out_dir / f"{case_key}_seed{seed}_{stamp}_profile_bundle.json"
    return out_dir / f"profiles_n{len(profiles)}_seed{seed}_{stamp}_bundle.json"


def build_generator_command(
    *,
    generator_script: Path,
    n: int,
    seed: int,
    raw_batch_file: Path,
    population_mode: str = "rehab_eligible",
    cognition: str | None = None,
    with_persona: bool = False,
) -> list[str]:
    cmd = [sys.executable, "-B", str(generator_script), "--n", str(n), "--seed", str(seed), "--out", str(raw_batch_file)]
    full_gen = has_full_evidence_generator(generator_script)
    if full_gen and population_mode:
        cmd.extend(["--population-mode", population_mode])
    if cognition:
        where_val = f"cognition.overall={cognition}_vci" if full_gen else f"cognition.overall={cognition}"
        cmd.extend(["--mode", "query", "--where", where_val])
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


def generate_bundle(
    *,
    n: int = 1,
    seed: int | None = None,
    out: Path | None = None,
    out_dir: Path | None = None,
    persona_mode: str = "llm",
    agenda_mode: str = "auto",
    no_agenda: bool = False,
    provider: str = "auto",
    population_mode: str = "rehab_eligible",
    cognition: str | None = None,
    with_persona: bool = False,
    scenario: str | None = None,
    bundle_only: bool = True,
    config_path: Path | None = None,
    generator_script: Path = GENERATOR_SCRIPT,
    transport=None,
    quiet: bool = False,
) -> tuple[int, Path | None, dict]:
    if n < 1:
        raise ValueError("--n must be at least 1")
    if not generator_script.is_file():
        print(f"[ERROR] Generator script not found: {generator_script}", file=sys.stderr)
        return 1, None, {}

    resolved_agenda_mode = ("llm" if persona_mode == "llm" else "local") if agenda_mode == "auto" else agenda_mode
    include_agenda = not no_agenda
    online = persona_mode == "llm" or (include_agenda and resolved_agenda_mode == "llm")

    config = cli.load_config(config_path)
    if online:
        active_provider, llm_cfg, key = cli.resolve_llm_config(config, provider=provider)
        if not key and transport is None:
            _print_missing_key_help(provider)
            return 2, None, {}
        provider_banner = f"{active_provider.upper()} ({llm_cfg['drafter_model']})"
    else:
        provider_banner = f"OFFLINE (persona={persona_mode}, agenda={'off' if no_agenda else resolved_agenda_mode})"

    actual_seed = int(seed) if seed is not None else (secrets.randbelow(900_000_000) + 100_000_000)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    scn_obj = cli.load_scenario(scenario or config["defaults"]["scenario"], config)

    target_dir = (out_dir if out_dir is not None else (WORKSPACE / "output"))
    if not target_dir.is_absolute():
        target_dir = WORKSPACE / target_dir
    explicit_out = None
    if out is not None:
        explicit_out = out if out.is_absolute() else (WORKSPACE / out)

    if not quiet:
        print("========================================================================", flush=True)
        print(" PSCI Synthetic Patient Profile + Translator -> Single JSON Bundle", flush=True)
        print("========================================================================", flush=True)
        print(f" Profiles (n)    : {n}", flush=True)
        print(f" Seed            : {actual_seed}", flush=True)
        print(f" Provider / Mode : {provider_banner}", flush=True)
        print(f" Persona / Agenda: {persona_mode} / {'off' if no_agenda else resolved_agenda_mode}", flush=True)
        print("========================================================================", flush=True)

    temp_ctx = tempfile.TemporaryDirectory(prefix="psci_one_bundle_") if bundle_only else None
    try:
        if bundle_only and temp_ctx is not None:
            work_root = Path(temp_ctx.name)
        else:
            base = explicit_out.parent if explicit_out is not None else target_dir
            work_root = base / f"run_{stamp}_seed{actual_seed}"
            work_root.mkdir(parents=True, exist_ok=True)

        raw_batch_file = work_root / "stage1_raw_profiles.json"
        trans_work_dir = work_root / "translated"

        if not quiet:
            print(f"\n[1/2] Generating {n} Stage-1 synthetic profile(s) (seed={actual_seed})...", flush=True)
        gen_cmd = build_generator_command(
            generator_script=generator_script,
            n=n,
            seed=actual_seed,
            raw_batch_file=raw_batch_file,
            population_mode=population_mode,
            cognition=cognition,
            with_persona=with_persona,
        )
        res = subprocess.run(gen_cmd, cwd=str(WORKSPACE), capture_output=quiet, text=True)
        if res.returncode != 0:
            if quiet and res.stderr:
                print(res.stderr, file=sys.stderr)
            print(f"[ERROR] Synthetic profile generation failed (exit code {res.returncode}).", file=sys.stderr)
            return 1, None, {}

        raw_doc = load_json(raw_batch_file)
        profiles = raw_doc.get("profiles") if isinstance(raw_doc, dict) else raw_doc
        if not isinstance(profiles, list) or not profiles:
            print("[ERROR] Generator output did not contain a valid 'profiles' list.", file=sys.stderr)
            return 1, None, {}

        final_bundle_path = explicit_out or default_bundle_path(target_dir, profiles, actual_seed, stamp)

        if not quiet:
            print(f"\n[2/2] Translating profile(s) into consolidated single JSON...", flush=True)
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
            emit_instances=not bundle_only,
            persona_mode=persona_mode,
            include_agenda=include_agenda,
            agenda_mode=resolved_agenda_mode if include_agenda else "local",
            bundle_out=final_bundle_path,
            single_json_only=bundle_only,
        )
        if summary.get("stopped_reason") or (not summary.get("ready") and persona_mode != "draft"):
            if bundle_only and trans_work_dir.exists():
                # Preserve failure diagnostics if translation failed before producing the bundle.
                fail_dir = final_bundle_path.parent / f"failed_bundle_{stamp}_seed{actual_seed}"
                shutil.copytree(trans_work_dir, fail_dir, dirs_exist_ok=True)
                print(f"[ERROR] Translation incomplete. Diagnostics saved to: {fail_dir}", file=sys.stderr)
            return 2, None, summary

        if not quiet:
            print("\n========================================================================", flush=True)
            print(" DONE! Consolidated Single-JSON Profile Bundle Created:", flush=True)
            print("========================================================================", flush=True)
            print(f" Bundle JSON : {final_bundle_path}", flush=True)
            print(f" Profiles    : {', '.join(str(p.get('id')) for p in profiles)}", flush=True)
            print(f" Seed        : {actual_seed}", flush=True)
            print(" Ready blocks: replacement.patient_section3_markdown", flush=True)
            print("               replacement.patient_agenda_markdown", flush=True)
            print("               replacement.therapist_section3_markdown", flush=True)
            print("========================================================================", flush=True)
        return 0, final_bundle_path, summary
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=1, help="Number of profiles to generate into the bundle (default: 1).")
    ap.add_argument("--seed", type=int, default=None, help="Reproducible integer seed (default: random 9-digit seed).")
    ap.add_argument("--out", "--bundle-out", dest="out", type=Path, default=None,
                    help="Output path for the single consolidated JSON file.")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="Directory for the consolidated JSON file when --out is omitted (default: output/).")
    ap.add_argument("--persona-mode", choices=("llm", "local", "check", "draft"), default="llm",
                    help="Narrative completion mode (default: llm).")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--agenda-mode", choices=("auto", "llm", "local"), default="auto",
                       help="Patient agenda derivation mode (default: auto -> llm when persona-mode=llm, else local).")
    group.add_argument("--no-agenda", action="store_true", help="Omit [Patient Agenda].")
    ap.add_argument("--provider", choices=("auto", "openai", "openrouter"), default="auto",
                    help="LLM provider: auto-detect OPENAI_API_KEY first, then OPENROUTER_API_KEY.")
    ap.add_argument("--population-mode", choices=("rehab_eligible", "clinical_spectrum"), default="rehab_eligible",
                    help="Population prior when running with the full evidence-bank generator.")
    ap.add_argument("--cognition", choices=("mild", "major"), default=None,
                    help="Optional cognition filter (mild or major VCI).")
    ap.add_argument("--with-persona", action="store_true",
                    help="Run Stage-2 template instantiation in the generator before translation.")
    ap.add_argument("--scenario", default=None, help="Scenario name for metadata validation (default: check_in_general).")
    ap.add_argument("--bundle-only", dest="bundle_only", action="store_true", default=True,
                    help="Clean up intermediate files and keep only the single consolidated JSON file (default).")
    ap.add_argument("--keep-intermediate", dest="bundle_only", action="store_false",
                    help="Also retain intermediate Stage-1 raw JSON and per-folder translation files.")
    ap.add_argument("--config", type=Path, default=None, help="Optional path to profile_translator/config.json.")
    ap.add_argument("--quiet", action="store_true", help="Suppress progress banners.")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        rc, _, _ = generate_bundle(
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
            with_persona=args.with_persona,
            scenario=args.scenario,
            bundle_only=args.bundle_only,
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
