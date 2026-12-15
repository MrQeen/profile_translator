"""One command: generate N stratum-balanced synthetic PSCI profiles, then translate them with profile_translator.

Strata = index-stroke severity (mild / moderate / severe) x VCI level (mild / major) x phase (subacute / chronic)
= 12 cells, the same cell names that synthetic_profile_generator writes into stratum.cell. N must be a multiple
of 12; every cell gets exactly N / 12 profiles (exact rejection sampling inside the generator).

Run from the LLM Study workspace root:
  python -B profile_translator/tools/generate_and_translate.py --n 12 --persona-mode local --emit-instances

Output (default Output/profile_batch_<N>_seed<seed>/):
  quota_<N>.yaml                 the quota file passed to the generator
  profiles/                      one JSON per profile + batches/ (generator output)
  translated/                    translated profiles and role-specific Section 3 content
  run_summary.json               aggregate counts, sampling settings and total costs

The generator is read-only. Only verified terminology can update the shared clinical dictionary.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[2]
GENERATOR = WORKSPACE / "synthetic_profile_generator" / "synthetic.py"
TRANSLATOR = WORKSPACE / "profile_translator" / "translate.py"
SEVERITY = ("mild", "moderate", "severe")
VCI = ("mild_vci", "major_vci")
PHASE = ("subacute", "chronic")
CELLS = [(s, v, p) for s in SEVERITY for v in VCI for p in PHASE]


def quota_yaml(per_cell: int, seed: int, population_mode: str) -> str:
    lines = ["# Severity (NIHSS band at onset) x VCI level x phase; every cell has the same n.",
             f"population_mode: {population_mode}", f"seed: {seed}", "cells:"]
    for s, v, p in CELLS:
        lines += [f"  - id: {s}_stroke_{v}_{p}", f"    n: {per_cell}",
                  f"    where: {{stroke.severity: {s}, cognition.overall: {v}, stroke.phase: {p}}}"]
    return "\n".join(lines) + "\n"


def run(cmd: list[str], *, allow_incomplete: bool = False) -> int:
    print("$ " + " ".join(f'"{c}"' if " " in c else c for c in cmd), flush=True)
    try:
        res = subprocess.run(cmd, cwd=str(WORKSPACE))
    except KeyboardInterrupt:
        sys.exit("Interrupted. For an online run, resume the same output folder.")
    if res.returncode != 0 and not (allow_incomplete and res.returncode == 2):
        sys.exit(f"step failed with exit code {res.returncode}")
    return res.returncode


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=120, help="total profiles; must be a multiple of 12 (default 120)")
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--population-mode", choices=("rehab_eligible", "clinical_spectrum"), default="rehab_eligible")
    ap.add_argument("--out-root", type=Path, default=None)
    ap.add_argument("--resume", action="store_true",
                    help="Reuse this --out-root's profiles and resume the online translation, without resampling.")
    ap.add_argument("--with-persona", action="store_true", help="pass --with-persona to the generator (Stage 2)")
    ap.add_argument("--llm-mode", choices=("off", "auto"), default=None,
                    help="Offline unless LLM completion or LLM agenda summarisation is requested.")
    ap.add_argument("--provider", choices=("auto", "openai", "openrouter"), default="auto",
                    help="LLM provider when online: auto-detect OPENAI_API_KEY then OPENROUTER_API_KEY.")
    ap.add_argument("--persona-mode", choices=("check", "local", "llm", "draft"), default="check",
                    help="Check narratives (default), fill blanks locally or online, or allow drafts.")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--agenda-mode", choices=("local", "llm"), default="local",
                       help="Use local rules or send the nine synthetic narratives to OpenAI/OpenRouter for up to five priorities.")
    group.add_argument("--no-agenda", action="store_true", help="Omit private priorities for legacy exports.")
    group.add_argument("--agendas", type=Path, help="Reviewed patient_agendas.json for the same complete cases.")
    ap.add_argument("--patients-only", "--single-json", "--single-json-only", dest="patients_only", action="store_true",
                    help="Emit ONLY one clean JSON file per patient (<case>.json) inside translated/ with no extra subfolders.")
    ap.add_argument("--patient-out", "--bundle-out", dest="patient_out", type=Path, default=None,
                    help="Not valid for multi-patient batches (--n >= 12); use --patients-only so each patient gets its own JSON file.")
    ap.add_argument("--scenario", help="Translator scenario name or scenario JSON path.")
    ap.add_argument("--patches", type=Path, help="Previously reviewed per-case nine-field patch file")
    ap.add_argument("--include-unpatched", action="store_true",
                    help="Allow LLM completion of input cases absent from --patches.")
    ap.add_argument("--emit-instances", action="store_true", help="also write full patient/therapist TXT")
    args = ap.parse_args(argv)
    if args.patient_out is not None:
        ap.error("--patient-out is only for a single patient; for multi-patient batches use --patients-only so each patient gets its own <case>.json file")
    if args.patients_only and args.emit_instances:
        ap.error("--patients-only cannot be combined with --emit-instances")
    online = args.persona_mode == "llm" or args.agenda_mode == "llm"
    if online and args.llm_mode == "off":
        ap.error("LLM completion and agenda drafting cannot run with --llm-mode off")
    if args.agenda_mode == "llm" and args.persona_mode == "draft":
        ap.error("--agenda-mode llm requires a formal export")
    if args.persona_mode == "local" and not online and args.llm_mode == "auto":
        ap.error("--persona-mode local requires --llm-mode off")
    if args.resume and (not args.out_root or not online):
        ap.error("--resume requires --out-root and either --persona-mode llm or --agenda-mode llm")
    args.llm_mode = args.llm_mode or ("auto" if online else "off")

    if args.n <= 0 or args.n % len(CELLS):
        ap.error(f"--n must be a positive multiple of {len(CELLS)} so every stratum cell gets the same number")
    per_cell = args.n // len(CELLS)
    root = args.out_root or WORKSPACE / "Output" / f"profile_batch_{args.n}_seed{args.seed}"
    root = root if root.is_absolute() else WORKSPACE / root
    prof_dir, trans_dir = root / "profiles", root / "translated"
    qfile = root / f"quota_{args.n}.yaml"
    expected_quota = quota_yaml(per_cell, args.seed, args.population_mode)
    checkpoint = trans_dir / "checkpoint.json"
    if args.resume:
        if not qfile.is_file() or qfile.read_text(encoding="utf-8-sig") != expected_quota:
            ap.error("Existing quota does not match the requested batch size, seed and population.")
        if not prof_dir.is_dir():
            ap.error("No saved profiles to resume.")
        if (trans_dir / "persona_patches.json").exists():
            ap.error("Final patches already exist. No API requests sent.")
        if not checkpoint.exists() and trans_dir.exists() and any(
                f.name != ".run.lock" for f in trans_dir.iterdir()):
            ap.error("Existing translation has no compatible checkpoint. Check the saved files first.")
        print(f"Reusing profiles in {prof_dir}. " +
              ("Restoring checkpoint." if checkpoint.exists() else "No checkpoint yet. Starting at case 1."),
              flush=True)
    else:
        if prof_dir.exists() and any(prof_dir.glob("*.json")):
            ap.error(f"{prof_dir} already holds profiles; choose another --out-root or --seed")
        if trans_dir.exists() and any(trans_dir.iterdir()):
            ap.error(f"{trans_dir} already holds outputs; choose another --out-root or --seed")
        root.mkdir(parents=True, exist_ok=True)
        qfile.write_bytes(expected_quota.encode("utf-8"))
        gen_cmd = [sys.executable, "-B", str(GENERATOR), "--mode", "quota", "--quota-file", str(qfile),
                   "--out-dir", str(prof_dir)]
        if args.with_persona:
            gen_cmd.append("--with-persona")
        run(gen_cmd)

    files = sorted(p for p in prof_dir.glob("*.json") if p.is_file())
    counts = collections.Counter(json.loads(p.read_text(encoding="utf-8"))["stratum"]["cell"] for p in files)
    expected = {f"{s}_stroke_{v}_{p}": per_cell for s, v, p in CELLS}
    if dict(counts) != expected:
        sys.exit(f"stratum counts differ from the quota: {dict(counts)}")

    tr_cmd = [sys.executable, "-B", "-u", str(TRANSLATOR), "--input", str(prof_dir), "--output", str(trans_dir),
              "--llm-mode", args.llm_mode, "--provider", args.provider, "--persona-mode", args.persona_mode]
    if args.resume and checkpoint.exists():
        tr_cmd.append("--resume")
    if args.patches:
        tr_cmd.extend(["--patches", str(args.patches)])
    if args.include_unpatched:
        tr_cmd.append("--include-unpatched")
    if args.emit_instances:
        tr_cmd.append("--emit-instances")
    if args.scenario:
        tr_cmd.extend(["--scenario", args.scenario])
    if args.no_agenda:
        tr_cmd.append("--no-agenda")
    if args.agendas:
        tr_cmd.extend(["--agendas", str(args.agendas)])
    if args.agenda_mode == "llm":
        tr_cmd.extend(["--agenda-mode", "llm"])
    if args.patients_only:
        tr_cmd.append("--patients-only")
    retval = run(tr_cmd, allow_incomplete=True)
    if args.patients_only:
        pfiles = sorted(
            p for p in trans_dir.glob("*.json")
            if p.is_file() and p.name not in ("checkpoint.json", "progress.json")
        )
        if not pfiles:
            sys.exit("No per-patient JSON files written. Translation failed.")
        pdocs = [json.loads(p.read_text(encoding="utf-8")) for p in pfiles]
        cases_comp = [d["completeness"] for d in pdocs]
        agendas_list = [tuple(d["patient_agenda"]["items"]) for d in pdocs if d.get("patient_agenda")]
        quality = {
            "ready": all(c.get("ready", not c.get("issues")) for c in cases_comp) and len(pdocs) == len(files),
            "profiles": len(pdocs),
            "missing_before": sum(len(c.get("missing_before", [])) for c in cases_comp),
            "missing_after": sum(len(c.get("missing_after", [])) for c in cases_comp),
            "filled_locally": sum(len(c.get("from_local", [])) for c in cases_comp),
            "patient_agendas": len(agendas_list),
            "distinct_patient_agendas": len(set(agendas_list)),
            "agenda_mode": ("file" if args.agendas else args.agenda_mode) if not args.no_agenda else "off",
            "agenda_calls": sum(c.get("agenda_calls", 0) for c in cases_comp),
            "agenda_items": sum(len(a) for a in agendas_list),
            "persona_calls": sum(c.get("persona_calls", 0) for c in cases_comp),
            "failed_profiles": sum(bool(c.get("issues")) for c in cases_comp),
            "not_processed": len(files) - len(pdocs),
        }
        section3 = len(pdocs) if quality["ready"] else 0
        usage = {
            "api_calls": quality["persona_calls"] + quality["agenda_calls"],
            "cost_usd": None,
            "cost_reported_calls": 0,
        }
    else:
        report = trans_dir / "completeness_report.json"
        if not report.is_file():
            sys.exit("No completeness report. Translation failed.")
        quality = json.loads(report.read_text(encoding="utf-8"))
        section3 = len(list((trans_dir / "section3").glob("*.section3.json")))
        usage = json.loads((trans_dir / "usage_summary.json").read_text(encoding="utf-8"))
    summary = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "n": args.n, "per_cell": per_cell, "seed": args.seed, "population_mode": args.population_mode,
        "with_persona": args.with_persona, "llm_mode": args.llm_mode,
        "persona_mode": args.persona_mode, "ready": quality["ready"],
        "missing_before": quality["missing_before"], "missing_after": quality["missing_after"],
        "filled_locally": quality["filled_locally"], "patient_agendas": quality["patient_agendas"],
        "distinct_patient_agendas": quality["distinct_patient_agendas"],
        "agenda_mode": quality["agenda_mode"], "agenda_calls": quality["agenda_calls"],
        "agenda_items": quality["agenda_items"],
        "persona_calls": quality["persona_calls"], "failed_profiles": quality["failed_profiles"],
        "not_processed": quality["not_processed"],
        "profiles_written": len(files), "section3_files": section3,
        "stratum_counts": dict(sorted(counts.items())),
        "usage": usage,
    }
    if "stopped_reason" in quality:
        summary["stopped_reason"] = quality["stopped_reason"]
    (root / "run_summary.json").write_bytes((json.dumps(summary, indent=2) + "\n").encode("utf-8"))
    print(json.dumps({k: summary[k] for k in ("n", "per_cell", "profiles_written", "section3_files")}))
    print(f"{'complete' if quality['ready'] else 'incomplete'}: {root}")
    cost = usage.get("cost_usd")
    money = "N/A" if cost is None else f"${cost:.6f} USD"
    if cost is not None and usage.get("cost_reported_calls", 0) < usage.get("api_calls", 0):
        money += f" (subtotal, {usage['cost_reported_calls']}/{usage['api_calls']} calls reported cost)"
    print(f"TOTAL COST for this batch: {money} | LLM API calls: {usage.get('api_calls', 0)} "
          f"(profile_translator); synthetic_profile_generator: no API calls", flush=True)
    if retval or (not quality["ready"] and args.persona_mode != "draft"):
        return 2
    return 0 if section3 == len(files) == quality["profiles"] else 1


if __name__ == "__main__":
    sys.exit(main())
