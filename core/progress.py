"""Crash-safe per-batch recovery for synthetic narrative generation."""
from __future__ import annotations

import hashlib
import json
import os
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import Event, Thread
from time import monotonic

from .llm_reviewer import summarize_usage
from .translator import (TranslationError, atomic_write_bytes, billing_totals, dump_json_bytes,
                         get_path, load_json, set_path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf8")).hexdigest()


@contextmanager
def exclusive_run(output: Path):
    """Prevent two concurrent launches charging the same batch. OS releases lock on exit."""
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a+b") as f:
        try:
            if os.name == "nt":
                import msvcrt
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise TranslationError("Cannot lock this batch. Check for another running process.") from exc
        yield


@contextmanager
def heartbeat(notify):
    stop = Event()
    start = monotonic()

    def waiting():
        while not stop.wait(15):
            notify(f"waiting for model | {int(monotonic()-start)}s elapsed")

    thread = Thread(target=waiting, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


class Progress:
    """The checkpoint is authoritative. The public progress view contains no narratives."""
    def __init__(self, output, prepared, translator, paths, *, resume, options):
        self.output = output
        self.file = output / "checkpoint.json"
        self.paths = paths
        self.translator = translator
        self.start_call = len(translator.usage_records)
        self.total = len(prepared)
        self.identity = digest({
            "cases": [(p, r["from_patch"], case, iid) for p, r, case, iid in prepared],
            "options": options,
            "models": [translator.drafter_model, translator.verifier_model],
            "efforts": [translator.reviewer.drafter_reasoning_effort, translator.reviewer.verifier_reasoning_effort],
            "routing": translator.routing,
        })
        self.saved = {}
        self.agendas = {}
        self.agenda_counts = {}
        self.history = []
        self.counts = {}
        self.rejections = {}
        self.completed = []
        if not resume:
            if self.file.exists():
                raise TranslationError("A checkpoint exists here. Use --resume or choose a new output folder.")
            return
        if not self.file.is_file():
            raise TranslationError("No checkpoint.json for --resume. Check the input and output directories.")
        data = load_json(self.file)
        checksum = data.pop("checksum", None)
        if digest(data) != checksum or data.get("identity") != self.identity:
            raise TranslationError("Checkpoint or inputs changed. Check the batch, model, options and patches.")
        self.saved = data["saved"]
        self.agendas = data.get("agendas", {})
        self.agenda_counts = data.get("agenda_counts", {})
        self.completed = data["completed"]
        self.history = data["usage_records"]
        self.counts = data["counts"]
        self.rejections = data["rejections"]
        for prof, report, _, _ in prepared:
            pid = report["id"]
            report["persona_calls"] = self.counts.get(pid, 0)
            report["agenda_calls"] = self.agenda_counts.get(pid, 0)
            report["rejected_attempts"] = self.rejections.get(pid, [])
            if pid in self.saved:
                record = self.saved[pid]
                for key, value in record["generated"].items():
                    previous = get_path(prof, key)
                    if key not in paths or (previous is not None and str(previous).strip()):
                        raise TranslationError(f"Conflicting cached field for {pid}")
                    set_path(prof, key, value)
                report["generated"] = list(record["generated"])
                report["restored"] = True

    def usage_records(self):
        return self.history + self.translator.usage_records[self.start_call:]

    def usage(self):
        return billing_totals(summarize_usage(self.usage_records()))

    def save(self, status, prof=None, report=None, *, passed=False, error=None):
        pid = report["id"] if report else None
        if pid:
            self.counts[pid] = report["persona_calls"]
            self.agenda_counts[pid] = report["agenda_calls"]
            self.rejections[pid] = report["rejected_attempts"]
            if report["generated"] or passed:
                self.saved[pid] = {"generated": {k: get_path(prof, k) for k in report["generated"]}}
            if passed and pid not in self.completed:
                self.completed.append(pid)
            if not passed and report["issues"] and pid in self.completed:
                self.completed.remove(pid)
        state = {
            "identity": self.identity, "saved": self.saved, "completed": self.completed,
            "agendas": self.agendas, "agenda_counts": self.agenda_counts,
            "counts": self.counts, "rejections": self.rejections, "usage_records": self.usage_records(),
        }
        state["checksum"] = digest(state)
        atomic_write_bytes(self.file, dump_json_bytes(state))
        view = {"status": status, "total": self.total, "completed": self.completed,
                "case_id": pid, "error": error, "usage": self.usage(),
                "updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        atomic_write_bytes(self.output / "progress.json", dump_json_bytes(view))
