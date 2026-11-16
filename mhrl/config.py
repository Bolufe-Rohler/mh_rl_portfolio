import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
CELLS = RESULTS / "cells"
MODELS = ROOT / "models"
STATE = ROOT / "state"
LOGS = ROOT / "logs"
INBOX = ROOT / "inbox"

for _d in (RESULTS, CELLS, MODELS, STATE, LOGS, INBOX, INBOX / "processed"):
    _d.mkdir(parents=True, exist_ok=True)


def settings():
    s = {"workers": 12, "poll_seconds": 60, "max_attempts": 3}
    f = ROOT / "settings.json"
    if f.exists():
        try:
            s.update(json.loads(f.read_text()))
        except Exception:
            pass
    if "MHRL_WORKERS" in os.environ:
        s["workers"] = int(os.environ["MHRL_WORKERS"])
    return s


def _tag(fid):
    from .suites import tag  # BBOB "f15" (unchanged), CEC 2022 "cec22_f01"
    return tag(fid)


def cell_dir(algo, fid, dim):
    d = CELLS / f"{algo}_{_tag(fid)}_d{int(dim)}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def model_dir(algo, fid, dim, variant):
    d = MODELS / f"{algo}_{_tag(fid)}_d{int(dim)}" / variant
    d.mkdir(parents=True, exist_ok=True)
    return d
