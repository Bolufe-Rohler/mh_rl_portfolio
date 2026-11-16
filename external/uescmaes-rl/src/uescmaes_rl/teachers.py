"""Specialist teachers for the LION generalist (claude/lion2027-plan.md §2).

A teacher answers one question: on training function f, at this observation,
what would f's own specialist do?  The generalist learns to imitate that
(arms A2/A3) without ever being told f, so it has to recognise f from what it
observes.

A REGISTRY (JSON, built by experiments/select_teachers.py and reviewed before
use) names, per function, either a trained specialist checkpoint or REF:

    {"protocol": "lion-v2",
     "authority": ["segment_budget_frac", ...],          # the student's knobs
     "teachers": {"11": {"kind": "checkpoint", "run": "g12_f11_s1",
                         "path": "$SCRATCH/uescmaes-tf/runs/g12-f11/s1/checkpoint.npz"},
                  "1":  {"kind": "ref", "reason": "REF solves it"}}}

Paths may use environment variables.  Every checkpoint is checked against the
student's action space and must have been trained on the full observation.
A REF teacher always proposes REF's action (agreed with Antonio 2026-10-16
for functions REF already solves, and where no specialist beats REF).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from uescmaes_rl.actions import ActionSpec


class TeacherSet:
    def __init__(self, registry, spec: ActionSpec):
        if isinstance(registry, (str, Path)):
            registry = json.loads(Path(registry).read_text())
        self.registry = registry
        self.spec = spec
        want = set(registry.get("authority") or [])
        have = {k.name for k in spec.continuous} | {c.name for c in spec.categorical}
        if want != have:
            raise ValueError(f"registry authority {sorted(want)} != student's {sorted(have)}")
        ref = spec.reference
        self.z_ref = np.asarray(spec.encode(ref), np.float32)
        self.cat_ref = np.asarray([c.choices.index(getattr(ref, c.name))
                                   for c in spec.categorical], np.int64)
        self.nets, self.kinds = {}, {}
        for key, t in registry["teachers"].items():
            f = int(key)
            if t["kind"] == "ref":
                self.kinds[f] = "ref"
            elif t["kind"] == "checkpoint":
                self.nets[f] = self._load(os.path.expandvars(t["path"]), f)
                self.kinds[f] = "checkpoint"
            else:
                raise ValueError(f"f{f}: unknown teacher kind {t['kind']!r}")

    def _load(self, path, f):
        from uescmaes_rl.ppo import PPOTrainer
        if not Path(path).exists():
            raise FileNotFoundError(f"f{f}: teacher checkpoint not found: {path}")
        tr = PPOTrainer.load(path)
        rc = tr.run_config or {}
        if set(rc.get("authority") or []) != {k.name for k in self.spec.continuous} | {
                c.name for c in self.spec.categorical}:
            raise ValueError(f"f{f}: teacher {path} controls {rc.get('authority')}")
        if rc.get("observation_mode", "state") != "state":
            raise ValueError(f"f{f}: teacher {path} was trained state-blind")
        if (tr.net.n_continuous, tuple(tr.net.logit_sizes)) != (self.spec.n_continuous,
                                                               tuple(self.spec.logit_sizes)):
            raise ValueError(f"f{f}: teacher {path} has a different action layout")
        return tr.net

    @property
    def functions(self):
        return sorted(self.kinds)

    def label(self, obs, fn_ids):
        """Teacher actions for a batch: (z [n, n_continuous] in [-1, 1],
        categorical indices [n, n_heads]).  `fn_ids` gives each row's function."""
        obs = np.asarray(obs, np.float32)
        fn_ids = np.asarray(fn_ids, int)
        n = len(obs)
        z = np.empty((n, self.spec.n_continuous), np.float32)
        cat = np.empty((n, len(self.spec.logit_sizes)), np.int64)
        for f in np.unique(fn_ids):
            if f not in self.kinds:
                raise KeyError(f"no teacher for f{f}")
            rows = np.flatnonzero(fn_ids == f)
            if self.kinds[f] == "ref":
                z[rows] = self.z_ref
                cat[rows] = self.cat_ref
                continue
            # a teacher reads the plain observation: an oracle student's input
            # carries the function's one-hot after it (observation mode state+id)
            zt, ct, *_ = self.nets[f].act(obs[rows][:, :self.nets[f].obs_dim], deterministic=True)
            z[rows] = zt.numpy()
            if len(ct):
                cat[rows] = np.stack([c.numpy() for c in ct], axis=-1)
        return z, cat

    def describe(self):
        """For a run's identity: function -> teacher run (or "REF")."""
        return {str(f): (self.registry["teachers"][str(f)].get("run", "checkpoint")
                         if k == "checkpoint" else "REF") for f, k in sorted(self.kinds.items())}
