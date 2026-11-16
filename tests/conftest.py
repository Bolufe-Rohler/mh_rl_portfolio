"""Tests run in a throw-away results/models/state tree at a mini budget (never the repository's
results). The environment must be set before mhrl is imported (mhrl.config reads it once)."""
import os
import tempfile

_TMP = tempfile.mkdtemp(prefix="mhrl_tests_")
os.environ.setdefault("MHRL_RESULTS", os.path.join(_TMP, "results"))
os.environ.setdefault("MHRL_MODELS", os.path.join(_TMP, "models"))
os.environ.setdefault("MHRL_STATE", os.path.join(_TMP, "state"))
os.environ.setdefault("MHRL_BUDGET_FACTOR", "200")
os.environ.setdefault("MHRL_WORKERS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
