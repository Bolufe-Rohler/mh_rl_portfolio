# UES–CMA-ES with TensorFlow PPO

A standalone research project for learning how to control a UES–CMA-ES restart
metaheuristic. **TensorFlow 2.20 / Keras is the only deep-learning framework.**
The project runs on CPU and parallelizes complete optimization episodes across
worker processes.

One episode is one optimization run. After a fixed initial segment, the
controller chooses the next segment's parameters: UES explores, CMA-ES refines
its best solution, and an acceptance rule chooses the next restart state.

## Install

Use Python 3.11 or 3.12 and a dedicated virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[cma,bench,rl,dev]"
python -m pip check
```

On Windows, activate with `.venv\Scripts\Activate.ps1` in PowerShell.
The distribution is named `uescmaes-tf`; Python imports remain `uescmaes_rl`.

`cma` supplies the campaign's PyCMAAdapter. `bench` adds BBOB/CEC benchmark
adapters. `rl` installs the pinned TensorFlow CPU runtime. `dev` installs pytest.
For baseline-only work, omit `rl`. Do not use the NumPy CMA-ES fallback for a
reported campaign without explicitly recording and justifying the backend.

## Train and resume

A small local smoke test:

```bash
python experiments/train.py --suite handwritten --d 3 --functions 1,2 \
  --budget 600 --width 16 --depth 1 --episodes-per-update 2 \
  --updates 2 --workers 2 --out runs/smoke
```

Continue it with the same experiment options and `--resume auto`:

```bash
python experiments/train.py --suite handwritten --d 3 --functions 1,2 \
  --budget 600 --width 16 --depth 1 --episodes-per-update 2 \
  --updates 10 --workers 1 --out runs/smoke --resume auto
```

`--updates` is the total target. Worker count may change during recovery;
algorithm/environment settings are checked against the checkpoint.
The atomic `checkpoint.npz` includes model weights, Adam state, minibatch RNG,
collector position, configuration and committed history. Recovery occurs at
completed-update boundaries.

For Narval, use the persistent environment `$HOME/venvs/uescmaes_tf_cpu` and
submit through Slurm. Read [the Narval runbook](experiments/slurm/narval/README.md)
and [TensorFlow operations](docs/14-tensorflow-operations.md) before a pilot.
After setup, create `logs/` and submit the TensorFlow smoke:

```bash
mkdir -p logs
sbatch --account=<cpu-account> experiments/slurm/narval/02-tensorflow-smoke.sh
```

Cluster installation, memory use and signal delivery must be verified there.

## Research design

- Multi-head actor–critic: separate actor/value trunks, two 128-unit hidden
  layers by default, continuous Gaussian and categorical decisions.
- Segment-level PPO with undiscounted return, GAE, clipped policy loss, value
  MSE, entropy regularization and gradient clipping.
- A 108-input history window from three 36-feature observations; observations
  exclude the known optimum. The training reward may use it.
- Restricted action authority supports controlled ablations.
- Static, VNS, conditioning and random policies provide learning-free baselines.
- Optimizer and RL environments share the same episode loop.
- Frozen reference defaults: `tol_fun=0`, retained covariance, 5% initial
  segment, balanced preset and PyCMAAdapter.

## Layout

| Directory / module | Purpose |
| --- | --- |
| `src/uescmaes_rl/ues.py`, `cmaes.py`, `hybrid.py` | Optimizer kernels and backend interface |
| `restart.py`, `observations.py`, `actions.py`, `env.py`, `rewards.py` | Episode, observations, controls and rewards |
| `policy_net.py`, `ppo.py`, `rollout.py` | TensorFlow network, learner and process collectors |
| `design.py`, `stats.py`, `results.py`, `report.py`, `provenance.py` | Experimental design and analysis |
| `experiments/` | Training, evaluation, sweeps and Slurm entry points |
| `tests/` | Mathematical, reproducibility and research contracts |
| `docs/` | Current operations and inherited research design records |

## Validation and status

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  pytest tests/ -q -m "not slow"
```

See [VALIDATION.md](VALIDATION.md) for the delivered test results and limits.
End-to-end operation is not evidence of generalization or superiority over
baselines; those require the planned held-out campaign.

This is an independent initial project, with no predecessor Git history or
legacy RL results. [ORIGIN.md](ORIGIN.md) records scientific/code provenance.
Start here and in [HANDOFF.md](HANDOFF.md); older `docs/project/` notes are
research history and may describe decisions that were subsequently superseded.
