# Vendored: UES-CMA-ES + TensorFlow PPO (Antonio Bolufé-Röhler)

Copied 2026-10-29 from `uescmaes-rl-main.zip` (dropped by Antonio into the project folder;
sha256 cac8ffab6aeacdbbb3c24c55a96b75fec6ede9fa14d91ef64ed94c2be55d4a4b), source repo
github.com/Bolufe-Rohler/uescmaes-rl, branch main.

Only what the portfolio runs is copied, **unmodified**: `src/uescmaes_rl/`,
`experiments/train.py`, `experiments/run_arm.py`, plus README/ORIGIN/HANDOFF/pyproject for
provenance. The full archive (tests, docs, CEC'13 results) stays in the zip.

The portfolio uses it through `mhrl/ues_bridge.py` (algorithm name `ues`): training runs the
repo's own `train.py` with one substitution, a drop-in EnvFactory that draws a random BBOB
training instance (1001-2000) per episode; evaluation runs the repo's REF static policy and its
`Learned` checkpoint policy on the standard test instances 1-15. Extra dependencies:
tensorflow-cpu==2.20.0, cma==4.5.0 (installed by the `setup_ues` job).
Runs on Python 3.12 (the repo's pyproject says <3.12 only because of opfunu, which BBOB does not
need); 191 of the repo's non-slow tests pass here, the failures being CEC'13/COCO/matplotlib/Slurm
environment tests.

## Local modifications (2026-11-19, analytics paper X5: engine `ues13`)

Antonio's decision (19 Nov): the in-run knobs live in this vendored copy, not upstream, so
`uescmaes-rl`, B1 and the LION code stay untouched. Every change is inert unless a checkpointer
is attached, and the tests show existing episodes are bit-identical:

- `inrun.py` (new): checkpoint clock, the three in-run knobs (UES threshold multiplier, CMA-ES
  step-size kick, CMA-ES tolerance scale), `UESInRunEnv`, `LearnedInRun`, `run_episode_inrun`.
- `ues.py`, `hybrid.py`, `cmaes.py` (`PyCMAAdapter`): bodies became generators
  (`_run_ues_g`, `_run_segment_g`, `run_g`) that yield at checkpoints; the original functions
  drain them and return exactly what they returned before.
- `restart.py`: `episode_steps(..., inrun=None)`.
- `policy_net.py`, `ppo.py`, `rollout.py`: per-decision action masks (`act_masked`,
  `evaluate_masked`, `_minibatch_masked`), used only when the environment has `live_mask`.
