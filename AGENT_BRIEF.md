# Agent brief: MH-RL portfolio

Read this first in every session that works on this project. Then read LAB_NOTEBOOK.md.

## The goal (Antonio's words, paraphrased)
Find the **best algorithm for each benchmark function**: a per-function portfolio of
specialists built from top continuous metaheuristics (L-SHADE, jSO, IPOP/BIPOP-CMA-ES,
UES-CMA-ES, recent CEC winners, ...) each optionally driven by a learned controller
(RL policy or learned schedule). The hope is that RL/learned schedules end up among the best
specialists, but the portfolio must be honest: it records whatever wins.
Antonio has delegated the research direction to the agent: decide what to test next and how,
and log the reasoning. **Keep all collected information** (never delete results, models, logs).
Long-term outputs are papers on: specialist algorithms; RL-based / schedule-adaptive
metaheuristics; hyper-heuristics; automatic algorithm selection; function-family /
landscape-topology analysis; and anything else the data supports.

## How the system works
* Lives in `~/Desktop/MH-RL portfolio` on Antonio's desktop (Ubuntu 24.04, Intel Core Ultra 5 245
  with 14 cores, 32 GB RAM, RTX 4000 Ada 20 GB, 512 GB disk). A worker daemon (`mhrl.daemon`,
  systemd user service `mhrl-portfolio`) runs jobs from a SQLite queue, one at a time, each in a
  fresh subprocess, so updated code takes effect from the next job without a restart.
* The agent **cannot run commands on the desktop**. It can only read files (stage them) and write
  files into the folder (commit). So the agent's levers are:
  1. Code changes in `mhrl/` (new algorithms, controllers, job kinds). Always test in the
     cloud workspace first (pip install -r requirements.txt with Python 3.12; ioh has no 3.13
     wheel). A broken import breaks every job.
  2. New job files in `inbox/NNN_description.json` (format in mhrl/jobqueue.py; generator in
     mhrl/plan.py). Number files sequentially; check `inbox/processed/` for the last number.
* If the heartbeat (`state/heartbeat.json`) is stale (more than about 3 hours old while jobs are
  pending), the daemon is down. Tell Antonio to run `./status.sh` / `systemctl --user restart
  mhrl-portfolio`. The agent cannot restart it.

## Experimental protocol (do not change silently: comparability across months depends on it)
* BBOB via ioh. **Test instances 1-15** (4 runs each, seeds 100000*iid + r) are never used for
  training or tuning. Train/tune instances 1001-2000.
* Budget 10,000*D evaluations, 50 control intervals. Reward is the per-interval decrease of
  log10(f-f*), floored at 1e-8. f* is never in observations.
* Score per run: final log10 error if unsolved; -8 - (1 - nfe/budget) if solved. Lower is better.
* Portfolio rule: a challenger replaces the cell's default only with a better mean score and a
  one-sided Mann-Whitney p < 0.05 against the default (mhrl/report.py).
* **Never reuse a label for a different method.** New controller or hyperparameters means a new
  variant name (e.g. `ppo_lstm_v2`, `gtrxl_v1`). Re-running a label overwrites its eval file.
* Every algorithm's zero action must reproduce its published default configuration.
* Eval trajectories (obs, actions, rewards, curves) are saved in results/cells/*/traj_*.npz and
  form a growing offline dataset. Keep their format backward compatible.
* If the protocol must change (e.g. a new budget), use new cell names or a new dimension tag
  rather than mixing.

## Antonio's framing, 2026-11-04 (binding)
* **The goal is understanding, not making any one algorithm win** (UES-CMA-ES included). The project maps the differences
  between benchmarks and their functions beyond their names, learns which algorithms (and controllers) do better or worse
  where and why, builds the portfolio from that, and groups functions into classes (landscape features, winner profiles,
  transfer). It is the foundation for several future projects (Antonio will explain later).
* Consequences: prefer experiments that explain a difference (an ablation, a transform stripped, train-vs-test instance,
  a cross-suite counterpart) over experiments that only push one arm's score. Report losses and ties as carefully as wins.
  Track cross-suite counterparts (e.g. BBOB f3 / CEC'13 F11 / CEC'22 F4) as explicit comparisons.

## Downstream projects this work feeds (Antonio, 2026-11-04)
1. **Hyper-heuristics**: the portfolio's algorithms are the low-level heuristics; RL-based ones matter most for
   hyper-heuristics in dynamic optimization.
2. **Dynamic optimization** (where RL gains most): RL specialists known to work across a broad range of static problems are the
   base for a dynamic-optimization generalist.
3. **Solving difficult functions**: a small set of very hard functions, "whatever it takes"; ties to search mechanism vs topology,
   hyper-heuristics and portfolios.
4. **Applied problems** (PUF modelling attacks with RL-controlled multi-restart; training quantum circuits, e.g. to sample
   solutions for counting; SHAP/LIME approximation; others): onboarding protocol = run the whole portfolio on a set of instances,
   characterise the problem's topology from the results, pick the algorithm family to focus on.
Implications for design choices here: (a) keep every algorithm steppable with a clean state interface, so a hyper-heuristic can
switch or hand over mid-run; (b) value robustness across instances/functions of an RL arm, not only its peak score (train/test
instance splits, cross-function transfer, group generalists); (c) keep observations offset/scale invariant and free of f*;
(d) landscape features (ELA) + winner profiles per function/instance are a core deliverable (they drive function classes,
algorithm selection and the applied-problem protocol); (e) keep the problem interface generic (mhrl/suites.py), so an applied
black-box problem can be dropped in and swept by the whole portfolio; (f) keep a registry of the hard set.

## Antonio's rulings, 2026-11-02 (binding)
* **All RL code in TensorFlow** (2026-11-02): Antonio's research and deployment are TF-based, and PyTorch is
  problematic on Compute Canada, where the project will move. No new PyTorch (SB3) RL arms from now on; existing
  PyTorch results and labels are kept as they are (historical; the 18 requeued ppo_res_v1 trainings finish in PyTorch
  and serve as the reference the TF port must reproduce). TF ports get new labels (`*_tf`), never reuse old ones.
  **Shared RL base = Antonio's own TF PPO** (`uescmaes_rl.ppo` / `policy_net`), driven through a thin adapter for every
  algorithm (vendored code unmodified); a TF LSTM policy is added as a variant for all algorithms incl. UES. The old
  PyTorch arms are a historical curiosity, not like-for-like baselines.
* **Archiving rule:** a function is "strongly solved" and archived when arms of at least two different
  algorithm *families* (DE: lshade, jso; CMA-ES: bipop, bipopa, lqcma; UES-CMA-ES: its own family) each
  solve 60/60 test runs. Archived = no new tuning/RL arms; keep all results; new algorithms still get eval/default.
  Registry: `archive.json` (project root). Check it before queuing work. Effort goes to the active (hard) set.
* **Benchmark expansion at D=20, budget 10^4·D for all suites** (larger budgets = a separate future branch):
  CEC 2022 next (ioh ids 1001-1012, D=20 supported, single official instance), then CEC'13 (28 functions;
  opfunu at D=20 is the reference, too slow for tuning/RL -> own vectorised implementation validated against it).
  New suites get their own cell names (e.g. `cec22`); BBOB cell names stay unchanged.
* **Instance protocol for single-instance suites (CEC):** test = the official instance (official shift/rotation data,
  60 seeded runs); tuning and training only on regenerated instances of the same function (random shift, rotation and,
  for hybrids, permutation, drawn from a fixed training seed range). Never tune or train on the official instance.
  Note: Antonio's earlier CEC'13 UES-RL results (opfunu, D=20) trained and tested on the official instance, so they
  measure generalization across run seeds, not across instances; opfunu was never checked against the official C code.

## Antonio's rulings, 2026-10-29 (binding)
* **Strongest algorithms first**, at the current setting (BBOB, D=20, 10^4·D), before moving to higher
  dimensions or harder suites. The central question: **do strong algorithms also gain from learned
  control (RL / schedules)?** Every strong algorithm therefore gets default, tuned-static, schedule and
  RL arms where feasible.
* **Any controller structure is welcome** (fixed intervals, variable-length segments, hyper-heuristic
  switching, ...); uniform control across algorithms is not a goal. External algorithms with their own
  controllers (e.g. UES-CMA-ES + TF PPO, `external/uescmaes-rl`) are run as provided.
* **Report two groups separately:** speed group f1-f14 (solved by nearly everything; ranking = speed,
  ERT kept as an extra metric) and hard group f15-f24 (reliability/precision).
* **Effort asymmetry caveat (2026-10-30):** the UES-CMA-ES controller (knob set, observation window,
  segment-level decisions, reward, PPO settings) is the product of weeks of prior research; the L-SHADE/BIPOP RL
  controllers here are first attempts. Do not conclude "algorithm X benefits more from RL" without giving the
  other algorithms comparable controller-design effort (knob choice, observations, decision points, memory).
  Open arms: refined RL for L-SHADE/BIPOP(-a); recurrent (LSTM) controllers for UES-CMA-ES (new labels).
* **Long horizon (into 2027), no rush.** "Solving BBOB at D=20" is one angle; a central theme is the **hard
  functions** (f19-f24 especially): their topology/landscape structure, why algorithms fail there, and what
  controllers learn to do on them (knob trajectories, ELA features, cross-function transfer).
* Next after the current setting: higher dimensions (D=40, 100) and harder suites (CEC 2017/2022, CEC'13).

## Research roadmap (the agent may revise it; log changes in the notebook)
1. **Phase 1, running:** L-SHADE × {default, tuned-static, ppo_lstm} on all 24 BBOB functions, D=20.
2. **Stronger non-RL baselines:** piecewise schedules (3-5 phases, tuned with CMA-ES on
   training instances). RL has to beat the best *schedule*, not only the best constant setting.
3. **More base algorithms** (status 2026-10-29: lshade, bipop, ues, bipopa = pycma BIPOP-aCMA-ES, lqcma =
   lq-CMA-ES default-only on the speed group; 2026-11-02: jso = jSO (own port) added; still to port: L-SRTDE (CEC 2024 winner), HSES (CEC 2018),
   EA4eigN100 (CEC 2022), HCMA / NBIPOP-aCMA-ES, PSA-CMA-ES, a BFGS/NEWUOA multistart speed control): BIPOP/IPOP-CMA-ES (control: sigma scaling, restart triggers,
   popsize at restart), jSO, UES-CMA-ES (Antonio has an implementation; ask him to drop it in),
   NL-SHADE-LBC, and the recent CEC winners (verify with a web search). Port carefully and
   check against published results where possible.
4. **Better controllers:** memory/transformer policies (GTrXL-style or a small transformer
   over the interval history; use the GPU); discrete operator/algorithm switching inside one run
   (hyper-heuristic controller); offline RL / Decision Transformer trained on all collected trajectories.
5. **Generalization and structure:** specialists vs. generalists per BBOB group; a cross-function
   transfer matrix (train on f_i, test on f_j) gives a learned function-similarity map for
   the function-family/topology analysis; dimension transfer (D=10, 40).
6. **Algorithm selection:** ELA features (pflacco) → predict the portfolio cell's winner;
   compare against the virtual best solver and the single best solver.

Prefer experiments that answer a question a paper needs. Keep the queue non-empty, with
roughly 1-3 days of work queued. Training cost measured 2026-10-28: 18-30 min per cell for 1M PPO steps (12 envs); tune_static 1-2.5 min; tune_schedule est. 5-10 min; evals seconds.

## Session routine
1. Stage and read: LAB_NOTEBOOK.md, results/queue_status.csv, results/portfolio.md,
   results/all_evals.csv, state/heartbeat.json, recent logs of failed jobs, and train_log.csv
   files for finished training.
2. Analyze what's new and look for failures. Check that the results make sense (e.g. a policy
   much worse than its own default usually means a bug or a training failure).
3. Decide the next step(s). Implement, test in the cloud, then commit code and inbox files.
4. Append a dated entry to LAB_NOTEBOOK.md: observations, decisions, why, what was queued.
5. Update the portfolio dashboard artifact (its URL is in the notebook; create it if missing).
6. Message Antonio only if something is noteworthy (a result, a failure needing him, a decision
   he should weigh in on). Keep it short.
