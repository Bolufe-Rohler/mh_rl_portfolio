# Lab notebook: MH-RL portfolio

Append-only, newest entry at the bottom. Each entry: date, what was observed, what was decided and why, what was queued.

Dashboard artifact URL: https://claude.ai/artifact/YRdVk7vkGk3o8UaEZ3gE4p

---

## 2026-10-27: Project start
- Built v1: steppable L-SHADE with a 4-dim control action (p, F shift, CR shift, LPSR exponent;
  zero = standard L-SHADE), BBOB via ioh, D=20, budget 200k evals, 50 control intervals,
  RecurrentPPO (LSTM 64, MLP [64,64], log_std_init=-1 so training starts near the default).
- Verified in the cloud: default L-SHADE solves f1, f8, f10 to 1e-8; f15 ≈ 10^0.7, f24 ≈ 10^1.5,
  f21 solved in about half the runs. Full run ≈ 0.15-1.5 s.
- Small-scale pipeline test on f21: a tuned constant action (p up, CR down) already scored
  -7.0 vs -2.2 for default (p=0.016, small sample). Fixed configurations are strong baselines.
- Queued: 001 pilot (f8, f15, f17, f21, f22, f24; priority 100), then 002 the other 18 functions
  (priority 50). Every cell: eval/default, tune_static, eval/static, train/ppo_lstm (1M steps), eval/ppo_lstm.
- Next decisions to make once the pilot is in: (a) is 1M steps enough (look at train_log.csv
  plateaus)? (b) add piecewise-schedule baselines; (c) the second algorithm: BIPOP-CMA-ES.

---

## 2026-10-28 (00:40 UTC session): Phase 1 L-SHADE mostly in; RL reward misaligned with the score
**State.** Daemon healthy (heartbeat 00:27 UTC, running f04 train/ppo_lstm). All 24 default/static
evals done; ppo_lstm trained+evaluated on 9 cells (f1, f2, f3, f8, f15, f17, f21, f22, f24); 14 cells
of v1 training left (~6 h). One transient failure (f21 tune_static attempt 1, daemon restart) recovered.
Measured training cost: 1M PPO steps = 18-30 min per cell (not 1-2 h); tune_static 1-2.5 min; evals seconds.

**Observations.**
- Tuned static beats default on 17/24 cells, often hugely on multimodal ones: f21 -7.31 vs -2.13
  (success 0.73 vs 0.27), f16 -0.48 vs 0.57, f19 -0.50 vs 0.02, f22 -0.41 vs 0.61, f23 -1.19 vs -0.26.
  On f7 and f12 the static config is *worse* than default on test (success 0.93/0.95): Sobol pick overfit to
  training-instance noise (8/32-run screening). f20 static = default.
- ppo_lstm wins only on f1, f2, f3, f8, all solved by every controller, by solving faster (scores -8.6..-8.9).
  On the hard cells RL loses to static: f21 -6.71 vs -7.31, f22 -0.10 vs -0.41, f24 1.46 vs 1.45,
  f15 tie; f17 RL is worse than default (success 0.88 vs 0.97).
- **Diagnosis 1 (reward/score mismatch).** The episode return is log10(e0) - max(log10 e_final, -8), so once a
  run solves, speed earns nothing except via gamma=0.99 discounting. The score ranks solved runs by speed.
  train_log.csv confirms: on f3 and f8 the training return is flat from the first 100k steps (f3 10.78 every
  bucket; f8 12.92 -> 12.88), i.e. nothing was learned; the "wins" on f1-f3, f8 are from an arbitrary
  near-constant policy shift. 
- **Diagnosis 2 (train vs. eval gap).** On f17/f21 training success rises (f21 0.78 -> 0.93, f17 0.77 -> 0.95,
  stochastic policy, training instances) yet deterministic test eval is 0.88/0.77. Either sampling noise in the
  parameters is itself useful, or deterministic action != good action. Cheap to test.
- p-values of ~1e-21 are complete separation of 60 vs 60 runs, as expected for speed differences on solved cells.

**Decisions.**
1. New job kind `tune_schedule` (roadmap item 2): CMA-ES over K equal-phase piecewise schedules, warm-started
   from the static action, common random numbers per generation, fresh 32-run refinement of finalists
   (CMA mean, static tiled, default, 5 best seen). Labels `sched3` (30 gens x 12 x 8 runs) and `sched5`
   (40 x 14 x 8). This is the non-RL bar RL must clear. Own CMA-ES in mhrl/cmaes.py (no new dependency).
2. Score-aligned reward, as a new variant (protocol for evals unchanged): MHEnv(reward_mode="score") adds a
   terminal bonus 1 - nfe/budget when solved, so return = log10(e0) - score; gamma 1.0. Variant `ppo_lstm_v2`.
3. Residual RL: `ppo_res_v1` = v2 acting around the tuned static action (applied = clip(static + a)). The policy
   starts at the static config, so it only has to learn deviations from a strong baseline.
4. Diagnostic `ppo_lstm_stoch`: evaluate v1 policies with sampled actions (torch seeded per run).
5. v1 continues on the remaining 14 cells (complete Phase 1 table). Old labels/results untouched; eval of
   existing labels is code-path identical (verified in cloud: default env returns unchanged).
Tested in the cloud: full miniature pipeline (D=5, budget 400*D) through eval/default, tune_static, eval/static,
tune_schedule, eval/sched3, train+eval ppo_lstm, eval ppo_lstm_stoch, train+eval ppo_res_v1; selftest passes.

**Queued** (priorities: higher first).
- 004 ppo_lstm_stoch eval x24 (prio 72, each after its train job).
- 003 sched3 x24 (prio 70/71), sched5 x24 (65/66). Est. 5-10 min each -> ~5-7 h.
- 005 ppo_res_v1 + ppo_lstm_v2 on hard f15-f24 (prio 60-62), then on f1-f14 (prio 40-42), 1M steps each.
  Est. 48 trainings x ~25 min = ~20 h. With remaining v1 (~6 h) the queue holds ~1.3-1.5 days.

**Next.** When sched/v2/res results land: does RL beat the best *schedule*? If res > static on hard cells, extend
to the other algorithms. Next code step: BIPOP-CMA-ES as second algorithm (roadmap 3), since L-SHADE fails f15,
f16, f19, f20, f22-f24 and CMA-ES restarts are the obvious complement. Also consider re-tuning static with more
refine runs on f7/f12 (overfit) under a new label (`static_v2`), never overwriting `static`.
Dashboard created: https://claude.ai/artifact/YRdVk7vkGk3o8UaEZ3gE4p

---

## 2026-10-29 (14:40 UTC session): L-SHADE phase complete; RL ≈ best schedule; BIPOP-CMA-ES added
**State.** Queue drained at 09:14 local (all 336 jobs done, 0 failures since the last entry); daemon alive
(heartbeat fresh) but idle for ~5.5 h. All 8 controllers evaluated on all 24 L-SHADE D=20 cells.

**Observations (L-SHADE, D=20).**
- Mean rank over 24 cells (1 = best): ppo_res_v1 2.7, sched3 3.7, sched5 3.8, ppo_lstm 3.8, ppo_lstm_v2 4.4,
  ppo_lstm_stoch 4.4, static 5.7, default 7.5. Residual RL around the tuned static action is the best single
  controller, and score-aligned reward without the residual base (v2) didn't help over v1.
- **Head-to-head vs the best non-RL baseline (static/sched3/sched5) on the hard cells f15-f24** (one-sided MW, 60 v 60):
  ppo_res_v1 is significantly better only on **f16** (-1.91 vs sched5 -1.22, p=5e-4). Ties on f15, f19, f21
  (-7.71 vs -7.54, p=0.35), f22, f23, f24; sched3 slightly better on f20 (p=0.025). On f17/f18 RL solves faster
  when it solves but solves less often (f17 0.93 vs 1.00, f18 0.85 vs 0.88), so the mean favours the baseline
  while the rank test favours RL. Note for papers: on mixed solved/unsolved cells the MW test on the score
  and the mean can disagree; report success rate + ERT alongside.
- On f1-f14 (solved by everything) all differences are speed only (≤0.2 score units). Learned control is
  worth ~nothing there beyond a good schedule.
- Conclusion: for L-SHADE, **RL ≈ a well-tuned 3-5 phase schedule**; the remaining gap on f15, f16, f19, f20,
  f22-f24 is the base algorithm (0 successes for every controller). Next lever = more base algorithms.
- Sanity: no controller is much worse than its own default except static/sched5 on f7 (Sobol/CMA overfit,
  known). ppo_lstm_stoch ≈ ppo_lstm everywhere except f18 (worse); diagnostic closed: sampling noise is not
  what makes training success higher.

**Decisions.**
1. Roadmap 3 started: **BIPOP-CMA-ES** (`mhrl/algorithms/bipop.py`, algo name `bipop`). Own implementation of
   Hansen 2009: lambda_def=4+3lnD, x0~U[-4,4]^D, sigma0=2, standard termination criteria, interlaced
   large (IPOP doubling) / small (random lambda, sigma0·10^-2U) regimes, small runs while
   budget_small < budget_large. Action (zero = default): a0 sigma kick 2^a0 per interval, a1 restart
   tolerance ×10^(6a1), a2 next-restart popsize ×4^a2, a3 regime bias ×4^a3.
   Checked in the cloud (4 runs each, test instances): solves f1, f2, f7, f8, f10, f12, f21 with evaluation
   counts in line with published IPOP/BIPOP ERTs (f8 ≈ 2.2e4, f10 ≈ 1.9e4 evals at D=20). Complements L-SHADE
   exactly where it fails: **full 60-run eval of bipop/default on f16 = -3.16, success 0.18** (best L-SHADE:
   -1.91, 0 successes); f23 ≈ -1.5, f24 ≈ 1.37 (best L-SHADE 1.435). Much worse on f3 (0.8 vs solved) and f22.
   Run time 0.1-10 s per run (vs 0.15-1.5 s for L-SHADE).
2. **Portfolio rule generalised to several algorithms** (report.py): the cell reference is the best *default*
   over all algorithms; a challenger must beat it by mean and MW p<0.05 vs that reference's runs. With one
   algorithm it is identical to the old rule (verified on f15-f24: same winners and p). all_evals.csv still
   reports p vs the challenger's own algorithm default. portfolio.csv gains a `default_algo` column.
3. Labels for bipop reuse the same method names (static, sched3, ppo_res_v1 = same tuner / same RL setup),
   which is consistent: a label names a method, the cell names the algorithm.
4. RL on bipop only where BIPOP looks like the leading algorithm and nothing solves reliably (f16, f23, f24),
   because one 1M-step training costs ~3-4 h on bipop (episodes are ~6x slower than L-SHADE). Revisit after
   the baselines land.

**Queued.**
- 006_bipop_baselines_d20: 24 cells × {eval/default, tune_static, eval/static, tune_schedule sched3, eval/sched3}.
  Hard cells f15-f24 first (prio 88-90), then f1-f14 (prio 70-72). Est. ~40 min per hard cell, less on easy
  ones → ~10-12 h.
- 007_bipop_res_rl_d20: ppo_res_v1 train+eval on bipop f16, f23, f24 (prio 30-31). Est. ~10-12 h.
  Total ≈ 1 day.

**Next.** When bipop baselines land: per-cell winner table across algorithms (the first real portfolio).
Then candidates: (a) jSO / NL-SHADE-LBC or a recent CEC winner (verify with a web search) as third algorithm;
(b) ask Antonio for his UES-CMA-ES implementation; (c) hyper-heuristic controller that switches L-SHADE ↔ BIPOP
inside a run (the two are complementary per function, maybe also per phase); (d) ELA features for selection.

---

## 2026-10-29 (16:30 UTC, interactive with Antonio): UES-CMA-ES + PPO added as provided; first 3-algorithm portfolio
**Antonio's rulings (this session).** (1) Running his UES-CMA-ES on BBOB here is fine: BBOB is the locked test
set only for the *generalist* of the uescmaes-rl project. (2) Uniform RL control across algorithms is **not** a
goal: the portfolio should explore all kinds of controllers (fixed intervals, variable-length segments, ...);
use UES-CMA-ES-PPO **as provided**. Roadmap item 4 widens accordingly: any controller structure is fair game.

**Integration** (`mhrl/ues_bridge.py`, algo name `ues`; code vendored unmodified in `external/uescmaes-rl/`,
from `uescmaes-rl-main.zip`, sha256 cac8ffab..., see VENDORED.md):
- Training runs the repo's own `experiments/train.py`; the only substitution is a drop-in EnvFactory that draws a
  random BBOB training instance (1001-2000) per episode (the repo's BBOB factory uses instance 1, a test instance).
- Evaluation: test instances 1-15 × 4 runs, seeds 100000*iid + r, budget 10,000·D, our score. A counting wrapper
  around the objective records the evaluation at which 1e-8 is first reached (the optimizer itself always runs
  its full budget, as in the repo). Labels: `default` = REF (StaticPolicy(Action()), final_segment "rest", the
  rule the specialists train under); `ppo_g12` = Stage 2e specialist config (g12 knob set: segment_budget_frac,
  fe_fraction_ues, c_rel, alpha_start, step_ratio, gamma, sigma0_k, lambda_mult, init_radius, c0_source; 900
  updates × 32 episodes, 2×128, lr 3e-4, entropy 0.01, init ref, annealed exploration, det. eval every 50
  updates on 16 seeds); `ppo_g12_stoch` = same checkpoint, sampled actions. traj_*.npz for ues holds curve,
  per-decision z and budget fraction, segment count (no obs: the window is 108-dim and segment-level).
- Deps: tensorflow-cpu 2.20.0 + cma 4.5.0 (added to requirements.txt; installed on the desktop by job
  `ues/setup`, OK: tf 2.20.0, cma 4.5.0, torch 2.14.1+cu130, numpy 2.5.4). Verified in the cloud on Py 3.12:
  191 of the repo's non-slow tests pass (failures are opfunu/cocoex/matplotlib/Slurm environment tests);
  mini pipeline eval(default) → train_ues (2 updates) → eval det/stoch runs.

**First results (desktop).**
- UES REF (`ues/default`): best default on f1, f2, f5, f9, f10, f11 (fast solves) and f19 (-1.15, best of all
  algorithms); fails separable/multimodal f3, f4, f7 and also f12, f13, f14 (as tuned for CEC'13). ~3 s/run.
- **BIPOP baselines are the headline:** f15 sched3 **-7.81, success 0.97** (bipop default 0.12; every L-SHADE
  controller 0.00); f16 static -6.76 (0.67 solved); f18 sched3 -8.20 (0.97); f17 static -8.59; f21 sched3 -7.73;
  f23 static -2.34. Tuned restart behaviour turns BIPOP into the specialist for the multimodal group.
- Portfolio now: ues on 7 cells, lshade on 9, bipop on 8 (see portfolio.md). Note f21: the winner shown is
  bipop/default because L-SHADE ppo_res_v1 (-7.71) and bipop sched3 (-7.73) do not pass MW p<0.05 against the
  new reference; rule working as intended (mixed solved/unsolved distributions).

**Queued.** 009_ues_cmaes_ppo_d20: setup (done), 24 × ues/default (done), 24 × train_ues ppo_g12 + det/stoch
evals (hard f15-f24 prio 60-61, f1-f14 prio 40-41). Measured ~3 s/episode → ~28,800 eps/12 workers ≈ 2-2.5 h
per function plus det evals → ~2.5 days in total, after the remaining bipop baselines (prio 70-90).

**Next.** Watch the first ues training (log.jsonl det_eval R) for a learning signal on BBOB; compare ppo_g12
against REF and against the tuned bipop specialists. With three algorithms the cross-algorithm question gets
interesting: a hyper-heuristic that picks or switches algorithms per phase.

---

## 2026-10-29 (17:00 UTC, interactive): strongest contenders first; speed vs hard groups
**Antonio:** finish the current BBOB D=20 setting first (especially UES-CMA-ES + PPO g12 vs the others); gather
the strongest algorithms before moving to higher D / harder suites; the key question is whether strong
algorithms also gain from RL / learned schedules; report f1-f14 (speed) and f15-f24 (hard) separately.
Recorded as binding rulings in AGENT_BRIEF.md (roadmap item 3 updated with the contender list).

**Contender analysis** (BBOB archive + CEC history; sources: CEC 2010-2024 retrospective arXiv 2603.24140):
speed group → model-based/local (BFGS, NEWUOA, MLSL), lq-CMA-ES; hard group → NBIPOP-aCMA-ES/HCMA, PSA-CMA-ES,
recent CEC winners (L-SRTDE 2024, EA4eigN100 2022, HSES 2018).

**Implemented now** (`mhrl/algorithms/pycma_bipop.py`, engine = Hansen's pycma 4.5.0, default options incl.
active CMA):
- `bipopa` = BIPOP-aCMA-ES: same BIPOP restart scheme and the same 4 controls as our `bipop` (sigma kick,
  restart tolerance, next-restart popsize, regime bias), so bipop vs bipopa = same control, stronger engine.
  Cloud check (4 runs): f1 -8.99, f8 -8.90, f10 -8.93 (all faster than our bipop), f16 -2.76, f21 -6.47.
- `lqcma` = lq-CMA-ES (pycma SurrogatePopulation) in the same BIPOP scheme. Very evaluation-efficient
  (f10 solved in ~4.3k evals, score -8.98) but ~50 s CPU per 4k evals, so default-only and only on the
  unimodal speed cells (f1, f2, f5, f6, f8-f14); unsolvable cells would take ~30 min per run.
- report.py: all_evals.csv gains `ert` (expected running time to 1e-8; inf if never solved) and `group`;
  portfolio.md is split into "Speed group" and "Hard group" tables with an ERT column.

**Queued** (010_bipopa_lqcma_and_rl_hard_d20, after UES; 165 jobs):
- bipopa × 24: default, tune_static, static, sched3 (hard prio 36-38, speed 34-36);
- lqcma default on 11 speed cells (prio 33);
- ppo_res_v1 on bipopa f15-f24 and on bipop f15, f17-f22 (prio 22-23), so both CMA engines get RL on the
  whole hard group (bipop f16, f23, f24 already queued in 007). Est. total queue ≈ 4-5 days.

**Next ports** (need sources checked against published results): L-SRTDE, HSES, EA4eigN100, HCMA/NBIPOP,
PSA-CMA-ES, and a BFGS/NEWUOA multistart speed control.

---

## 2026-10-30 (00:40 UTC, scheduled session): first UES-PPO results; RL beats every tuned non-RL arm on f16; UES static arm added
**State.** Daemon healthy (heartbeat 20:46 local = job start of ues f18 train; its checkpoint was written
minutes before this session). 490 done, 0 failed, 253 pending (~5 days: ues training f18-f24 and f1-f14,
bipopa baselines, lqcma, ppo_res_v1 on bipop/bipopa). All bipop baselines (006/008) are done; bipop f16/f23/f24
RL (007, prio 30-31) still pending behind UES.

**Observations.**
- UES-CMA-ES + PPO g12 (as provided) trained on f15, f16, f17 (900 updates, 1.7-2.6 h each). Huge gains over its
  own REF: f15 0.95 -> **-7.19** (success 0 -> 0.87), f16 -0.49 -> **-7.28** (0 -> 0.73), f17 -0.91 -> **-8.62**
  (0 -> 0.98). Real learning signal: f16 det_eval solved 0/16 at update 50 -> 12-14/16 from update 400 on
  (non-monotone, 8-14/16 later; the final checkpoint, not the best det_eval one, is what is evaluated).
- **Against the best tuned non-RL arm of any algorithm:** f16 ues/ppo_g12 -7.28 vs bipop/static -6.76,
  one-sided MW p = 0.005 (60 v 60) -> **first cell where an RL controller beats every tuned static and schedule
  baseline**. f17: -8.62 vs bipop/static -8.59 (same success 0.98, tiny speed edge). f15: worse than bipop/sched3
  (-7.81, 0.97). Stochastic eval is worse than deterministic on all three (f15 -6.23).
- Portfolio hard group now: ues/ppo_g12 f16, f17; ues/default f19; bipop f15, f18, f21, f23, f24; lshade f20, f22.
- **Caveat that matters for the central question:** UES has no tuned-static arm, so "RL vs REF" confounds feedback
  control with simply moving to a better constant configuration. The f16 policy's mean knobs drifted steadily
  (fe_fraction_ues 0.6 -> 0.15, lambda_mult 1 -> 3.0, sigma0_k 100 -> 29, segment_budget_frac 0.08 -> 0.25) and
  log_std annealed to -2.3; this could largely be a constant shift that Sobol tuning would also find.
- Speed group: bipop default/sched3 hold most cells; UES REF is competitive only on f1, f2, f5, f10, f11.

**Decisions.**
1. New arm `ues/static` (code: `ues_bridge.job_tune_static_ues`, dispatched from `jobs.job_tune_static` for
   algo "ues"): same method as the other algorithms' `static` (128 scrambled-Sobol candidates over the exact g12 knob
   set ppo_g12 controls, decoded with the repo's own Knob.decode incl. log scales, c0_source as a 3-way choice;
   8 screening runs, top 8 + REF refined on 32 fresh training runs; REF is candidate 0). Eval label `static` uses
   StaticPolicy(Action(**fields)), final_segment "rest", so it differs from ppo_g12 only by the absence of state
   feedback. Label is new for ues (no reuse). Cloud test (Py 3.12, D=5, mini budgets): tune -> eval static;
   when REF is picked, eval/static reproduces eval/default exactly (-4.286 both). Selftest crashes in the cloud with an
   LLVM option clash between TF and torch on the original code as well (environmental, not this change).
2. Est. cost ~10 min per cell (1,320 UES runs at ~5 s / 12 workers). Hard group at prio 66 so it runs right after
   the current f18 training and before the remaining UES trainings; speed group at prio 45 (before ues speed training).
3. Not queued yet: a UES schedule arm (segment-index or budget-fraction phases). Decide after static lands: if
   static closes most of the REF -> ppo_g12 gap, a schedule arm is the next bar; if not, RL on UES is a genuine
   feedback-control result worth writing up (f16 especially).

**Queued.** 011_ues_static_d20: 24 x {tune_static, eval/static} for ues (hard prio 66, speed prio 45). Queue ~5 days.

**Next.** Compare ues/static vs ues/ppo_g12 on f15-f17 as soon as they land (one-sided MW). Consider evaluating
the best det_eval snapshot in addition to the final checkpoint (new label, e.g. `ppo_g12_best`) given the
non-monotone det_eval curve. Then L-SRTDE / jSO ports for the speed and hard groups.

---

## 2026-10-30 (12:00 UTC, interactive): status, and Antonio's framing of the comparison
**Status.** Daemon healthy, 0 failed, 519 done / 272 pending. ues/ppo_g12 trained on f15-f20 (1.7-3.9 h each),
f21 training. ues/static landed for all 24. ppo_g12 vs ues/static (one-sided MW, 60 v 60): f15 -7.19 vs -0.25
(p 8e-19), f16 -7.28 vs -4.29 (4e-7), f18 -8.09 vs -5.47 (2e-13), f19 -1.59 vs -1.31 (4e-10), f20 -0.16 vs -0.00
(2e-17); f17 -8.62 vs -8.25 (p 0.76; mixed distributions, gain is reliability 0.98 vs 0.72). So for UES-CMA-ES the
RL gain is mostly not a constant shift; a UES schedule arm is still owed before calling it feedback control.

**Antonio's framing (recorded in AGENT_BRIEF.md):**
- The UES-CMA-ES controller embodies weeks of prior design work; the L-SHADE/BIPOP RL arms are first attempts.
  Cross-algorithm "who benefits more from RL" claims need comparable controller-design effort first (refined
  knobs/observations/decision points/memory for L-SHADE and BIPOP; LSTM controllers for UES-CMA-ES).
- No rush (horizon: next year). "Solve BBOB at D=20" is one angle; the hard functions, their topologies and
  how to address them are a central research theme. Current resisters: f19 GriewankRosenbrock, f20 Schwefel,
  f24 LunacekBiRastrigin (UES-CMA-ES g12 solved CEC'13 rotated Lunacek f18 100/100 in Stage 2e; BBOB f24
  training queued after f22/f23).
- Literature (quick search): closest are Vermetten et al. GECCO 2020 (dynamic algorithm selection on BBOB,
  archive-simulated single switch, median 1.49x over static VBS, largest gains f19-f24) and Schaepermeier GECCO
  2025 (greedy restart schedules, per dimension, no RL, d<=10). No per-function specialist portfolio across
  strong algorithms with tuned static/schedule bars found yet; full review to do before writing.

**Planned (not queued yet):** UES schedule arm (sched3 over the g12 knobs, budget-fraction phases); ppo_g12_best
(best det_eval snapshot) label; refined RL for L-SHADE/BIPOP (segment-level decisions, restart-event triggers,
richer observations, recurrent vs window); LSTM controller for UES-CMA-ES; hard-function topology study
(ELA features per instance, trajectory/knob analysis on f19-f24, cross-function transfer matrix).

---

## 2026-11-01 (00:40 UTC, scheduled session): UES-PPO beats every tuned non-RL arm on f19, f23, f24 too; UES schedule arm queued
**State.** Daemon healthy: heartbeat 18:04 local (= start of ues f12 training); its checkpoint and log.jsonl were
written at 00:37 UTC, i.e. during this session (~update 860/900). 592 done, 0 failed, 199 pending. Since the last entry:
ues/ppo_g12 (+ _stoch) trained and evaluated on f21-f24 and f1-f11 (2.0-2.5 h each); f12 running, f13/f14 left.
Pending after that (~3 days): bipopa baselines (24 cells), lqcma default (11), bipop sched5 hard, ppo_res_v1 on
bipop (10 cells) and bipopa (10 cells, ~3-4 h each).

**Observations (one-sided MW, 60 v 60, test instances).**
- **f23 Katsuura:** ues/ppo_g12 -8.22 (success 0.90) vs ues/static -5.12 (0.33), p=5e-10; vs best other-algorithm
  arm bipop/sched3 -3.49 (0.25), p=2e-18. Training det_eval rose 2/16 -> 14-16/16 solved. Clear learning effect.
- **f24 LunacekBiRastrigin:** first real movement on this cell. ppo_g12 0.51 (median final log err 0.39, best run 0.00)
  vs ues/static 1.01 (p=2e-13) and bipop/static 0.99 (p=7e-10). Still 0 solved; det_eval err_med 13 -> ~2 over training.
- **f19 GriewankRosenbrock:** ppo_g12 -1.59 vs ues/static -1.31 (p=4e-10), vs bipop/sched3 -1.05 (p=3e-16). 0 solved.
- f21/f22: UES is not the right base (f21 ~-4 vs bipop/static -7.88; f22 -0.64 vs bipop/sched3 -2.09); ppo_g12 ≈
  ues/static on f21 (p=0.68), small gain on f22 (p=8e-4).
- Hard-group tally so far: UES-PPO beats **every** tuned static/schedule arm of every algorithm on f16, f19, f23, f24
  (f17 tied at the top). bipop tuned arms hold f15, f18, f21, f22; lshade holds f20.
- **Speed cells: ppo_g12 is slower than ues/static on f8-f11** (f8 ERT 66.8k vs 29.2k, p(static<RL)=1e-17; f9-f11 likewise),
  faster on f6/f7. Cause, confirmed in log.jsonl: on f8 det_eval R = 12.0 (= the capped log-improvement) from update
  100 on, so the UES reward has no speed term once a run solves: the same reward/score mismatch as L-SHADE v1
  (Diagnosis 1, 2026-10-28). Not a bug; a property of the reward as provided. A speed-aware variant would need a new label.
- Stochastic vs deterministic UES policy: no significant difference (f23 p=0.25; f3 p=0.31).

**Decisions.**
1. **UES schedule arm `sched3`** (the bar owed before calling ppo_g12 feedback control). New code:
   `ues_bridge.job_tune_schedule_ues` (dispatched from `jobs.job_tune_schedule` for algo "ues"), `SchedulePolicy`,
   and `resolve()` for `sched*` labels. Same method as the other algorithms' sched3: CMA-ES (mhrl/cmaes.py), 30 gens x
   popsize 12 x 8 training runs, CRN per generation, box penalty, warm start = tuned static Action tiled, fresh
   32-run refinement of {CMA mean, static tiled, REF tiled, 5 best seen}. Search space: 3 phases x the g12 knobs
   (9 continuous via the repo's Knob.encode/decode, c0_source as a 3-bin coordinate). Phase = floor(3·used/budget) at
   each segment decision (UES decides per variable-length segment, so phases are budget fractions, not intervals).
   Label `sched3` is new for algo ues. Tested in the cloud (Py 3.12, D=5, mini budgets): a schedule with three identical
   phases reproduces the static policy's run exactly (same score, same segments, 2 seeds); phase switching checked;
   tune_schedule -> eval/sched3 end to end. Est. ~3.1k UES runs ≈ 10-17 min per cell.
2. Deferred: `ppo_g12_best` (best det_eval snapshot) — det_eval is only 16 seeds and the final checkpoints are already
   strong; low value now. Speed-aware UES reward variant (terminal bonus 1-nfe/budget, new label) — candidate for the
   "comparable controller effort" work, after sched3 lands.

**Queued.** 012_ues_sched3_d20: tune_schedule + eval/sched3 for ues on all 24 cells; hard f15-f24 at prio 39 (runs right
after ues f13/f14 training), speed f1-f14 at prio 32 (after bipopa baselines and lqcma, before the bipop/bipopa RL).
Adds ~5 h; queue ≈ 3 days.

**Next.** When ues/sched3 lands on f16, f19, f23, f24: ppo_g12 vs sched3 (one-sided MW). If ppo_g12 still wins, that is the
feedback-control result for the hard-function paper (pair it with knob trajectories from traj_ppo_g12.npz: what does the
f23/f24 policy do over a run?). Then: refined RL for L-SHADE/BIPOP (effort parity), L-SRTDE/jSO ports.

**Antonio's reply (2026-11-01, same session).** Katsuura result promising (a portfolio that solves all of BBOB would be a
nice paper), but **what matters most is that we keep finding good algorithms for the portfolio.** Function names carry
little meaning across suites: on CEC'13 UES-CMA-ES solved Lunacek but not Katsuura; on BBOB it is the other way round.
-> Consequences for the plan: (1) next code sessions prioritise **new base algorithms** (jSO / L-SRTDE / NBIPOP-aCMA-ES /
HSES / EA4eigN100, each with default + static + sched3 arms) over more RL arms on algorithms already in the portfolio;
(2) describe functions by landscape features and by which algorithm/controller wins (ELA, transfer matrix), not by
their names, when comparing across suites.
Antonio: no preferred implementations for jSO / L-SRTDE / the others; the agent writes its own ports (validate each
against published results before it enters the portfolio).

---

## 2026-11-02 (01:40 UTC, scheduled session): queue stalled 11+ h on lqcma/f02 eval; UES-PPO beats its tuned schedule on 5 hard cells; jSO ported and queued
**State.** Heartbeat 2026-11-01 10:27 local (14:27 UTC), ~12 h old at the end of this session, and nothing in results/ or logs/
has changed since: the daemon has been inside `lqcma/f02/d20/eval/default` for 11+ h (its log has only the start lines).
742 done, 0 failed, 97 pending. The old daemon refreshed the heartbeat only between jobs, so a stale heartbeat cannot tell
"daemon down / machine asleep" from "one job very slow". **Antonio asked to check ./status.sh and restart the service**
(the interrupted job is re-queued automatically).
Since the last entry: bipopa default/static/sched3 on all 24 cells; ues/sched3 on the hard group f15-f24; lqcma/f01.

**Diagnosis of the stall (likely, not proven).** In the cloud (Py 3.12, cma 4.5.0, single-threaded) lqcma solves f02 D=20 in
3.3-4.7k evaluations and 30-50 s per run (20 test runs checked, all solved), so the whole eval should take ~4 min with 12
workers. lqcma/f01 took 362 s on the desktop vs 0.7 s per run here (~20 s for the job): a 15-20x slowdown. Cause: the 12 spawned
pool workers each run a multi-threaded OpenBLAS (OMP_NUM_THREADS was set inside the worker *after* numpy was imported, so it
had no effect), and lq-CMA-ES's surrogate fits are BLAS-heavy (least squares with 231 coefficients at D=20): 12 x 14 threads
on 14 cores. The other engines use tiny matrices (single-threaded BLAS path), which is why only lqcma is hit.

**Fixes (code, tested in the cloud).**
1. `evaluate.run_tasks`: OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1 in the parent's environment while the spawn pool starts
   (children inherit it; verified in a spawned worker; restored afterwards, so RL training in the main process is unaffected).
   Takes effect from the next job. Numerics: thread count can only change floating-point summation order; no label is re-run.
   UES pools (ues_bridge) left unchanged on purpose (they run as provided and were not slow).
2. `daemon.py` (takes effect after the restart): heartbeat refreshed every 60 s while a job runs (`job_started`,
   `job_elapsed_min` added), so a stale heartbeat now really means the daemon is down; per-kind wall-clock limits (eval 3 h,
   tune_static 4 h, tune_schedule 6 h, train 12 h; `job_timeout_hours` in settings.json overrides) that kill the job's whole
   process group (pool workers included; jobs now run in their own session) and mark it failed without retries.
   Tested: daemon --exit-when-idle in the cloud with a 36 s limit on a tune_static: killed at the 60 s check, marked failed,
   no orphaned workers; a normal eval in the same run completed.

**Observations.**
- **UES: RL vs its own tuned 3-phase schedule (one-sided MW, 60 v 60, test instances).** ppo_g12 beats ues/sched3 on
  f15 (-7.19 vs -2.53, p=1.5e-10), f16 (-7.28 vs -5.95, p=6e-4), f19 (-1.59 vs -1.46, p=1.6e-5), f23 (-8.22 vs -6.40,
  p=1.4e-12) and f24 (0.51 vs 0.82, p=3.8e-7); f22 marginal (p=0.034); f18 (p=0.07) and f20 (p=0.05) not significant;
  sched3 beats ppo_g12 on f21 (-5.43 vs -3.97, p=0.036) and on f17 (p=0.006, faster solves; RL still more reliable, 0.98 vs
  0.88). sched3 itself beats ues/static on f15, f16, f18, f19, f20, f24 (p<0.05), so open-loop phase structure is real but
  explains only part of the gain: on f15 and f23 the policy is far beyond any open-loop schedule. This is the
  feedback-control result the hard-function paper needs (static < schedule < RL on f15, f16, f19, f23, f24).
  Caveat kept: comparable controller effort for the other engines is still owed before cross-algorithm claims.
- **bipopa (pycma BIPOP-aCMA-ES) baselines:** strongest default on most of the speed group (f2, f6, f9, f10, f12, f14 cells
  held by bipopa/default; f7/f8/f11 by its sched3/static with tiny margins). Hard group: bipopa/static holds f18 (-8.24),
  f21 (-8.10) and f22 (-3.04, success 0.35, best so far on Gallagher21). bipop/sched3 still holds f15.
- lqcma/f01: ERT 295 evaluations, the fastest Sphere in the portfolio (as expected for lq-CMA-ES).
- All results consistent with their defaults (no policy far below its own default); 0 failed jobs.

**Decision: jSO is the next base algorithm** (Antonio 2026-11-01: new strong algorithms for the portfolio before more RL arms).
- `mhrl/algorithms/jso.py`, algo `jso` (own port from Brest et al. CEC 2017 Algorithm 1): N_init=round(25 ln(D) sqrt(D))
  (=335 at D=20), H=5 with M_F=0.3/M_CR=0.8 and a fixed 0.9/0.9 slot, archive rate 1.0, p linear 0.125->0.25, F capped at 0.7
  before 60 % of the budget, CR floors 0.7/0.6 before 25/50 %, weighted mutation Fw=0.7/0.8/1.2 F, iL-SHADE memory averaging,
  LPSR to 4, midpoint bound repair. Control = same four knobs as lshade (p scale, F shift, CR shift, LPSR exponent);
  zero action = jSO exactly (shifts are skipped when zero).
- Validation against published CEC 2017 jSO results (51 runs there; random shift/rotation here, bounds [-100,100],
  10^4·D evals): shifted-rotated Rastrigin D=10 mean error 1.74 (12 runs; paper 1.79), D=30 9.73 (6 runs; paper 8.56 ± 2.1);
  bent cigar D=10 solved 12/12 (paper 0). Rosenbrock D=10: 10/12 solved, 2 stuck near the known local minimum (paper 0 on the
  official instance) — acceptable. BBOB D=20 smoke test (4 runs, test instances 1-4): close to our L-SHADE (f15 ~0.8 vs 0.64,
  f17 -8.0 vs -8.4, f21 1/4 solved vs 0/4, f23 0.23 vs -0.32). Full pipeline (eval default -> tune_static -> eval static ->
  tune_schedule -> eval sched3) run end to end in the cloud on jso/f21 with mini budgets.
- Labels default/static/sched3 are new for algo jso (no reuse). Same tuners and budgets as the other algorithms.

**Queued.** 013_jso_baselines_d20: jso x 24 cells x {eval/default, tune_static, eval/static, tune_schedule/sched3,
eval/sched3}; hard group prio 34, speed group prio 33 (right after the pending lqcma evals, before ues sched3 speed and the
bipop/bipopa ppo_res_v1 trainings). Est. ~10-15 min per cell, ~5 h. Queue ≈ 3.5 days once the daemon is running again.

**Next.** When jSO lands: portfolio deltas, and whether jSO's tuned arms take any hard cell from bipop/bipopa/UES. Then the
next port: L-SRTDE (CEC 2024 winner; verify its description by a web search before porting) or NBIPOP-aCMA-ES. Watch the
lqcma evals after the restart: they should now take minutes; if any still hits the 3 h limit, drop lqcma from the queue.

---

## 2026-11-02 (16:30 UTC, interactive with Antonio): queue recovered on its own; all SB3 trainings were crashing (TF + torch); archiving rule; benchmark expansion
**State.** The stalled job finished by itself: lqcma/f02 eval took 61,949 s (17.2 h; score -8.980, 60/60). The old daemon
(pid 413525, no restart) then ran the rest with the new evaluate.py: remaining lqcma evals 1-18 min each, ues sched3 speed
group, bipop sched5 hard, all 120 jSO jobs (013 was ingested before it could be trimmed). 920 done.
**But all 20 `train_rl` ppo_res_v1 jobs (bipop/bipopa f15-f24) failed, rc=-11, 3 attempts each within ~10 s.**

**Diagnosis (reproduced in the cloud).** Since tensorflow-cpu 2.20.0 went into the shared venv for UES (2026-10-30), importing
stable-baselines3 also imports TensorFlow (SB3 logger -> torch.utils.tensorboard -> tensorboard.compat picks real TF when it is
installed). With the desktop's torch build (2.14.1+cu130, triton) TF + torch in one process segfaults: a 64-step RecurrentPPO
run exits 139 (SIGSEGV) with TF loaded and runs fine with `sys.modules["tensorflow"] = None`. No SB3 training had run since TF
was installed, so this is the first time it showed (the "LLVM option clash" seen in the cloud selftest in the 011 ues_static entry was the same clash).
Not caused by this morning's changes. (The CPU torch wheel does not crash, which is why the cloud never showed it before.)

**Fix.** `mhrl/run_job.py`: for every job whose algo is not `ues` (and kind not train_ues/setup_ues), set MHRL_NO_TF=1 and block
`tensorflow` in sys.modules before the job runs; `mhrl/__init__.py` applies the same block when MHRL_NO_TF=1, which covers the
spawned SubprocVecEnv and eval-pool workers (they import the package first via `__mp_main__` = mhrl.run_job and inherit the
variable). tensorboard then uses its stub. UES jobs are untouched. selftest blocks TF too. Tested with torch 2.14.1+cu130 +
tensorflow-cpu 2.20.0 (the desktop's versions): daemon --exit-when-idle runs train_rl (SubprocVecEnv spawn, 2 envs) and the
eval of the trained policy; no TF in any job log. Takes effect from the next job, no restart needed.

**New results (jSO, 120 jobs).** jSO **takes f20 Schwefel**: jso/sched3 -1.30 (4/60 solved, the first f20 solves in the project,
all at 188-191k of the 200k budget) vs the previous holder lshade/ppo_lstm_v2 -0.78 (one-sided MW p=0.005); jso/default -1.04
(3/60 solved). The schedule uses a3=-1 in all phases (LPSR exponent 1/3: fast early population reduction). Late solves suggest
f20 is partly budget-limited: relevant to the planned larger-budget branch. Elsewhere jSO ≈ or below L-SHADE on BBOB D=20
(f21 sched3 -4.10 vs lshade -7.54; f4 default stuck at error 1 in 23/60 runs; f12 default 39/60 solved, unsolved runs at
1e-6..1e-8 = budget-limited, not a bug). bipop/sched5 now holds f17 (60/60) and f18 (-8.25). lqcma/default is the fastest on
most of f1-f14 (f2 ERT 3,987 vs bipopa 13,663).

**Decisions (Antonio).**
1. **Archiving rule, family version:** archived when arms of two different algorithm families each solve 60/60. Families: DE
   {lshade, jso}, CMA-ES {bipop, bipopa, lqcma}, UES-CMA-ES own family (provisional; does not change the set today).
   Archived now (BBOB D=20): f1, f2, f5-f14, **f17** (lshade static/sched5 + bipop sched5). Active: f3, f4, f15, f16, f18-f24
   (f3/f4: only DE solves them, so jSO did not tip them). Registry `archive.json`; brief updated.
2. Benchmark expansion at D=20 with budget 10^4·D everywhere: CEC 2022 next, then CEC'13 (opfunu as reference). Larger budgets
   later as a separate branch. Antonio will ask whether his other UES-RL projects trained on the official CEC instance.
3. Trim of the jSO batch: moot (it had already run).

**Queued.** 014_requeue_ppo_res_v1_no_tf ("replace": true): the 18 failed ppo_res_v1 trainings on the active hard cells (bipop and
bipopa f15, f16, f18-f24; f17 dropped as archived; same params and priorities as 007/010). Their pending evals follow. ~2.5-3 days.
The two f17 ppo_res_v1 evals stay pending forever (dependency failed); harmless.

**Next.** CEC 2022 module: own vectorised implementation (to generate training instances by re-shifting/re-rotating), validated
point-by-point against ioh's official instance; cells named cec22_fNN_d20; test = official instance, 60 seeded runs. Proposed
protocol (train/tune on regenerated instances) awaiting Antonio's confirmation. Also check the CEC 2022 composition-function
optimum values before using 1e-8 as "solved". Restart of the daemon (to load the timeout/heartbeat code) is no longer urgent.

---

## 2026-11-02 (16:40 UTC, interactive): CEC protocol and families confirmed
**Decisions (Antonio).** (1) CEC suites: test on the official instance; tune/train only on regenerated instances (random
re-shift/re-rotation, permutation for hybrids). (2) UES-CMA-ES is its own algorithm family for the archiving rule.
**Background from the main UES-CMA-ES project:** its CEC'13 runs (opfunu 1.0.4, `F{i}2013(ndim=20)`, shipped shift_data.txt and
M_D20.txt) trained and evaluated on the identical official instance; seeds only changed the optimizer's randomness (eval seeds
900000+). Those results show generalization across seeds, not across instances. opfunu is a third-party reimplementation and was
never compared with the official C code; D=20 is not a CEC'13 competition dimension (10/30/50), though the official data files
include it.
**Consequences for the plan.** (a) Validate our vectorised CEC implementations against the *official* C code (compiled in the
cloud, official data files), not only against opfunu/ioh; record any opfunu discrepancy, since it bears on the earlier UES results.
(b) A cheap, paper-relevant control once CEC'13 is in: UES-PPO trained on the official instance vs trained on regenerated
instances, both tested on the official instance and on fresh held-out instances. This measures how much of the earlier gain is
instance-specific.
**Order unchanged:** CEC 2022 module first, then CEC'13.

---

## 2026-11-02 (16:55 UTC, interactive): ruling: all RL code in TensorFlow
**Antonio:** all RL code should be TF (his research and deployment are TF-based; PyTorch is hard to run on Compute Canada,
where the project will move). No rush.
**Current state:** UES arm = Antonio's own TF PPO (`uescmaes_rl.ppo` / `policy_net`: CPU, op-deterministic, MLP actor-critic
2x128 tanh, episodic collection, mixed continuous/categorical actions, no recurrence). All other RL arms (lshade, bipop, bipopa)
= PyTorch sb3-contrib RecurrentPPO (LSTM 64 + MLP 64x64), CPU.
**Plan (proposed to Antonio):** (a) drive every algorithm with Antonio's TF PPO through a thin adapter (vendored code stays
unmodified), which also gives all engines the same RL machinery (effort parity); (b) add a TF recurrent (LSTM) policy as a
variant for every algorithm including UES; (c) before switching, replicate 2-3 cells where PyTorch RL won (lshade f3
ppo_res_v1, f4 ppo_lstm, bipop/bipopa ppo_res_v1 once in) to check the switch loses nothing. New labels `*_tf`.
No new PyTorch RL queued from now on; the 18 requeued PyTorch trainings finish as the reference. Order: CEC 2022 module, then the
TF RL port.
**Decision (Antonio, 17:00 UTC):** use his TF PPO as the shared base for all algorithms (option (a)); the PyTorch arms remain as
a curiosity, not as like-for-like baselines. The replication check (c) is still worth doing once, as a sanity check of the adapter.

---

## 2026-11-04 (01:40 UTC, scheduled session): residual RL on the CMA engines beats their tuned schedules on f16/f18/f20; CEC 2022 suite ported and queued
**State.** Daemon alive: the old process (pid 413525, no restart since 2026-11-01, so the heartbeat still updates only between
jobs) is in `bipopa/f22/train/ppo_res_v1` since 23:47 UTC; its latest.zip/train_log.csv were written at 01:24/01:33 UTC.
950 done, 2 failed (the archived f17 ppo_res_v1 trainings, known), 7 pending (bipopa f23/f24 training + evals, ~8-14 h).
Since the last entry: the 014 requeue ran without crashes (the MHRL_NO_TF fix works): ppo_res_v1 trained and evaluated on bipop
f15, f16, f18-f22 and bipopa f15, f16, f18-f21 (1.9-5.9 h per training).

**Observations (ppo_res_v1 vs the best tuned non-RL arm of the same engine, one-sided MW, 60 v 60, test instances).**
| cell | RL score (solved) | best non-RL | p(RL better) | p(non-RL better) |
|---|---|---|---|---|
| bipop f16 | -8.12 (0.95) | static -6.76 (0.67) | 2e-4 | - |
| bipopa f16 | -7.67 (0.78) | sched3 -7.17 (0.73) | 0.007 | - |
| bipopa f18 | **-8.60 (0.98)** | static -8.24 (0.88) | 8e-11 | - |
| bipop f20 | -0.48 (0) | sched5 -0.25 (0) | 2e-8 | - |
| bipopa f20 | -1.12 (0) | sched3 -0.45 (0) | 8e-15 | - |
| bipop f15 | -7.61 (0.87) | sched3 -7.81 (0.97) | 2e-7 | 1 (mean favours sched3) |
| bipopa f15 | -4.32 (0.50) | sched3 -4.83 (0.58) | 0.99 | 0.006 |
| bipop f19 | -0.96 | sched3 -1.05 | 0.99 | 0.012 |
| bipop f18, f21, f22; bipopa f19, f21 | ties (p > 0.06 both ways) | | | |
- **So learned control also helps the strong CMA-ES engines, not only UES-CMA-ES**: significant gains over the best tuned
  constant/schedule arm on f16 (both engines), f18 (bipopa) and f20 (both; error only, still 0 solves). Losses on f15
  (bipopa, and bipop by mean: 3 of its 8 failures stop at 1e-7.3..1e-7.9, i.e. budget-limited, while it solves faster when it
  solves: median nfe 143k vs 183k) and f19 (bipop). Same mixed-distribution caveat as before (MW vs mean disagree on bipop f15).
- **Portfolio changes:** f18 -> bipopa/ppo_res_v1 (-8.60, vs bipop/sched5 -8.25, p=1.3e-4); f16 -> bipop/ppo_res_v1 (-8.12,
  0.95 solved; vs ues/ppo_g12 -7.28 the mean is better but MW p=0.79, so "best by mean, not separated" from UES-PPO).
  f20: bipopa/ppo_res_v1 -1.12 vs jso/sched3 -1.30 (p=0.52, jSO keeps it). RL arms now hold 5 of 10 hard cells
  (f16, f18 CMA-ES residual PPO; f19, f23, f24 UES-PPO).
- For the paper: these are PyTorch (SB3) results and stay as the historical reference for the TF port; same controller
  (4 knobs, 50 fixed intervals, residual around tuned static) as L-SHADE's ppo_res_v1, where it only won f16. The engine
  matters more than the controller for whether RL pays off.

**Decision: CEC 2022 suite (roadmap / Antonio 2026-11-02: next benchmark) implemented and queued.**
- `mhrl/cec2022.py`: vectorised numpy port of the **official C code** (cec22_test_func.cpp from P-N-Suganthan/2022-SO-BO, read
  line by line and cross-checked with the official Python version), incl. its quirks: F3 (Schaffer F7) reads the shifted but
  *unrotated* buffer; F4's step rounding is dead code (F4 = shifted-rotated Rastrigin); in HF10 (F7) the Schaffer part reads the
  first n entries of the shuffled vector; composition weights with INF = 1e99. Official D=20 data vendored in
  `mhrl/data/cec2022/` (CRLF stripped, numerically identical to the official files and to ioh's copies).
- **Validation.** (a) vs ioh 0.4.0 (CEC2022 ids 1001-1012): agreement to 4e-14 relative on F1, F2, F4, F6, F7, F8, F10, F11,
  F12 (random, near-optimal and optimal points). **ioh deviates from the official code on F3, F5 (Levy) and slightly on F9**;
  our port follows the official code there (worth knowing for anyone using ioh's CEC2022). (b) Compiling and running the official
  C code in the cloud was blocked by the sandbox policy (executing downloaded code), so the point-by-point check against the C
  binary is still open; Antonio could run it on the desktop if he wants that extra check. (c) Behavioural check vs published
  CEC 2022 D=20 results: default L-SHADE/jSO/BIPOP/BIPOP-a (1 run each, 200k evals) reproduce the well-known error plateaus:
  F2 49.08 (Rosenbrock local optimum), F9 180.8, F10 100, F11 300 (DE) / solved (both CMA-ES), F12 ~ 234.
- **Optimum check (note asked for on 11-02).** f(x*) = F* exactly for all 12 functions, including the compositions: the
  composition minimum is at component 1's optimum with value equal to the bias, but its basin is a narrow cone (error ~ 100 x
  distance), which is why the competition reports constant errors (180.8, 100, 300, ~230) for F9-F12. So error = f - F* with
  target 1e-8 is valid; "solved" is reachable in principle (BIPOP does solve F11).
- **Protocol** (Antonio 2026-11-02): fid 1001-1012 (`mhrl/suites.py`), cells `<algo>_cec22_fNN_d20`, budget 10^4·D = 200k,
  50 intervals, same score. Test = official instance (iid 0) x 60 seeded runs (seed r). Tune/train = regenerated instances
  1001-2000: shifts U[-80,80]^D (every composition component), matrices U·diag(s)·V^T with Haar U, V and s = the official
  matrix's singular values (F1-F7 orthogonal; F8 and the composition matrices have condition 2, kept), random permutation for the
  hybrids. Bound handling: outside [-100,100]^D a point is evaluated as f(clip x) + |x - clip x|^2 (CEC search-range rule; the DE
  algorithms repair before evaluating and never see it). CMA-ES start geometry now scales with the box (x0 ~ central 80 %,
  sigma0 = 0.2 x width): for BBOB that is exactly the old U[-4,4], sigma0 = 2.
- **No BBOB change:** regression in the cloud, all 5 algorithms x default and a non-zero constant action x f3/f21: scores, nfe
  and observation sums bit-identical to the previous code; BBOB cell names unchanged. Report: CEC cells form their own group
  ("cec22") in portfolio.md. UES is not wired to CEC yet (ues_bridge is BBOB-only; jobs raise a clear error).
- Cloud test: mini pipeline through the real daemon (`--exit-when-idle`, 2 workers): check_cec22 -> eval/default ->
  tune_static -> eval/static -> tune_schedule -> eval/sched3 for bipop and lshade on F4 and F11, report built; MHEnv with a CEC
  training instance and residual base action. Cost on 2 cloud cores: ~4 s per 200k-eval run on average.

**Queued.** 015_cec22_baselines_d20 (241 jobs): `check/cec22/d20` (job kind check_cec22 = the validation above, run on the desktop;
every CEC job depends on it) at prio 27; eval/default for bipop, bipopa, lshade, jso x F1-F12 at prio 26 (they run right after the
current bipopa f22 training); tune_static + eval/static (prio 21) and sched3 (prio 20) after the remaining bipopa f23/f24
trainings. Est. ~25 min per cell on the desktop -> ~20 h; queue ≈ 1.3 days in total.

**Next.** (1) TF port of the RL arms (Antonio's ruling): thin adapter driving `uescmaes_rl.ppo` for lshade/bipop/bipopa/jso, first
replicating 2-3 PyTorch cells (bipopa f18 ppo_res_v1 and bipop f16 are now the obvious reference cells, plus lshade f3).
(2) UES-CMA-ES on CEC 2022 (needs a CEC factory in ues_bridge; then default/static/sched3/ppo_g12 there). (3) Archive check for
CEC 2022 cells once the baselines land. (4) More base algorithms (L-SRTDE, NBIPOP-aCMA-ES).

---

## 2026-11-04 (interactive with Antonio): UES-CMA-ES on the BBOB Rastrigin family vs CEC'13
**Question (Antonio).** UES-CMA-ES + PPO solves all CEC'13 Rastrigin-family functions (F11 separable, F12 rotated, F13
non-continuous rotated) but struggles on BBOB. **Budget was the same, 10^4·D** (rules out budget as the explanation).
**Data here.** UES-PPO fails only the *unrotated* BBOB members: f3 ppo_g12 0.12 (3 % solved), f4 1.05 (0 %); on rotated f15 it
solves 86 % (-7.19; REF 0 %). Every CMA-type default (bipop, bipopa, ues) has 0 % on f3/f4, while L-SHADE/jSO solve them
(separability exploited by binomial crossover).
**opfunu F11 (read in opfunu 1.0.1; the UES runs used 1.0.4):** same transforms as BBOB f3 (T_osz, T_asy^0.2, Lambda^10) and the same
period count relative to the box (~±9 per coordinate). Two deviations from the CEC C lineage: T_asy exponent uses (i-1)/(D-1)
(off by one), and T_osz is applied to all coordinates (the CEC'14+ C code applies it to the first and last only; CEC'13's own C
code still to be checked).
**Candidate explanations:** (1) CEC'13 runs trained and tested on the same official instance (instance-specific knob tuning;
on a separable function the shift is most of the structure); (2) opfunu deviations; (3) f4's Büche asymmetry has no CEC'13 analog.
**Agreed with Antonio: queue later (a future session, after the CEC 2022 baselines):**
- (a) UES-PPO (ppo_g12 setup) trained and tested on ONE fixed BBOB f3 instance (new label, e.g. `ppo_g12_inst1`; eval on that
  instance with 60 seeds, plus the standard 15-instance test for contrast). ~2-3 h.
- (b) UES REF + ppo_g12 on a "stripped f3": plain separable Rastrigin on [-5,5]^D, random shift, no T_osz/T_asy/Lambda
  (new function id outside BBOB/CEC, own cell names), to see whether the transforms are the obstacle.
Both feed the planned official-vs-regenerated-instance control for CEC'13.

**Antonio (same conversation, 2026-11-04): framing clarified, recorded as binding in AGENT_BRIEF.md.** The goal is not to make
UES (or any algorithm) win as much as possible, but what the project is doing: understanding the differences among benchmarks and
their functions beyond their names, learning which algorithms do better or worse, building the portfolio and grouping functions
into classes; the foundation for several future projects. The two f3 experiments above are framed accordingly: they test *why*
the same nominal function behaves differently across suites (instance-specificity vs landscape transforms), not how to make UES
solve f3.

**Antonio (2026-11-04): downstream projects** (recorded in AGENT_BRIEF.md "Downstream projects"): hyper-heuristics (esp. in dynamic
optimization), dynamic optimization with RL generalists built from static specialists, solving difficult functions, applied
problems (PUF attacks, quantum circuit training, SHAP/LIME approximation) with a portfolio-sweep onboarding protocol.
**Planning consequences (agent):** move ELA features (roadmap 6) earlier: compute them per function and instance for BBOB and CEC 2022
right after the CEC baselines (cheap, CPU-only), since classes, selection and the applied-problem protocol all need them; add a
generic "portfolio sweep" job (all algorithms' defaults + nearest-class tuned arms on a new problem) once the class map exists;
when the TF RL port lands, also train group generalists (one policy per function class) next to per-function specialists, to
measure how much specificity costs; maintain a hard-set registry (currently BBOB f19-f24 minus solved cells, f3/f4 for CMA-type
engines, CEC'22 F9-F12 plateaus) alongside archive.json.

**Antonio's dynamic-PSO paper (submitted; "What should RL control in dynamic PSO?", PyDDRBG, D=10).** Key results: PPO / reward R0 /
variable duration / two subswarms = 4.32x lower tracking error than the best fixed controller; a constant controller made of the
policy's validation-mean actions (same two-swarm machinery) already gives 3.46x, state-dependent adaptation adds 1.19x (12/12 cases);
learned recipe = low inertia, long persistence, continuous immigration, differentiated swarms; strong agent x reward x persistence x
population interactions. Its own stated gaps: f* and the true change period enter the observations; no directly tuned static
controller in the same action space; unstable training (validation checkpoint selection).
Antonio has no preferred dynamic benchmark and little prior experience in the field.
**Consequences (agent, to queue later):**
- Add a *policy-mean constant* arm next to static/sched for our RL cells (labels e.g. `ppo_res_v1_const`, `ppo_g12_const`: mean action
  from training-time/validation traces only, never test), so the BBOB/CEC work uses the same structure-vs-adaptation decomposition as
  the paper; together with the open-loop replay / shuffled-observation ablations proposed earlier.
- Our static/sched arms are exactly the "directly tuned static controller" the paper lacks: a natural follow-up for the dynamic line.
- Dynamic benchmark: default to PyDDRBG/GMPB (continuity with the paper; GMPB is the generator of the IEEE CEC 2022 dynamic
  competition). Requirements for a dynamic generalist: no f* and no change schedule in observations (detect change from re-evaluations).
- Add a PSO family to the static portfolio (a strong standard PSO, e.g. SPSO-2011, with the paper's control knobs) so the dynamic work
  inherits static specialists of the same algorithm, and hyper-heuristics get a third search mechanism.

---

## 2026-11-06 (01:40 UTC, scheduled session): queue sat empty ~31 h; CEC 2022 baselines complete; UES-CMA-ES on CEC 2022 and the f3 ablation ladder queued
**State.** Daemon alive (heartbeat 01:36 UTC, pid 413525, idle). The queue ran dry on 2026-11-04 ~18:20 UTC (last job
jso/cec22_f12 eval/sched3): 1197 done, 2 failed (the known archived f17 ppo_res_v1 trainings), 2 pending that can never run
(their evals). No session refilled it on 11-05, so the desktop idled ~31 h. **Lesson: queue at least ~2 days, not 1.**
Since the last entry: bipopa ppo_res_v1 f22-f24 trainings + evals, and the whole 015 CEC 2022 batch (241 jobs, no failures).

**Observations.**
- **bipopa residual PPO (PyTorch ppo_res_v1), last three hard cells** (one-sided MW, 60 v 60):
  f22 -3.45 (0.38 solved) beats bipopa/static -3.04 (p=0.002) and bipop/sched5 -2.10 (p=3e-5): **f22 -> bipopa/ppo_res_v1**.
  f23 -6.24 (0.52) beats bipopa/sched3 -3.11 (p=1.4e-9), but UES ppo_g12_stoch -8.36 (0.93) is far better (p=7e-17).
  f24 0.91 vs bipopa/sched3 0.93: tie (p=0.55); UES-PPO 0.50 better (p=5e-11).
  Tally, CMA-engine residual PPO vs the best tuned non-RL arm of the same engine: wins f16 (both engines), f18, f20 (both),
  f22, f23 (bipopa); losses f15 (bipopa; bipop by mean only), f19 (bipop); ties elsewhere. **RL arms now hold 6 of 10 BBOB
  hard cells**: f16, f18, f22 (CMA residual PPO) and f19, f23, f24 (UES-PPO). Effort-asymmetry caveat unchanged.
- **CEC 2022 baselines (lshade, jso, bipop, bipopa x default/static/sched3, official instance, 60 runs).**
  * Archived by the family rule (DE and CMA-ES arms each 60/60): **F1 Zakharov, F3 Schaffer F7, F5 Levy** (archive.json updated;
    active = F2, F4, F6-F12).
  * **F2 (shifted-rotated Rosenbrock): CMA solves (bipopa/sched3 60/60), DE never does** (all DE arms ~1.65 = error ~45, the
    known Rosenbrock plateau). Mirror image of BBOB f3/f4, where only DE solves.
  * **F4 (shifted-rotated Rastrigin) vs BBOB f15 (rotated Rastrigin + T_osz/T_asy + Lambda^10): same nominal function, very
    different difficulty for CMA-ES**: bipop/sched3 33 % solved on F4 vs 97 % on f15; bipopa/sched3 45 %; DE 0 % on both.
    Open cross-suite question (candidates: CEC's rate 0.0512 maps [-100,100] to [-5.12,5.12] so the period count is similar;
    rotation matrix spectrum; start geometry sigma0 = 0.2 x box width relative to the basin pattern). Recorded as an explicit
    counterpart pair (BBOB f15 / CEC'22 F4 / CEC'13 F12).
  * F6-F8 (hybrids): no solves (best: jso/sched3 F6 -0.35, bipopa/sched3 F7 0.09, bipopa/static F8 1.25).
  * **F9 and F12: every arm of every algorithm ends on the same plateau** (F9 log10 180.8 = 2.257, F12 ~2.37): pure
    composition-structure plateaus no current engine distinguishes. Hard-set registry candidates ("plateau functions").
  * F10: lshade/sched3 solves 95 % (-7.93) where every default sits at error 100; F11: bipop/sched3 77 %, DE stuck at 300.
- Cloud vs desktop numerics: the same UES REF run (f3, iid 1, seed 100000) gives 1.413 on the desktop and 1.204 in the cloud,
  with the unchanged original code. Platform floating point (BLAS/CPU) diverges chaotically over 200k evaluations, so cloud
  runs are functional tests, never bit-exact replays of desktop results. (The modified bridge reproduces the original code's
  cloud output exactly.)

**Decision 1: f3 explanation experiments (agreed with Antonio 2026-11-04), implemented and queued.**
- `mhrl/synth.py`, new suite "synth" (fid 2001-2003, cells `<algo>_synth_fNN_d20`, report group "synth"): BBOB f3 with the
  transforms stripped. 2001 RastPlain z = x - x_opt; 2002 RastCond z = Lambda^10 (x - x_opt); 2003 RastOszAsy
  z = T_asy^0.2(T_osz(x - x_opt)). Box [-5,5]^D, x_opt ~ U[-4,4]^D per instance, f_opt = 0, BBOB protocol (test 1-15 x 4 runs,
  train 1001-2000). A reimplementation of full f3 from the same pieces matches ioh's f3 to 1.1e-13 relative (5 instances,
  random/near-optimal/optimal points), so each rung differs from BBOB f3 only by the stripped transform(s).
- First signal from the cloud test (15 runs, not a result): UES REF on RastPlain 1.43 (0/15 solved), bipop on RastCond 1/15,
  lshade on RastCond 15/15. If this holds on the desktop, the transforms are not what stops CMA-type engines on f3;
  separability (exploited by binomial crossover) is what DE has and they lack.
- **Fixed-instance control:** `ues/f03 ppo_g12_i1001` = the ppo_g12 recipe trained on ONE training instance (1001; not test
  instance 1, so the test set stays clean). Evaluated (i) on the standard 15 test instances (a legitimate portfolio entry) and
  (ii) off-protocol on instance 1001 x 60 seeds (`xeval_*` files) next to REF, ppo_g12 and ppo_g12_stoch on the same instance.
  If ppo_g12_i1001 solves i1001 but not the test instances, instance-specific training explains the CEC'13 F11 result.
- Code: `ues_bridge` is suite-agnostic (BBOB through the repo's own ioh adapter, unchanged; CEC 2022 / synth wrapped in the repo's
  SuiteProblem, bound = half box width); `train_instances` job param (env var MHRL_UES_TRAIN_IIDS, inherited by the collector
  workers; test instances refused); `xeval_iid` eval param writes `xeval_<label>_i<iid>.json` / `xtraj_*.npz`, which
  report.build never reads. jobs.py no longer restricts `ues` to BBOB.

**Decision 2: UES-CMA-ES on CEC 2022** (roadmap item from 11-04; gives CEC 2022 its third family). eval/default on all 12;
tune_static, sched3, ppo_g12 (identical recipe to BBOB 009: g12 knobs, 900 updates x 32 episodes, init REF, anneal) on the 9
active functions; training on regenerated instances 1001-2000, test on the official instance x 60 runs.
Cloud test: daemon --exit-when-idle, 2 workers, mini budgets: eval/default -> tune_static -> eval/static -> tune_schedule ->
eval/sched3 -> train_ues (train_instances [1001], checked that the sampler draws only 1001) -> eval -> xeval, for ues on 2001 and
CEC F4; defaults of lshade/bipop on 2002; short episodes of all 4 mhrl engines on 2001-2003; report builds the synth table.

**Queued: 016_ues_cec22_and_f3_ladder_d20 (106 jobs).** Prio 64: defaults of lshade, jso, bipop, bipopa, ues on 2001-2003;
63: ues eval/default on CEC F1-F12 and the i1001 xevals of existing models; 58/57: ues tune_static/sched3 on the 9 active CEC
functions; 48-46: trainings (f3 i1001, synth 2001/2003/2002, CEC F4, F2, F11 first, then F10, F6, F7, F8, F9, F12) with their
evals. Estimate: ~5 h of evals/tuning + 13 trainings x ~2.3 h = **~35 h**.

**Next.** (1) TF port of the RL arms (Antonio's ruling 11-02; still the top open item; start next session: adapter driving
`uescmaes_rl.ppo` for lshade/bipop/bipopa/jso, replicate bipop f16 / bipopa f18 / lshade f3 first). (2) ELA features for BBOB +
CEC 2022 + synth (own numpy implementation validated against pflacco in the cloud, to avoid new desktop dependencies).
(3) Policy-mean constant / open-loop replay ablation of the RL arms. (4) CEC'22 F4 vs BBOB f15 explanation (strip f15's transforms
the same way). (5) Re-check the queue length every session: refill before it drops under ~1 day.

---

## 2026-11-08 (01:40 UTC, scheduled session): queue idle again ~5 h; f3 ladder + fixed-instance control answered; UES-PPO takes CEC'22 F4; CEC'13 T_osz hypothesis and F4/f15 ladder queued
**State.** Daemon alive (heartbeat 21:37 local = 01:37 UTC, pid 413525, idle). The whole 016 batch finished without failures
(last job ues/cec22_f12 eval/ppo_g12_stoch at 16:38 local, 2026-11-07), so the desktop sat idle ~5 h. 1303 done, 2 failed and
2 never-runnable pending (the known archived f17 ppo_res_v1 pair). No session on 11-07 (the 016 estimate of ~35 h was right).

**Observations.**
- **Fixed-instance control (f3, agreed 11-04): instance-specific training does NOT explain UES's CEC'13 F11 success.**
  Off-protocol on instance 1001 x 60 seeds: REF 1.27 (0 % solved), ppo_g12 (all training instances) 0.51 (0 %), ppo_g12_stoch
  0.45 (1.7 %), **ppo_g12_i1001 (trained on that one instance) 0.32 (0 %), stoch 0.18 (0 %)**. Training on the very instance it is
  tested on buys ~0.2-0.3 log10 and no solves. On the 15 test instances ppo_g12_i1001 scores 0.19 (0 %) vs ppo_g12 0.12 (3 %).
- **f3 ladder (transforms stripped; defaults 60 runs, UES ppo_g12 one training seed each).**
  | rung | lshade/jso def | bipop def | bipopa def | UES REF | UES ppo_g12 (stoch) |
  |---|---|---|---|---|---|
  | 2001 plain | 100 % | 5 % | 0 % | 0 % (1.45) | 42 % (45 %) |
  | 2002 +Lambda^10 | 100 % | 15 % | 0 % | 0 % | 50 % (57 %) |
  | 2003 +T_osz/T_asy | 100 % | 28 % | 8 % | 0 % | 25 % (8 %) |
  | BBOB f3 (both) | 100 % | 0 % | 0 % | 0 % | 3 % (10 %) |
  (1) CMA-type defaults fail even plain shifted separable Rastrigin: the transforms are not what stops them; DE's binomial
  crossover exploiting separability is the difference (cf. CEC'22 F2 Rosenbrock, the mirror image). (2) UES-PPO *learns* to solve
  the stripped rungs half the time but not f3: the obstacle for the RL controller is the combination of T_osz/T_asy and Lambda.
  Conditioning alone even helps (2002 > 2001), oscillation alone hurts (2003).
- **Why CEC'13 F11 differs from BBOB f3 (new, checked in the cloud).** opfunu 1.0.4 `F112013` = Lambda^10 T_asy^0.2(T_osz(.)) at the
  same scale, but `tosz_func` transforms **only the first and last coordinate** (the CEC'13/'14 C-code rule `if (i==0||i==nx-1)`;
  BBOB transforms all). Plus a T_asy index off-by-one in opfunu (exponent (i-1)/(D-1); 7.6 % max relative difference in f). So
  CEC'13 F11 is f3 with 18 of 20 coordinates un-oscillated, i.e. close to rung 2002, the rung UES-PPO solves best. Hypothesis:
  the T_osz coverage, not instance-specificity, is why UES-PPO "solves CEC'13 F11 but not f3". Testable now (new rung 2004).
- **UES-CMA-ES on CEC 2022 (ppo_g12, trained on regenerated instances, tested on the official one).**
  * **F4 (shifted-rotated Rastrigin): ppo_g12 -7.64, 92 % solved** vs the best non-RL arm of any algorithm bipop/sched3 -3.90
    (33 %), bipopa/sched3 45 %, UES's own sched3 -1.03 (15 %), REF 0 %. **New F4 holder, by far the largest RL-over-tuned gain on
    CEC so far.** Cross-suite pair f15 / F4: UES-PPO solves both (87 % / 92 %); bipop/sched3 solves f15 97 % but F4 only 33 %.
    Deterministic beats stochastic here (68 %), the opposite of f19/f23/f24.
  * F2 Rosenbrock: ppo_g12 -7.00 (83 %), below bipopa/sched3 (100 %) and UES's own static (92 %): RL does not help UES there.
  * F7 (HF10): ppo_g12_stoch -0.01 holds the cell by the rule, but only ~0.1 below bipopa/sched3 (0.09); no solves.
  * F6, F8: no gain over tuned arms. F9, F10, F12: plateaus unchanged (F10: lshade/sched3 keeps 95 %; UES at 100 like all CMA).
  * F11: ppo_g12 27 % vs REF 15 %, far below bipop/sched3 77 %.
  * Report caveat: F8 shows ues/sched3 (1.064) as holder although bipopa/sched3 has a lower mean (1.048); the latter fails the MW
    test against the reference default, the former passes. Correct per the rule, worth a footnote in any table.
- Tally of RL-held cells: BBOB hard 6/10 (unchanged); CEC'22 2/12 active (F4, F7), both UES-PPO.

**Decisions.**
1. **Ladder extension (`mhrl/synth.py`, fid 2004-2007).** 2004 RastCEC13 = f3 with T_osz on the first/last coordinate only
   (= CEC'13 F11 at BBOB scale; matches opfunu F112013 to 7e-16 relative once opfunu's T_asy index bug is patched, checked in the
   cloud). 2005 RastRot z = R(x - x_opt) (CEC'22 F4's structure at BBOB scale), 2006 RastRotCond z = R Lambda^10 Q (x - x_opt)
   (f15 without T_osz/T_asy), 2007 RastRotFull = full f15 structure with own Haar rotations (control: should behave like f15;
   8-run cloud check: bipop default 0 %, f15 12 %; value distributions match ioh f15 in scale). 2001-2003 bit-identical to before.
2. **Tuned non-RL bars on every synth rung** for bipop, bipopa, ues (static + sched3): separates "the engine cannot" from "the
   default configuration cannot" on separable Rastrigin, and gives the F4/f15 rungs their tuned arms.
3. **Training-seed replicates (`ppo_g12_s1`, `ppo_g12_s2`)**: every UES-PPO conclusion so far rests on one training run per cell.
   Same recipe as 009/016, only `seed` and the label change: s1 on f3, 2001-2004, f15, CEC F4; s2 on f3 and 2002.
4. **Held-out regenerated CEC'22 F4 instances** (iid 5001, 5002; outside the 1001-2000 training range; off-protocol xeval, 60 runs
   each): bipop default/sched3, bipopa sched3, UES REF/ppo_g12. Asks whether the official F4 instance is special (why bipop/sched3
   drops from 97 % on f15 to 33 % on F4) and whether UES-PPO's 92 % transfers to unseen instances. `jobs.job_eval` now accepts
   `xeval_iid` for every algorithm (was UES-only); xeval files are never read by the report.
5. Cloud test: daemon --exit-when-idle, 2 workers, mini budget (200*D, D=5): defaults of lshade/bipop/ues on 2004-2007,
   tune_static/static/sched3 for bipop and ues on 2005, train_ues (seed 1, 2 updates) + det/stoch evals on 2006, xeval_i5001 for
   bipop and ues on CEC F4 (D=20); report builds the synth table. Full-budget cloud preview (8 runs, D=20): lshade solves 2004
   8/8 and none of 2005-2007; bipop default 1/8 on 2004-2006.

**Deferred again: the TF port of the RL arms** (Antonio's ruling 11-02). With the queue empty, refilling it with the
explanatory experiments above came first; the port needs a dedicated session (adapter around `uescmaes_rl.ppo`, replication of
bipop f16 / bipopa f18 / lshade f3). It is the first item next time the queue holds > 1 day.

**Queued: 017_ladder_ext_seeds_heldout_d20 (153 jobs).** Prio 66: 20 defaults (5 algorithms x 2004-2007); 64: 10 F4 xevals;
62/60: 21 tune_static + 21 sched3 (+ evals) for bipop, bipopa, ues on 2001-2007; 55/54: UES ppo_g12 + ppo_g12_s1 on 2004;
50: ppo_g12 on 2005-2007; 45: ppo_g12_s1 on f3, 2001-2003, f15, CEC F4; 40: ppo_g12_s2 on f3, 2002. 13 trainings x ~2 h +
~6 h tuning + ~1 h evals = **~33 h** (to ~11:00 UTC 11-09).

**Next.** (1) Read 2004 against f3 and 2002 (T_osz-coverage hypothesis), and 2005-2007 against f15/F4. (2) TF port. (3) ELA
features (BBOB + CEC'22 + synth). (4) Policy-mean constant ablation (`*_const`). (5) Refill before the queue drops under ~1 day.

---

## 2026-11-09 (15:20 UTC, interactive: Antonio "cores are idle, please run now"): 017 done; T_osz hypothesis supported; F4's difficulty is instance-level, not structural; 018 queued
**State.** 017 (153 jobs) finished at 23:49 local on 11-08, in ~22 h instead of the estimated 33 h (UES trainings took 1.2-2 h, not
~2-2.5 h; tuning was quicker too). The desktop then sat idle ~15.5 h. Lesson: estimates were pessimistic, so queue at least 2 days by
the old estimate.

**Observations (60 runs each, test instances; success rate in brackets).**
- **The T_osz-coverage hypothesis holds up.** UES-PPO on 2004 (f3 with T_osz on the first and last coordinates only, the CEC'13 rule):
  -5.55 (68 %) and -5.77 (68 %) for seeds 0 and 1. On BBOB f3 (T_osz on all coordinates) three seeds give 3 %, 13 % and 10 %. 2002 (no
  T_osz) gives 50/68/50 % over three seeds. So the "UES-PPO solves CEC'13 F11 but not BBOB f3" gap is mostly the T_osz convention,
  not instance-specific training (refuted on 11-08).
- **Tuned schedules make the CMA engines solve separable Rastrigin** where their defaults fail: bipopa/sched3 on 2001 98 %, 2003 90 %;
  bipop/sched3 2002 92 %, 2004 85 %. On BBOB f3 the same arms reach only 3-8 %. Correction of the 11-08 entry: "CMA-type engines
  cannot solve separable Rastrigin, DE's crossover is the difference" holds for the defaults only. With tuned schedules the
  CMA-ES engines fail only when all-coordinate T_osz and Lambda^10 come together (full f3); each alone is solvable.
- **Rotated rungs: plain rotated Rastrigin at BBOB scale is easy for tuned CMA.** 2005 bipopa/sched3 100 %, bipop/sched3 97 %, UES-PPO
  90-93 %; 2006 bipopa/sched3 92 %; 2007 (f15 structure, own rotations) bipop/sched3 98 %, which matches BBOB f15's 97 %. So 2007 is a
  faithful f15 stand-in, and **CEC'22 F4's low CMA success (bipop/sched3 33 %) is not a property of rotated Rastrigin.** DE defaults
  0 % on 2005-2007.
- **Held-out regenerated F4 instances (5001, 5002; 60 runs):** bipop/sched3 47 % / 68 % (official 33 %), bipopa/sched3 27 % / 38 %
  (official 45 %), UES-PPO 68 % / 97 % (official 92 %), bipop default 8 % / 7 %. Large spread across instances: F4's difficulty
  depends on the instance (shift/rotation draw, and perhaps the box penalty, since CEC optima can sit near the boundary).
  Still open: is it the shift norm, nearness to the box, or the rotation?
- **Training-seed replicates are consistent.** CEC F4 92 % / 92 %; f15 87 % / 85 %; 2001 42 % / 48 %; 2003 25 % / 22 %. Single-seed
  UES-PPO conclusions so far are not training-seed flukes.

**Queued now: 018_ues_seed_replicates_f4_instances_d20 (101 jobs; daemon already running it).**
- Prio 70: F4 instance sweep, iid 5003-5010 x 30 runs, for bipop default and sched3, bipopa sched3 and UES ppo_g12 (32 xevals).
  Together with 5001/5002 this gives 10 held-out instances to relate success to instance properties (shift norm, distance to box).
- Prio 65/64: lshade and jso static + sched3 on the rotated rungs 2005-2007 (does tuning rescue DE on rotated Rastrigin?).
- Prio 48-50: ppo_g12_s1 (seed 1) on every UES-held or contested hard cell: f19, f23, f24, f16, f18, f22, f20, f21, CEC F7, F11.
- Prio 44: ppo_g12_s2 on f19, f23, f24, CEC F4, 2004 (three seeds on the cells UES-PPO holds).
- Estimate (with the faster 017 timings): 15 trainings x ~1.6 h + ~2 h = **~26 h**.

**Next.** TF port of the RL arms (still the top open item); instance-feature analysis of the F4 sweep; ELA features.

---

## 2026-11-09 (16:00 UTC, interactive: Antonio "yes please"): TF port of the RL arms implemented and queued
**Code: `mhrl/tfppo.py`, job kind `train_tf`** (labels must end in `_tf`; eval `<v>` deterministic tanh(mu), `<v>_stoch` sampled
with stateless seeds (run seed, decision index)). It is a thin adapter around Antonio's `uescmaes_rl.ppo.PPOTrainer` and
`policy_net.ActorCritic` (vendored code unmodified), driven on mhrl's Episode the way experiments/train.py drives UES. Every engine now
uses the same RL machinery as the UES arm: MLP 2x128 tanh, tanh-squashed Gaussian, complete-episode PPO, gamma 1, GAE 0.95,
clip 0.2, target KL 0.03, Adam 3e-4, CPU, op-deterministic.
- Controller unchanged from the PyTorch arms: 50 decisions per run, applied = clip(base + scale * tanh(u), -1, 1); base = tuned
  static action for residual arms; reward_mode "score" (return = log10 e0 - score); log_std_init -1 (as SB3); policy starts at the
  base (mu bias 0, head gain 0.01).
- Budget parity: 600 updates x 32 episodes x 50 decisions = 0.96M decisions (PyTorch arms: 1M steps).
- Memory: `obs_stack` k concatenates the last k observations (frame-stack MLP); k = 1 is the plain MLP. The observation already holds
  the last action. A recurrent TF policy is still to do (Antonio's 11-02 plan: TF LSTM variant for all algorithms incl. UES).
- Resumable (checkpoint.npz written atomically every 10 updates, holding weights, Adam state and the collector's episode counter;
  instances and seeds are a pure function of (seed, episode index)). train_log.csv per update.
- `run_job`: TF is allowed in train_tf jobs and in evals of `*_tf[_stoch]` labels; all other non-UES jobs still block TF (the
  torch + TF segfault). `jobs.resolve_controller` maps `*_tf` labels to the checkpoint; `evaluate._run_one` dispatches spec type tfppo.
- Cloud tests (mini budget 200*D, 2 workers, through the daemon): train_tf + det/stoch evals for bipop f16 residual, lshade f3
  with obs_stack 3, jso CEC'22 F4 (D=20); resume from 4 to 6 updates continues the log and the episode stream; a stochastic eval
  gives identical scores with 1 and 2 worker processes. Non-TF code paths unchanged.

**Queued.** 020_tf_smoketest (prio 99): one update of 12 episodes, bipop f16 at full budget, label `smoketest_tf` (model only, no eval;
it checks TF + the spawn pool on the desktop before the real trainings). 019_tf_port_replication_d20 (21 jobs, prio 53-57): `ppo_res_tf`
= the ppo_res_v1 recipe in TF on the reference cells: bipop f16, bipopa f18, lshade f3 (the replication check Antonio asked for),
plus bipopa f22 and bipop f20 (the other cells where CMA residual PPO beat the tuned arms); memory variant `ppo_res_s3_tf`
(obs_stack 3) on bipop f16 and bipopa f18. They run after the F4 sweep and DE tuning of 018 and before 018's UES seed replicates.
Est. 2-6 h per training (the PyTorch timings) -> ~25 h, so the queue now holds ~2 days.
**Reading rule for the replication:** the TF arm must reach the PyTorch arm's level (bipop f16 -8.12 / 95 %, bipopa f18 -8.60 / 98 %,
lshade f3 -8.63) or beat its own static/sched baselines the same way. A big shortfall means checking the adapter before porting more cells.

---

## 2026-11-10 (01:40 UTC, scheduled session): TF port replicates only partly; F4's CMA gap looks like a tuning artefact; 021 queued
**State.** Daemon alive (heartbeat 18:10 local = 22:10 UTC, but it is written between jobs; the running ues/f19 ppo_g12_s1 training
log was updated at 01:35 UTC). 1534 done, 1 running, 46 pending (15 UES seed-replicate trainings of 018, ~24 h), 2 failed (the known
archived f17 pair). Since the last entry: the F4 instance sweep (5003-5010), DE tuning on rungs 2005-2007, the TF smoke test and all
of 019 (TF replication), no failures. (The folder was not connected to this session at first; access was granted on request.)

**Observations.**
- **TF port replication (019) is partial.** Means (det / stoch), 60 runs, vs the PyTorch ppo_res_v1 and the best tuned arm:
  | cell | ppo_res_v1 (torch, LSTM 64) | ppo_res_tf | ppo_res_s3_tf | best tuned | TF vs v1 (MW 2-sided) | TF vs tuned (1-sided) |
  |---|---|---|---|---|---|---|
  | bipop f16 | -8.12 (95 %) | -7.58 / -7.94 (77/85 %) | -7.72 / -7.81 | static -6.76 | p=0.008 worse (det) | p=0.32 (det), 0.10 (stoch): n.s. |
  | bipopa f18 | -8.60 (98 %) | -8.55 / -8.52 (98 %) | -8.44 / -8.42 | static -8.24 | p=5e-9 worse (speed only) | clearly better |
  | lshade f3 | -8.63 | -8.53 / -8.55 | | sched3 -8.60 | p=3e-21 worse (speed) | worse than sched3 |
  | bipopa f22 | -3.45 (38 %) | -3.42 / -3.25 (33 %) | | static -3.04 | p=0.15 (tie) | p=0.20 n.s. |
  | bipop f20 | -0.48 | -0.24 / -0.22 | | sched5 -0.25 | p=3e-7 worse | tie with sched5 |
  By the reading rule of 11-09 this is a shortfall: the TF arm reaches the PyTorch level only on f18/f22 (and not on speed), and beats
  its own tuned bar clearly only on f18. Not an adapter bug (it learns everywhere, starts at the base, f18 is near-identical), but a
  weaker learner. Candidate causes, from the configs: (1) **optimiser budget**: SB3 ran 10 epochs/rollout, TF 4 epochs + target-KL
  stop (approx_kl ~0.006 << 0.03, so the stop never fires): ~2.6x fewer gradient steps; (2) **entropy bonus 0.01** in TF vs 0 in SB3:
  on f16 the policy entropy *rises* from 1.68 to 2.23 over training while the score plateaus after ~240 updates; (3) **memory**:
  ppo_res_v1 was RecurrentPPO with an LSTM 64, the TF arm an MLP; a 3-frame stack (s3) did not help on f16/f18 (p=0.10 / worse);
  (4) **under-training**: f20 and f22 learning curves still improve linearly at update 600. TF trainings are fast (0.25-0.8 h; f22 3 h).
- **F4 instance sweep (10 held-out regenerated instances + official; 30-60 runs each).** Success varies a lot by instance (bipop/sched3
  33-68 %, UES-PPO 43-100 %, bipop default 0-17 %). Spearman over 11 instances: UES-PPO success vs shift norm rho = -0.67 (p=0.02);
  bipop/sched3 vs the number of optimum coordinates beyond |o_i| > 70 (box edge 100) rho = -0.71 (p=0.01). Optima far from the
  centre / near the box edge are harder. Small n, correlational.
- **But the F4 vs rung-2005 gap is in the tuned configurations, not in the function.** 2005 (rotated Rastrigin at BBOB scale) and
  regenerated F4 are the same function up to a coordinate scaling (rate 0.0512 maps [-100,100] to [-5.12,5.12]; shift U[-80,80] ->
  U[-4.1,4.1]; same start geometry, x0 in the central 80 %, sigma0 = 0.2 x width; same Rastrigin formula). Defaults agree (bipop 5 % vs
  3 %, UES REF 0 % vs 0 %, UES-PPO 90 % vs 92 %), but the tuned arms do not: bipop static 68 % vs 5 %, sched3 97 % vs 33 %; bipopa
  sched3 100 % vs 45 %. Hypothesis: the tuner (Sobol screen on 8 runs, then CMA schedule warm-started from that static) found a much
  worse configuration on F4's training instances, so the "UES-PPO 92 % vs best tuned 33-45 %" F4 gap overstates RL's advantage.
  Testable cheaply (below). If true, it is a methodological point for every paper: a tuned bar from one tuning run is noisy.
- **DE on rotated rungs (lshade, jso static + sched3 on 2005-2007):** 0-2 % everywhere; tuning does not rescue DE on rotated Rastrigin
  (cf. separable f3, where DE solves 100 %). Rotation invariance is the dividing line between the families here, both directions.

**Decisions and why.**
1. **Transfer of tuned configs (`xfer<srcfid>_<label>` eval labels, new in jobs.resolve_controller):** apply a configuration tuned on
   another cell of the same algorithm unchanged (source tuned on its own training instances; no test data touched). bipop and bipopa on
   official F4: xfer2005_static, xfer2005_sched3, xfer2007_sched3, xfer15_sched3; xfer2005_sched3 also on held-out F4 instances
   5001-5010 (30 runs); reverse on 2005: xfer1004_static/sched3. Reading: if 2005's schedule solves F4 at ~90 %, F4's low CMA rates
   are a tuning failure (and the F4 portfolio entry needs a footnote); if it also fails on F4, something in F4 (boundary handling,
   instance distribution) matters and the shift-norm correlation becomes the lead. xfer labels do enter the report as ordinary
   challengers (legitimate: tuned on training instances of another function), always named so their origin is visible.
2. **TF learner ablation** (Antonio's port must be judged fairly before porting further cells): `ppo_res_e10_tf` = same recipe but
   epochs 10, entropy_coef 0 (SB3's optimiser settings; target-KL guard kept) on all 5 replication cells; `ppo_res_long_tf` = default
   recipe, 1800 updates, on bipop f20 (the cell still improving). If e10 closes the gap, the shortfall was optimisation, not memory; if
   not, the TF LSTM variant (11-02 plan) becomes the next implementation, and is the more likely explanation for f16/f20.
3. **TF residual arms on the active CEC'22 cells** (no non-UES RL arm exists on CEC yet): `ppo_res_tf` (the 019 recipe, unchanged label
   semantics) for the engine with the best tuned arm per cell: lshade F10, bipop F11, bipopa F7, bipop F4, jso F6, bipopa F8.
   Lower priority than the ablation, so its outcome is known before reading them.
Cloud test (mini budget 200*D, 2 workers): tune_static/tune_schedule for bipop on 2005 and F4, xfer evals both directions incl. xeval
on 5001 (controller == source schedule, checked), bad xfer labels rejected; train_tf e10 (epochs/entropy verified in the checkpoint
cfg) and long on bipop f20, ppo_res_tf on lshade F10, jso F6, bipopa F7 with det/stoch evals; report builds.

**Queued: 021_xfer_f4_tf_ablation_cec_tf_d20 (68 jobs).** Prio 72/71: 32 xfer evals (minutes). Prio 52-54: 6 TF ablation trainings
(~7 h) + evals. They run right after the current UES training, before the remaining 018 UES seed replicates (44-51, ~22 h). Prio 40/41:
6 CEC'22 TF trainings (~10 h?) + evals. Queue now ~2 days.

**Next.** Read the xfer evals first (they finish within an hour of the current training). If F4 is a tuning artefact: re-tune with
other tuner seeds on a few cells to measure tuner variance (needs a `tune_seed` param and new static/schedule labels, never
overwriting static_best.json). TF LSTM variant depending on the ablation. ELA features still open.

---

## 2026-11-12 (12:15 UTC, interactive: Antonio "CPUs are idle please run again"): 021 read; tuner-variance study, TF seed replicates and the full TF CMA hard table queued
**State.** 021 finished at 05:45 local (09:45 UTC); the desktop then idled ~2.5 h. No session on 11-11. 1647 done.

**Observations (60 runs; det / stoch where both exist).**
- **F4 transfer of tuned configs (xfer, 021):** bipop on official F4 with the schedule tuned on rung 2007 (f15 structure) solves 65 %
  (-5.23) vs 33 % with its own F4-tuned schedule; with f15's schedule 53 %. bipopa with 2005's schedule 57 % vs own 45 %. But none
  reaches the ~90-100 % the same schedules give on their source rungs, and some transfers fail (bipop xfer2005 17 %). Reverse: F4's
  tuned configs on 2005 are poor (bipop 0 %, bipopa 35-42 %). Reading: **F4's tuned bars were partly a tuning artefact** (the F4 tuner
  found weaker configurations than other cells' tuners did), but F4 is still harder than its BBOB-scale twin (instance/boundary effects,
  cf. the shift-norm correlation of 11-10). UES-PPO's 92 % (3 seeds: 92/92/85 %) stays the best on F4, now ~27 points above the best
  transferred non-RL config instead of ~47. The tuner-variance study below quantifies how noisy single tuning runs are.
- **TF learner ablation (`ppo_res_e10_tf`: SB3's 10 epochs, entropy 0):** closes the gap on f16 (stoch -8.15 vs torch -8.12; det -7.88)
  and f3 (-8.61 vs -8.63); f18 unchanged (-8.55, 100 %); worse on f22 (-2.62 / -2.77 vs default TF -3.42); f20 -0.39 vs -0.24 (better
  than default TF, worse than torch -0.48). `ppo_res_long_tf` (1800 updates) on f20: **-0.55, best non-UES RL arm there (torch -0.48)**.
  So optimisation budget explains much of the shortfall on f16/f3/f20; f22 is noisier. One seed each: the seed-1 replicates below decide.
- **TF residual arms on CEC'22:** lshade F10 -8.07 (97 %) vs lshade/sched3 -7.93 (95 %); bipop F11 -7.59 vs bipop/sched3 -7.78 (tie by
  eye); bipopa F7 stoch -0.34 vs UES-PPO -0.01 (new best mean on F7, no solves); bipopa F8 stoch 0.96 vs 1.05; jso F6 -0.35 = sched3;
  bipop F4 -0.81 (8 %), no better than its weak tuned base. Portfolio holders follow the report's MW rule.
- **UES seed replicates (018) complete:** f23 93/83/88 %, f24 0.45-0.54, f19 -1.55..-1.73, CEC F4 92/92/85 %; seed-1 on f16 62 % and
  f21 47 % are below the CMA residual arms. The UES-PPO cell wins (f19, f23, f24, F4) are robust to the training seed.

**Mistake and fix.** 022's seed-1 TF jobs were labelled `ppo_res_tf_s1` / `ppo_res_e10_tf_s1`; tfppo requires labels to end in `_tf`,
so the 10 trainings failed in seconds (no compute lost). Requeued as `ppo_res_s1_tf` / `ppo_res_e10_s1_tf` (024). The 10 failed keys
and their 20 evals stay failed or pending forever, harmless like the f17 pair.

**Code.** `jobs.py`: `tune_seed` N for tune_static / tune_schedule (mhrl engines only; rejected for ues): an independent rerun of the
same tuner (other Sobol scramble, CRN draws and CMA seed), writing `static_t<N>.json` / `schedule_sched<K>_t<N>.json` (warm-started from
static_t<N>); eval labels `static_t<N>`, `sched<K>_t<N>`; xfer accepts them too. Without tune_seed the tuner is bit-identical to before
(checked in the cloud against the previous jobs.py: same static_best and schedule), and static_best.json is never overwritten.

**Queued.**
- 022 (75 jobs; its 10 mislabelled seed-1 trainings failed, see above): prio 55, `ppo_res_tf` (019 recipe) for bipop on f15, f18, f19, f21-f24 and bipopa on f15, f16,
  f19-f21, f23, f24, which completes the TF CMA residual table next to the torch ppo_res_v1 one; prio 50 `ppo_res_long_tf` on bipop f16.
- 023 (80 jobs, prio 64/65): tuner variance, tune seeds 1 and 2 (static + sched3 + evals) on bipop/bipopa F4, bipop/bipopa 2005,
  bipop 2007, bipop f15, bipopa f21, bipop F11, lshade F10, bipopa f18. About 5 h.
- 024 (30 jobs, prio 60/61): seed-1 replicates of ppo_res_tf and ppo_res_e10_tf on the 5 replication cells.
- Total ~25 TF trainings (0.25-3 h each) + tuning ~ 1.5-2 days.

**Next.** Read tuner variance (if large, every "RL beats tuned" claim needs the best of 3 tuner seeds as the bar); TF LSTM variant if e10
plus seeds still leave f16/f22 short; ELA features.
Addendum (12:40 UTC): the running TF training (bipop f15) does ~3 s per update (~30 min per training), so 022-024 come to only ~1 day.
Added **025_tf_e10_full_table_d20** (60 jobs, prio 45/46): `ppo_res_e10_tf` on the same 14 BBOB hard cells and the 6 CEC'22 cells, so
both TF recipes have a full table. The queue now holds ~1.5-2 days.

---

## 2026-11-14 (01:40 UTC, scheduled session): tuner variance is large for statics, moderate for schedules; TF arms hold on seeds; ELA features added; tuner seeds extended to every RL-contested cell
**State.** Daemon alive (heartbeat 00:48 UTC, running bipopa f16 ppo_res_e10_tf, the 1st of 025's bipopa block). 1826 done, 1 running,
57 pending, 12 failed (the 10 mislabelled `*_tf_s1` trainings of 022 and the archived f17 pair, all known; their 20 dependent evals stay
pending forever). Since 11-12 12:40 UTC: all of 022, 023 and 024, and 025 up to bipopa f15 (179 jobs), no new failures. What is left
(6 bipopa + 6 CEC'22 e10 trainings, ~1-1.5 h each) is ~12-16 h, so new work was needed.

**Observations (60 runs; score / success %).**
- **Tuner variance (023), 10 cells x 3 tuner seeds.** Statics are very noisy: bipop f15 static 0 / 5 / 35 %, bipopa 2005 2 / 32 / 0 %,
  bipop F11 static 87 / 83 / 7 %, lshade F10 72 / 90 / 93 %. Schedules are steadier where they work (bipop 2005 97 / 97 / 88 %, bipop
  2007 98 / 88 / 97 %, bipopa f18 93 / 95 / 92 %) but can still jump: **bipop f15 sched3_t2 -8.00 (98 %) vs sched3 -7.81 (97 %) and
  sched3_t1 -7.10 (87 %)**, and t2 now holds the f15 portfolio cell (beats ppo_res_v1 -7.61 / 87 % and every TF arm, best -6.42 / 65 %).
  On CEC'22 F4 the best of 3 tuner seeds is bipop sched3_t2 60 % and bipopa sched3_t2 67 % (vs 33 / 45 % for seed 0, and the xfer2007
  65 %); UES-PPO's 92 % (3 training seeds) stays ~25 points ahead. Consequence: **the tuned bar for any "RL beats tuned" claim is the
  best of {static, sched3, sched5} over tuner seeds 0-2**, and the cells with RL claims need seeds 1-2 too (queued, below).
- **TF seed replicates (024).** bipop f16: 4 TF runs (tf, s1, e10, e10_s1; det/stoch) all -7.7..-8.15 (78-88 %) vs best tuned static
  -6.76 (67 %): the CMA residual win on f16 is robust to the training seed (tuner seeds still to come). bipopa f18: all TF arms
  -8.45..-8.55 (95-100 %) but static_t2 is -8.45 (100 %): with the best-of-3 bar f18's RL margin is speed only. lshade f3: all
  -8.59..-8.62 = sched3 -8.60. bipopa f22: -2.46..-3.47 (28-38 %) across 8 evals, i.e. a +/-0.5 seed spread around the tuned -3.04;
  `ppo_res_s1_tf_stoch` -3.47 currently holds F22 by mean but is one draw of a noisy spread. bipop f20: 1800-update `long_tf` -0.55
  stays the best TF arm; seeds -0.20..-0.42.
- **TF CMA hard table (022 ppo_res_tf, 025 e10 so far) vs best tuned (seed 0) and torch ppo_res_v1:** bipop f15 -6.07 / -6.33 vs
  sched3_t2 -8.00 (RL loses); bipop f18 -8.35 / -8.27 vs sched5 -8.25 (tie-ish); bipop f19 -0.86..-0.95 vs sched3 -1.05 (RL loses);
  bipop f21 -7.80 / -8.17 (e10 = torch -8.17) vs sched5 -7.88; bipop f22 -2.41 / -2.93 / stoch -3.44 vs sched5 -2.10; bipop f23 -4.18 /
  -4.34 vs sched3 -3.49 (all far below UES-PPO -8.36); bipop f24 0.79-0.86 vs sched5 0.92; bipopa f15 -5.93 vs sched3 -4.83 (65 vs 58 %);
  bipopa f16 -7.64 / -7.78 vs sched3 -7.17; bipopa f19 -1.03 vs -0.88; **bipopa f20 -1.24 (5 % solved, first CMA solves on Schwefel)**
  vs sched3 -0.45, close to the cell holder jso/sched3 -1.30; bipopa f23 -4.24 vs torch v1 **-6.23 (52 %)**: the one cell where the
  LSTM (torch) arm is far ahead of the MLP TF arm; the e10 eval there (pending) decides whether that is memory or optimiser budget.
  Reading: the TF residual arm beats its seed-0 tuned bar on ~8 of 14 BBOB hard cells, loses clearly on f15 (to a lucky tuner seed)
  and f19; margins are mostly within the tuner-seed spread seen in 023, hence the tuning extension below before any claim.

**Decisions and why.**
1. **ELA features (roadmap item 6 / design rule (d)) now, because they are cheap and every downstream paper needs them.** pflacco is
   not in the desktop venv and I cannot install there, so `mhrl/ela.py` is an own numpy/scipy implementation (37 features: distr,
   meta-models, dispersion, nearest-better clustering, information content, best-sample distance correlation, kNN local-minima
   fraction), following flacco's definitions but not bit-compatible. X is mapped to [0,1]^D by each problem's box and y is z-scored,
   so BBOB, CEC'22 and the synthetic rungs are comparable (BBOB [-5,5] vs CEC [-100,100]); f* is never used. Sample 50 D Sobol points,
   identical for every function at a given (instance, rep) (common random numbers), 3 reps, 15 test + 15 train instances (CEC: the
   official instance + 15 regenerated). New job kind `ela` (jobs.py, separate outputs results/ela/*.csv and results/ela_features.csv,
   never touches evals or the portfolio). ~10 s per function. First cloud look: CEC F4 and synth 2005 are near-twins in ELA space
   (distr.skewness 0.14 / 0.18) while BBOB f15 is very different (3.9), consistent with the 11-08 T_osz/asy finding.
2. **Tuner seeds 1-2 (static + sched3) on all 18 remaining RL-contested cells** (bipop f16, f18-f24; bipopa f15, f16, f19, f20, f22-f24;
   bipopa F7, F8; jso F6), so every RL-vs-tuned comparison gets the best-of-3 bar. Same tuner, same code path as 023 (checked jso and
   bipopa in the cloud at a mini budget: tune_static_t1 -> sched3_t1 -> evals).
3. **TF LSTM variant: deferred one session.** The e10 recipe closed most of the TF gap on f16/f3; the remaining test of memory is
   bipopa f23 (torch LSTM -6.23 vs TF MLP -4.24), whose e10 eval is pending. If e10 stays far below v1 there, the LSTM variant is next.

**Queued.**
- 026_ela_features_d20 (43 jobs, prio 80): `ela` on BBOB f1-f24, CEC'22 F1-F12, synth 2001-2007. ~10 min; runs right after the
  current training.
- 027_tuner_variance_rl_cells_d20 (144 jobs, prio 44): tune seeds 1-2 for 18 cells, after 025's trainings (prio 45/46). ~8 h.
- Queue: ~12-16 h (025) + ~8 h (027) = about 1 day.

**Next.** Read the ELA table: cluster functions, relate features to winner profiles (which family/controller wins where), compare
cross-suite counterparts (f3 / F4 / 2005 ladder). Recompute RL-vs-tuned with the best-of-3 bar once 027 is in, and add a "best tuned
over seeds" column to the report. TF LSTM decision on bipopa f23 e10.

---

## 2026-11-16 (01:40 UTC, scheduled session): best-of-3 tuned bar applied; memory matters on f23 -> TF LSTM arm built and queued; ELA map; policy transfer between ELA twins
**State.** Daemon alive (heartbeat 21:36 local = 01:36 UTC) but **idle since 04:22 UTC on 11-15 (~21 h)**: 025, 026 and 027 all
finished (223 jobs since the last entry, no new failures). 2049 done, 12 failed + 22 pending-forever (all known: the 10 mislabelled
`*_tf_s1` trainings and the archived f17 pair with their dependent evals). The folder was not connected at first; access granted on request.

**Observations.**
- **RL vs the best-of-3 tuned bar** (best mean over static/sched3/sched5 x tuner seeds 0-2, same algorithm; one-sided MW on the 60
  per-run scores; computed this session from the staged eval files; best RL label per cell, so mildly selection-biased, as is the bar):
  | cell | best tuned (seeds 0-2) | best TF arm | p (TF better) | torch ppo_res_v1 | p |
  |---|---|---|---|---|---|
  | bipop f15 | sched3_t2 -8.00 (98 %) | e10 stoch -6.42 (65 %) | 0.93 (loses) | -7.61 (87 %) | 0.07 |
  | bipopa f15 | sched3_t1 -7.78 (95 %) | tf -5.93 (65 %) | 1.0 (loses) | -4.32 | 1.0 |
  | bipop f16 | sched3_t2 -7.45 (82 %) | e10 stoch -8.15 (83 %) | 0.32 n.s. | -8.12 (95 %) | **0.027** |
  | bipopa f16 | sched3_t2 -7.47 (78 %) | e10 stoch -7.98 (73 %) | 0.99 (mean better, MW worse: fewer solves) | -7.67 | 0.63 |
  | bipop f18 | sched3_t1 -8.30 (97 %) | tf stoch -8.40 (100 %) | **0.003** (speed) | -8.11 | 0.95 |
  | bipopa f18 | static_t2 -8.45 (100 %) | tf -8.55 (98 %) | **1e-6** (speed) | -8.60 | 4e-13 |
  | bipop f19 / bipopa f19 | -1.05 / -0.96 | -0.95 / -1.03 | 0.98 / 0.11 | | |
  | bipop f20 | sched5 -0.25 | long_tf -0.55 | **6e-14** | -0.48 | 2e-8 |
  | bipopa f20 | sched3_t1 -0.49 (2 %) | e10 -1.25 (7 %) | **4e-7** | -1.12 | 3e-12 |
  | bipop f21 / bipopa f21 | -7.88 / -8.10 | -8.16 / -8.37 | 0.42 / 0.43 n.s. | | |
  | bipop f22 | sched3_t2 -2.57 (30 %) | e10 stoch -3.44 (38 %) | **0.004** | -2.00 | 0.20 |
  | bipopa f22 | static -3.04 (35 %) | s1 stoch -3.47 | 0.57 n.s. | -3.45 | **0.002** |
  | bipop f23 | sched3_t1 -4.22 (32 %) | e10 -4.34 (28 %) | 0.14 n.s. | -2.56 | worse |
  | bipopa f23 | sched3 -3.11 (12 %) | tf -4.24 (13 %) | **1e-4** | **-6.23 (52 %)** | 1e-9 |
  | bipop f24 / bipopa f24 | 0.90 / 0.79 | 0.79 / 0.87 | **0.012** / 0.77 | | |
  | CEC F4 bipop | sched3_t2 -5.17 (60 %) | e10 stoch -1.05 (12 %) | loses badly | | |
  | CEC F7 bipopa / F8 bipopa | sched3_t2 -0.95 / sched3 1.05 | -0.64 / 0.94 | 0.88 / 0.09 | | |
  | CEC F10 lshade / F11 bipop / F6 jso | -7.93 / -7.78 / -0.35 | -8.07 / -7.82 / -0.35 | **0.004** / 1.0 (fewer solves) / tie | | |
  Reading: with the fair bar, CMA residual RL clearly wins on **f20 (Schwefel, both engines: precision + the first CMA solves)**, the f18
  speed margin (both engines), bipopa f23, and singly on bipop f22/f24 and lshade F10; ties on f16 (bipop TF), f19, f21; **loses on f15
  (both), CEC F4 and F11**, where a lucky tuner seed's schedule beats every policy. The f16 "RL win" of 11-14 survives only for the torch
  LSTM arm (p=0.027). Two recurring patterns: (i) where the tuned schedule solves >=90 %, RL rarely adds anything but speed; (ii) RL's
  wins are on precision-limited cells (f20, f22, f23, f24) where no tuned config solves reliably. Paper caveat: report MW and success
  together (bipopa f16: better mean, worse distribution).
- **Memory decides bipopa f23.** e10 (SB3's optimiser budget) did not lift the TF MLP there (-3.76 median over 4 TF evals, best -4.24 /
  13 %) vs torch LSTM -6.23 / 52 %. On f16 (bipop) the torch LSTM is also the only arm significant against the bar. Per the 11-14 rule,
  the TF LSTM variant is next.
- **ELA (026, 37 features, 1000 samples per instance).** Ward clustering of test-instance features (signed-log, z-scored), 8 clusters:
  {f16, f23, CEC F7, F10}, {f21, f22}, {f9, f19, f24}, {f12, f14, f15, f17, f18, CEC F8, F11, synth 2007}, {f10, f11, CEC F1, F12},
  a large separable/Rastrigin-like cluster {f1, f3, f4, f6-f8, f13, **f20**, CEC F2, **F4**, synth 2001-2006}. Nearest neighbours:
  **f16 <-> f23 are near-twins (distance 0.6; median NN distance 2.25)** and CEC F10 is next to both (1.9-2.2); f15's nearest is synth 2007
  (1.6), consistent with the 11-08 ladder; CEC F4 sits with the synth Rastrigin rungs (2.5). Train-vs-test feature distance is largest for
  the CEC hybrids/compositions (F6 5.3, F9 4.3, F3 4.1), i.e. regenerated CEC training instances look less like the official instance than
  BBOB training instances look like test ones: a caveat for every CEC train/test result. Limits: f20 lands with separable easy functions
  (50 D samples cannot see Schwefel's deceptive structure); features are correlational, not a mechanism.
  Winner profiles inside the f16/f23 twin pair differ (f16: CMA residual RL; f23: UES-PPO -8.36 vs best CMA -4.3 / torch -6.2), which is
  exactly the question a transfer experiment can answer: is the learned control function-specific although the landscapes look alike?

**Decisions and why.**
1. **TF LSTM residual arm `ppo_res_lstm_tf` (new `mhrl/tflstm.py`; train_tf param "policy": "lstm").** Everything as `ppo_res_e10_tf`
   (episode, obs, residual base = tuned static seed 0, reward "score", gamma 1, GAE 0.95, clip 0.2, 10 epochs, entropy 0, Adam 3e-4,
   target-KL guard, Antonio's log-density/entropy functions and compute_gae reused unmodified) except the policy: separate actor and
   critic LSTM(64) + MLP 2 x 64 tanh (mirrors SB3 RecurrentPPO used by ppo_res_v1), BPTT over whole episodes, minibatches of 8 episodes.
   Evals routed via config.json "policy" (spec type "tflstm"). Cloud tests (D=5, budget 200*D): step-by-step == sequence forward (1e-9),
   padding mask exact, resume bit-identical to an uninterrupted run, det/stoch evals reproducible, trajectory npz format unchanged.
   Scope: all 18 bipop/bipopa BBOB hard cells + the 6 CEC'22 TF cells, the memory-diagnostic cells first.
2. **Policy/schedule transfer between ELA neighbours (roadmap 5; `xfer<src>_<label>` now also accepts TF policies).** bipop and bipopa:
   f16<->f23, f21<->f22; bipop f15<->F11; controls between ELA-distant pairs: bipop f19->f16, f24->f23. Per direction: the source's e10 policy
   (det, stoch) and its seed-0 sched3. Reading: if f16's policy does well on f23 (and vice versa) while distant sources do not, ELA
   proximity predicts control transfer (a function-class result); if not, the twins differ in what control they need.
3. **Seed-1 replicates of the e10 MLP arm where it beats the bar** (bipopa f20, bipop f22, bipopa f23, bipop f24, lshade F10) before any
   claim. Label `ppo_res_e10_s1_tf` (same semantics as on the 5 replication cells).
4. **Report:** all_evals.csv gains `best_tuned` and `p_vs_best_tuned` (one-sided MW vs the best tuned arm over tuner seeds; checked against
   this session's manual numbers). The portfolio rule is unchanged.

**Queued.** 029 (34 evals, prio 70, ~1-2 h) -> 028 first block (6 LSTM trainings: bipopa f23, bipop f16, bipopa/bipop f22, bipopa/bipop
f20; prio 62) -> 030 (5 trainings + 10 evals, prio 60, ~5 h) -> rest of 028 (18 trainings, prio 58/56). 24 LSTM trainings at ~1-3 h each
(MLP e10 took 0.2-3 h; LSTM assumed ~1.3x) = ~1.5 days; total ~1.7 days.

**Next.** Read 029 first (hours). Read the LSTM block on f23/f16/f22/f20: if the TF LSTM reaches torch v1 on bipopa f23, memory is the
explanation and the LSTM becomes the default TF recipe (then: a UES LSTM variant, which needs changes inside the external train.py path,
to discuss with Antonio). Combine ELA + winner profiles into an algorithm-selection baseline (kNN on ELA -> winning family, LOO vs VBS/SBS).
