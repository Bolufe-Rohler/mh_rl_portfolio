# MH-RL portfolio

A long-running, low-attention experiment: take top continuous metaheuristics,
give them an RL controller, train **per-function specialists** on BBOB, and
slowly build a portfolio of the best algorithm + controller for each function.

## Start (once)

```bash
cd ~/Desktop/"MH-RL portfolio"
bash setup.sh           # venv + dependencies + 1-minute self-test
./install_service.sh    # runs in the background, survives reboots   (or ./start.sh)
./status.sh             # what's running, what's next, current portfolio
./stop.sh               # pause; the running job resumes from its checkpoint later
```

That is all you need to do. New work (algorithms, controller variants,
experiments) arrives as code updates and JSON files in `inbox/`; the worker
picks them up automatically, with no restart needed (each job runs in a fresh process).

## What happens per (algorithm, function, dimension) cell

1. `eval/default`: the published default configuration on the **test** instances.
2. `tune_static`: Sobol search over *constant* control actions on **training**
   instances, giving the best fixed configuration (the baseline RL has to beat).
3. `eval/static`: that configuration on the test instances.
4. `train/ppo_lstm`: recurrent PPO (LSTM) specialist, trained on random training instances.
5. `eval/ppo_lstm`: the trained policy on the test instances.

* Benchmark: BBOB via IOHexperimenter. Test = standard instances 1–15 (4 runs each,
  never used for training/tuning); train = instances 1001–2000.
* Budget: 10,000·D evaluations, 50 control intervals (D=20 → 200k evals, an action every 4k).
* Reward: decrease in log10(f − f\*) per interval (floored at 1e-8), so the return
  is total orders of magnitude gained. f\* is never part of the observation.
* Score (lower = better): unsolved runs score their final log10 error; runs reaching
  1e-8 score in [-9, -8), with faster runs scoring lower.
* Portfolio rule: a controller replaces the default only if it has a better mean score
  and a one-sided Mann-Whitney p < 0.05 against the default.

## L-SHADE control (action in [-1,1]^4, zero = standard L-SHADE)
| action | parameter | range |
|---|---|---|
| a0 | p (pbest fraction) = 0.11·3^a0 | 0.037–0.33 |
| a1 | shift of F location in the Cauchy sampling | ±0.3 |
| a2 | shift of CR mean | ±0.3 |
| a3 | LPSR curve exponent γ = 3^a3 (population never grows) | 0.33–3 |

Observation: progress, last-interval improvement, success rate, diversity, fitness
spread, stagnation, memory means, population fraction, previous action.

## BIPOP-CMA-ES control (added 2026-10-29; action in [-1,1]^4, zero = standard BIPOP-CMA-ES, Hansen 2009)
| action | effect |
|---|---|
| a0 | sigma kick: sigma *= 2^a0 at the start of the interval |
| a1 | restart tolerances (TolFun/TolHistFun/TolX) scaled by 10^(6·a1); a1 > 0 restarts sooner |
| a2 | population size of the next restart scaled by 4^a2 |
| a3 | regime bias: small-population regime runs while budget_small < budget_large · 4^a3 |

The portfolio reference for a cell is the best *default* over all algorithms; a challenger must beat it by mean and by a one-sided Mann-Whitney p < 0.05 against that reference.

## jSO control (added 2026-11-02; action in [-1,1]^4, zero = jSO, Brest et al. CEC 2017)
Same meaning as the L-SHADE knobs: a0 scales jSO's linear p ramp (0.125 -> 0.25) by 3^a0;
a1 shifts the F location by 0.3·a1; a2 shifts the CR mean by 0.3·a2; a3 sets the LPSR exponent 3^a3.

## Job time limits (added 2026-11-02)
The daemon kills a job that exceeds its wall-clock limit (eval 3 h, tune_static 4 h, tune_schedule 6 h,
training 12 h; override with `"job_timeout_hours": {...}` in `settings.json`) and marks it failed.
The heartbeat (`state/heartbeat.json`) is now refreshed every minute while a job runs.

## Folders
| path | contents |
|---|---|
| `results/portfolio.md`, `portfolio.csv` | the portfolio so far |
| `results/all_evals.csv` | every controller evaluated, per cell |
| `results/cells/<cell>/` | per-run results (`eval_*.json`) and trajectories (`traj_*.npz`: obs, actions, rewards, curves; the offline-RL dataset) |
| `results/queue_status.csv` | the job queue |
| `models/<cell>/<variant>/` | trained policies, configs, and training curves (`train_log.csv`) |
| `logs/` | daemon log + one log per job |
| `settings.json` | `workers` (default 12 of 14 cores; lower it if the desktop feels slow) |

## Adding work by hand
```bash
.venv/bin/python -m mhrl.plan --algo lshade --dim 10 --fids 15 21 --priority 80 --name 003_d10_test
```
