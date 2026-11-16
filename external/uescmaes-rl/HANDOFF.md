# Handoff — for the next session

## What is done

Phase 0 is complete (knob enumeration, methodology plan, decomposition review —
all in the Claude project `UES-CMAES+RL broad research`). Phase A has built and
tested the optimizer, the observation vector, and three baseline policies. The
RL controller is not attached.

**2026-09-12.** PyPI is reachable. `PyCMAAdapter` has been fixed and is now a
real implementation of the seam (`docs/05`); the contract suites run against
both backends, 18 checks, all passing.

## Settled decisions the next session must not relitigate

- **Segment/restart only.** MP-EEH is parked as a separate project. One CMA-ES
  run per segment, from the single best UES solution. CMA-ES keeps its
  convergence criteria and unspent evaluations return to the **global** budget.
- **`c0_source = "retained"` is the REF default.** Worth 1250× on an
  ill-conditioned function at a small warm-up (`docs/04`). Do not leave it at
  `identity`.
- **Initial segment: 5% of the total budget**, `balanced` preset
  (φ = 0.6, α = 0.15, c_rel = 0.4), global geometry. Frozen into REF.
- **Population is `c_rel`**, a fraction of the budget-afforded maximum — never an
  absolute count. Decode order is `segment_budget_frac` → `fe_fraction_ues` →
  `c_rel`, because `c_rel` is budget-conditioned.
- **σ is a range fraction, λ is a multiplier on `4 + 3 ln d`.** Never absolute.
- **Observation window k = 3**, with long-horizon summaries explicit in block B.
  Recurrence is a Tier-2 arm to be tested *against* that, not a default.

## The first thing to do

~~Check that `pycma` and `ioh` now install, and run the contract suites against
`PyCMAAdapter`.~~ **Done — `docs/05`.** All of `cma`, `ioh`, `coco-experiment`,
`cocopp` and `opfunu` install; the adapter was broken in four ways and is fixed;
the suites are parameterised over both backends.

**The first thing to do now is settle `tol_fun` (`docs/05` §4), because the
answer decides how `docs/04` gets re-measured.**

`tol_fun` is relative to the *first generation's* fitness spread, which on the
ellipsoid is 3.4e+08 — so `tol_fun = 1e-12` is an effective absolute floor of
3.4e-04, and that is where CMA-ES stops. At `tol_fun = 0` the same runs reach
~1e-22, for about 1.6× the evaluations. Every number in `docs/04` was produced
inside that regime, including the 1250× that made `c0_source = retained` the REF
default.

Two options, both spelled out in `docs/05` §4: set `tol_fun = 0` and add a
stagnation criterion to `NumpyCMAES` so it still returns budget early on
multimodal functions; or keep the current rule and sweep `tol_fun` as a factor
in the `docs/04` re-check. **This needs Antonio's ruling — it touches the frozen
REF.** Then re-measure `docs/04`'s `c0_source` and `segment_budget_frac` cells on
`PyCMAAdapter`, with the z-score-against-a-frozen-REF metric rather than the
geometric mean of ratios.

## Then: the RL part, in this order

1. **The reward.** Mostly settled by inheritance — log-family, λ ≈ 0, and it
   *may* use `f(x*)` since it is training-time only (see the project's
   `reference-rewards.md`). Demoted to a limited ablation by ruling, so pick the
   inherited default and move on.
2. **The action decode.** `Action` is already the interface; what is missing is
   the mapping from a network's continuous output to it, with bounded
   distributions per field and the decode order above respected.
3. **A Gym-style wrapper** around `run_episode` — the loop is already
   policy-shaped, so this is an adapter, not a rewrite. `Policy.act()` is the
   seam.
4. **PPO**, multi-head, per the de-rl2 inheritance.

## Known-open items

- **`tol_fun` needs a ruling** (`docs/05` §4) — see above.
- `NumpyCMAES` has no stagnation criterion, so at `tol_fun = 0` it exhausts the
  budget on multimodal functions instead of returning it to the global pool.
- The benchmark adapters (`ioh` / `cocoex`) are still unwritten; the packages
  now install, so the cross-check of the home-made CEC'13 port against a real
  implementation (methodology plan §7) is unblocked.
- `docs/04` used a geometric mean of per-function ratios, which blows up when one
  function reaches machine precision. Use the methodology plan's
  z-score-against-a-frozen-REF metric instead.
- The `orth_mode` comparison cell must sweep `c_rel` (`docs/01`) and should
  probably sweep `segment_budget_frac` too (`docs/04`).
- A **conditioning-aware baseline policy** — spend a large segment when
  `d_log_condition` is high — is specified in `docs/04` but not yet written. It
  is the control for the mechanism that sweep uncovered, and it is ~15 lines.
- MPS should be checked for the orthogonalisation defect. Note the published
  MATLAB (`github.com/Bolufe-Rohler/UES-CMAES-LSGO`) is **correct**; the defect
  was introduced in the Python port, so the CEC 2021 results stand.

## The single most interesting open result

`docs/04`: on rotated Rastrigin the segment size makes **no difference at all**
(35.8 at every setting). On a rotated ellipsoid it is worth **eight orders of
magnitude**. The optimal segment size is strongly function-dependent, the
function is unknown a priori, and both the observation that reveals it
(`d_log_condition`) and the action that exploits it (`segment_budget_frac`) are
already in place.

If the learned controller cannot find that, the problem is the learner, not the
hypothesis. It is the first thing to look for once training runs.

## TensorFlow update — 2026-09-21

The sections above preserve the original Phase A handoff and its settled
decisions; its implementation-status and next-step notes are historical.
The learner now uses TensorFlow 2.20 / Keras 3 in the existing
`Bolufe-Rohler/uescmaes-rl` repository. The port preserves the optimizer and
experimental design, and adds reproducible parallel sampling, atomic checkpoints
and validated resume. See `docs/14-tensorflow-operations.md` for the current
TensorFlow specification and `VALIDATION.md` for the port's executed checks.
`docs/10-ppo.md` remains the dated Phase A increment record.

CEC'13 requires `opfunu==1.0.4`, matching the frozen reference table; results
from other versions must not be treated as the same benchmark. Run the bounded
Narval TensorFlow smoke job before allocating a training campaign.
