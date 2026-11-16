"""The measurement standard of the methodology plan, section 2, in code.

    q          = -log10(error + 1e-8)          per run          (2.1)
    per-function median of q                   per (arm, f)     (2.1)
    z_f        = (q_arm,f - mu_f) / max(s_f, floor)             (2.2)
    score      = mean over functions of z_f                     (2.2)

**The frozen reference is an artefact, not a computation.** `freeze_reference`
returns a table with a provenance hash; `z_table` refuses a reference whose hash
does not match the one it was asked for. Standardising against whatever REF
happens to be in the current directory is how earlier results silently change
when later arms are added -- the failure section 2.2 exists to prevent.

**One table per dimension.** mu_f and s_f are properties of a (function,
dimension) pair, so the frozen table carries its dimension and `z_table` refuses
to mix. Evaluating at d = 20, 30 and 40 means three tables.

Tests: Wilcoxon signed-rank over functions paired against REF (primary), the
sign test alongside as a distribution-free floor, Benjamini-Hochberg for
screening at q = 0.10, Holm-Bonferroni for confirmation at alpha = 0.05, and a
bootstrap CI on the mean z. Effect size is always reported with the p-value.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

ERROR_FLOOR = 1e-8          # CEC'13's "solved" threshold, and de-rl2's convention
S_FLOOR = 0.05              # keeps an unusually consistent function from dominating


def q_score(error) -> np.ndarray:
    """The primary quantity.  Higher is better."""
    e = np.asarray(error, dtype=float)
    return -np.log10(np.maximum(e, 0.0) + ERROR_FLOOR)


def per_function(df: pd.DataFrame) -> pd.DataFrame:
    """Median q per (arm, function).  Median, not mean: restart optimizers
    produce occasional catastrophic runs whose mean is uninformative."""
    d = df.copy()
    d["q"] = q_score(d["error"])
    out = (d.groupby(["arm", "function_id"])
             .agg(q_median=("q", "median"), q_mean=("q", "mean"),
                  q_sd=("q", "std"), n_seeds=("seed", "nunique"),
                  error_median=("error", "median"))
             .reset_index())
    return out


# ------------------------------------------------------------ frozen reference

@dataclass(frozen=True)
class FrozenReference:
    arm: str
    dimension: int
    suite: str
    n_seeds: int
    mu: dict          # function_id -> MEDIAN of q over seeds (see freeze_reference)
    sd: dict          # function_id -> sd of q over seeds
    provenance: str   # sha256 of the content above
    # A caveat travelling WITH the table, deliberately outside the hash: a
    # clean re-run producing identical (mu, sd) must hash the same, or the
    # refusal in `z_table` fires on a correct reproduction. Use it to say what
    # a reader of this table needs to know and cannot see in the numbers --
    # above all, "the data is verified but its provenance is not".
    note: str = ""

    def to_json(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2, sort_keys=True))

    @classmethod
    def from_json(cls, path):
        d = json.loads(Path(path).read_text())
        return cls(**{k: v for k, v in d.items()
                      if k in cls.__dataclass_fields__})

    @property
    def functions(self):
        return sorted(self.mu)


MIN_SEEDS_FOR_SD = 3


def freeze_reference(df: pd.DataFrame, arm: str, dimension: int,
                     suite: str = "", min_seeds: int = MIN_SEEDS_FOR_SD) -> FrozenReference:
    """Compute (mu_f, s_f) once, with a hash, and never again.

    `mu_f` IS THE MEDIAN, NOT THE MEAN.  Section 2.1 chose the median as the
    per-function statistic because restart optimizers produce occasional
    catastrophic runs whose mean is uninformative -- and then `z_table` compares
    the arm's MEDIAN q against this table.  Freezing a mean here compared a
    median with a mean, so the reference did not score 0 against itself: measured
    at +0.094 mean z on the real d = 20 BBOB arm, a floor under every comparison
    that moves in whichever direction flatters the heavier failure tail.  Like
    against like.

    `s_f` stays the SD, which is what a z-score divides by, and a function with
    too few seeds to estimate one is REFUSED rather than given `sd = 0`: NaN
    filled with 0 lands on `S_FLOOR`, i.e. the maximum possible leverage (20
    sigma per decade), handed to the least-measured function in the suite.
    """
    d = df[(df["arm"] == arm) & (df["dimension"] == dimension)].copy()
    if d.empty:
        raise ValueError(f"no records for arm {arm!r} at d={dimension}")
    d["q"] = q_score(d["error"])
    counts = d.groupby("function_id")["seed"].nunique()
    thin = counts[counts < int(min_seeds)]
    if not thin.empty:
        raise ValueError(
            f"{len(thin)} function(s) have fewer than {min_seeds} seeds and "
            f"cannot support an s_f: {dict(thin)}. A frozen reference built on "
            "them gives the least-measured function the largest leverage in the "
            "whole campaign. Finish the arm, or pass min_seeds= deliberately.")
    g = d.groupby("function_id")["q"]
    mu = {k: float(v) for k, v in g.median().items()}
    sd = {k: float(v) for k, v in g.std(ddof=1).fillna(0.0).items()}
    body = json.dumps({"arm": arm, "dimension": dimension, "suite": suite,
                       "mu": mu, "sd": sd}, sort_keys=True).encode()
    return FrozenReference(arm=arm, dimension=int(dimension), suite=suite,
                           n_seeds=int(d.groupby("function_id")["seed"].nunique().min()),
                           mu=mu, sd=sd,
                           provenance=hashlib.sha256(body).hexdigest())


def z_table(df: pd.DataFrame, ref: FrozenReference,
            expect_provenance: str | None = None) -> pd.DataFrame:
    """z_f per (arm, function), against the frozen reference."""
    if expect_provenance is not None and ref.provenance != expect_provenance:
        raise ValueError(
            f"frozen reference hash {ref.provenance[:12]} != expected "
            f"{expect_provenance[:12]}. Refusing: a z-score against a reference "
            "that has moved is not comparable to earlier results.")
    wrong_d = set(df["dimension"].dropna().unique()) - {ref.dimension}
    if wrong_d:
        raise ValueError(f"records at d={sorted(wrong_d)} against a d={ref.dimension} "
                         "reference; mu_f and s_f are per-dimension.")
    pf = per_function(df)
    pf = pf[pf["function_id"].isin(ref.mu)].copy()
    pf["mu_f"] = pf["function_id"].map(ref.mu)
    pf["s_f"] = pf["function_id"].map(ref.sd)
    pf["z"] = (pf["q_median"] - pf["mu_f"]) / np.maximum(pf["s_f"], S_FLOOR)
    sat = set(saturated(ref))
    pf["saturated"] = pf["function_id"].isin(sat)
    return pf


# ------------------------------------------------------- saturated functions

Q_CEILING = 8.0          # q = -log10(error + 1e-8) can never exceed this


def near_ceiling(ref: FrozenReference, within: float = 0.5) -> list:
    """Functions with almost no headroom left, saturated or not.

    `saturated` requires `sd <= tol`, which is STRICTER than "solved on every
    seed": a function the reference solves on 24 of 25 seeds comes back at
    mu = 7.988, sd = 0.060, so it is not saturated -- yet it still carries 16.6
    sigma per decade and cannot be improved on by more than 0.012 q. Those are
    the functions that need watching for the same reason the saturated ones do,
    and they were falling through every check built for them.
    """
    return [f for f in sorted(ref.mu, key=lambda x: (len(x), x))
            if ref.mu[f] >= Q_CEILING - within]


def saturated(ref: FrozenReference, tol: float = 1e-3) -> list:
    """Functions the reference SOLVES on every seed -- where z is one-sided.

    Found 2026-09-16 on the d = 20 BBOB reference: five of twenty-four functions
    (sphere, separable and rotated ellipsoid, linear slope, discus) come back at
    q = 8.000000 on all 25 seeds, because `q = -log10(error + 1e-8)` is capped
    at 8 and REF reaches the floor.  Two things follow, and the second is worse
    than the first:

      * **No arm can ever show an improvement there.**  z <= 0 by construction
        on 21% of the function set, so the aggregate has a one-sided ceiling.
      * **Their leverage is enormous.**  s_f is ~1e-7 or exactly 0, so `S_FLOOR`
        governs and one decade of loss is 20 sigma.  Averaged over 24 functions
        that is **0.83 sigma of mean z from a single function** -- larger than
        the whole MDE at n = 24 (0.57).  An arm that is genuinely better
        everywhere but gives up 1e-6 on the sphere reads as worse overall.

    This is the failure the frozen reference was meant to prevent, arriving from
    the opposite direction to the one the plan anticipated: `S_FLOOR` was put
    there to stop an unusually CONSISTENT function from dominating the mean, and
    on a saturated function it is what creates the domination.

    A saturated function still carries information -- it just is not the sort
    that averages.  Report it as a solved-rate, not as a z.
    """
    return [f for f in sorted(ref.mu, key=lambda x: (len(x), x))
            if ref.mu[f] >= Q_CEILING - tol and ref.sd[f] <= tol]


def leverage(ref: FrozenReference, n_analysed: int | None = None) -> pd.DataFrame:
    """How far one decade on each function moves the mean z over all of them.

    The number to read against `mde(n)`: any function whose leverage exceeds the
    MDE can outvote a real effect measured across the whole suite.

    `n_analysed` is the number of functions ACTUALLY in the comparison, which is
    not `len(ref.mu)` when coverage is ragged.  Dividing by the reference's count
    understates both the leverage and the MDE, and the `outvotes_mde` flag that
    compares them is then ANTI-conservative: at s_f = 0.10 with 6 of 24 functions
    present it reports False where the truth is True.
    """
    fs = sorted(ref.mu, key=lambda x: (len(x), x))
    n = int(n_analysed) if n_analysed else len(fs)
    s_used = np.array([max(ref.sd[f], S_FLOOR) for f in fs])
    out = pd.DataFrame({"function_id": fs, "mu_f": [ref.mu[f] for f in fs],
                        "s_f": [ref.sd[f] for f in fs], "s_used": s_used,
                        "z_per_decade": 1.0 / s_used})
    out["mean_z_per_decade"] = out["z_per_decade"] / n
    out["saturated"] = out["function_id"].isin(set(saturated(ref)))
    out["outvotes_mde"] = out["mean_z_per_decade"] > mde(n)
    return out.sort_values("mean_z_per_decade", ascending=False).reset_index(drop=True)


def solved_rate(df: pd.DataFrame, functions=None, floor: float = 1e-8,
                ref: "FrozenReference | None" = None) -> pd.DataFrame:
    """How often each arm reaches the solved floor, and how far it actually got.

    THE RATE ALONE IS NOT A DETERIORATION CHECK, which is what it was being used
    as.  `saturated` needs mu >= 8 - 1e-3, i.e. error <= 2.3e-11, while "solved"
    means error <= 1e-8 -- a factor of ~430.  An arm landing anywhere in between
    counts as solved on every run while costing up to -6.0 z:

        error = 1e-09   solved   z = -0.83
        error = 5e-09   solved   z = -3.52
        error = 1e-08   solved   z = -6.02

    So an arm 9e-9 worse on all five saturated functions printed a solved-rate of
    1.00 everywhere, no deterioration line at all, and a headline mean z of
    -0.67 with nothing in the report to explain it.  `median_error` and `z` are
    therefore reported beside the rate, and `degraded` marks any cell whose z is
    materially below the reference -- which is the column the ruling of
    2026-09-16 actually asked for.
    """
    d = df.copy()
    if functions is not None:
        d = d[d["function_id"].isin(set(functions))]
    if d.empty:
        return pd.DataFrame(columns=["arm", "function_id", "solved", "runs",
                                     "rate", "median_error", "z", "degraded"])
    d["ok"] = d["error"].fillna(np.inf) <= floor
    g = (d.groupby(["arm", "function_id"])
           .agg(solved=("ok", "sum"), runs=("ok", "size"),
                median_error=("error", "median"))
           .reset_index())
    g["rate"] = g["solved"] / g["runs"]
    if ref is not None:
        q = -np.log10(np.maximum(g["median_error"].to_numpy(), 0.0) + 1e-8)
        mu = g["function_id"].map(ref.mu)
        s = np.maximum(g["function_id"].map(ref.sd).astype(float), S_FLOOR)
        g["z"] = (q - mu) / s
        g["degraded"] = g["z"] < -0.5
    return g[["arm", "function_id", "solved", "runs", "rate", "median_error"]
             + (["z", "degraded"] if ref is not None else [])]


def scores(zt: pd.DataFrame, exclude_saturated: bool = False) -> pd.DataFrame:
    """Primary score: mean z over functions, per arm.

    RULED 2026-09-16 by Antonio: **keep every benchmark function**, on both
    suites, and do not drop the ones the reference already solves to optimality.
    The reasoning is that the adaptive method SHOULD go on solving them, and a
    deterioration there is a result worth seeing -- possibly an acceptable one,
    if it buys a meaningful gain on three or four harder multimodal functions.
    Removing them would hide exactly the trade-off No Free Lunch predicts.

    So `exclude_saturated` defaults to False.  It stays available because the
    saturated functions really do carry ~0.83 sigma of one-sided leverage each
    (see `saturated`), and being able to ask "was this result driven by the
    sphere?" is worth a keyword argument.  The report prints both figures and
    names the saturated functions either way.

    Read `mean_z` as a DESCRIPTIVE effect size, not as the test.  The tests in
    `paired_vs_reference` are rank-based over functions and are therefore immune
    to a single function's leverage: one saturated function going wrong is one
    loss out of n, not a 1.67 sigma pull on the aggregate.
    """
    z = zt
    if exclude_saturated and "saturated" in zt.columns:
        z = zt[~zt["saturated"]]
    if z.empty:
        return pd.DataFrame(columns=["arm", "mean_z", "median_z", "n_functions"])
    return (z.groupby("arm")
             .agg(mean_z=("z", "mean"), median_z=("z", "median"),
                  n_functions=("function_id", "nunique"))
             .sort_values("mean_z", ascending=False).reset_index())


# ------------------------------------------------------------------- testing

def paired_vs_reference(zt: pd.DataFrame, reference_arm: str,
                        exclude_saturated: bool = False) -> pd.DataFrame:
    """Wilcoxon + sign test over FUNCTIONS, paired against the reference arm.

    The unit is the function, not the seed (section 2.3).  Seeds sharpen each
    function's estimate; they do not increase the sample size of this test.

    Every function is kept (ruled 2026-09-16; see `scores`).  These tests are
    the right place for that ruling to land: being rank-based, they are immune
    to the leverage that makes `mean_z` fragile, and a function the reference
    solves contributes an honest tie rather than a 20 sigma outlier.  `ties` is
    reported separately from `wins` and `losses` precisely so a reader can see
    how much of the suite was already at the floor.
    """
    if exclude_saturated and "saturated" in zt.columns:
        zt = zt[~zt["saturated"]]
    if zt.empty:
        return pd.DataFrame(columns=["arm", "n_functions", "wins", "ties",
                                     "losses", "mean_z", "ci_lo", "ci_hi",
                                     "p_wilcoxon", "p_sign"])
    # EVERYTHING IN ONE ROW COMES FROM ONE SET OF FUNCTIONS.  This used to pivot
    # for the test but take `mean_z` and the CI from the arm's own unfiltered
    # rows.  Those sets differ exactly when the REFERENCE is missing a function
    # -- which is the common case, because REF owns the expensive functions whose
    # jobs die -- and the row then read "won 4 of 4, mean z -3.89", with a CI
    # excluding the true +0.73.  A table that contradicts itself is worse than a
    # missing one.
    zwide = zt.pivot(index="function_id", columns="arm", values="z")
    if reference_arm not in zwide.columns:
        raise ValueError(f"reference arm {reference_arm!r} not in the z-table")
    out = []
    for arm in zwide.columns:
        if arm == reference_arm:
            continue
        pair = zwide[[arm, reference_arm]].dropna()
        a, b = pair[arm].to_numpy(), pair[reference_arm].to_numpy()
        n = len(a)
        if n == 0:
            continue
        wins = int((a > b).sum())
        ties = int((a == b).sum())
        # WILCOXON ON z, NOT ON q.  Signed-rank ranks the MAGNITUDES of the
        # paired differences, and z rescales each function by 1/max(s_f,
        # S_FLOOR) -- so ranking dq and ranking dz are different tests.  Running
        # it on q while reporting the effect size in sigma produced a
        # significant p next to a negative effect: p = 0.013 on q against
        # p = 0.303 on z, mean dz = -0.72.  The sign test is unaffected (z is
        # increasing in q for a fixed function) but Wilcoxon is the primary
        # test, and its p-values feed BH and Holm.
        try:
            _, p_w = sps.wilcoxon(a, b, zero_method="wilcox")
        except ValueError:                 # all differences zero
            p_w = 1.0
        eff = n - ties
        p_sign = (sps.binomtest(wins, eff, 0.5).pvalue if eff else 1.0)
        diff = a - b                       # z of the arm relative to reference
        lo, hi = bootstrap_ci(diff)
        out.append(dict(arm=arm, n_functions=n, wins=wins, ties=ties,
                        losses=n - wins - ties, mean_z=float(diff.mean()),
                        ci_lo=lo, ci_hi=hi, p_wilcoxon=float(p_w),
                        p_sign=float(p_sign)))
    if not out:
        # Only the reference arm is present.  An empty frame with no COLUMNS
        # raises on sort, which turns "nothing to compare yet" into a crash --
        # and the first report of a campaign is always exactly that case.
        return pd.DataFrame(columns=["arm", "n_functions", "wins", "ties",
                                     "losses", "mean_z", "ci_lo", "ci_hi",
                                     "p_wilcoxon", "p_sign"])
    return pd.DataFrame(out).sort_values("mean_z", ascending=False).reset_index(drop=True)


def bootstrap_ci(values, alpha=0.05, n_boot=10_000, seed=0):
    """Percentile bootstrap CI on the mean, resampling FUNCTIONS."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


def holm(pvalues: dict, alpha=0.05) -> pd.DataFrame:
    """Holm-Bonferroni: family-wise control, for CONFIRMATION (section 2.5)."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = [], 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(running, (m - i) * p))
        running = adj
        out.append(dict(key=k, p_raw=p, p_adj=adj, significant=adj < alpha))
    return pd.DataFrame(out)


def benjamini_hochberg(pvalues: dict, q=0.10) -> pd.DataFrame:
    """BH FDR: for SCREENING (section 2.5).  A screen should accept some false
    discoveries; confirmation removes them."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, prev = [], 1.0
    for i in range(m - 1, -1, -1):
        k, p = items[i]
        prev = min(prev, p * m / (i + 1))
        adj.append(dict(key=k, p_raw=p, q_adj=min(1.0, prev), significant=prev <= q))
    return pd.DataFrame(adj[::-1])


def mde(n_functions: int, power=0.8, alpha=0.05) -> float:
    """Smallest reliably detectable paired effect, in SDs -- section 2.3's table.

    Normal approximation to the paired t-test, which is what produced 0.85 at
    n = 11 and 0.53 at n = 28.
    """
    z_a = sps.norm.ppf(1 - alpha / 2)
    z_b = sps.norm.ppf(power)
    return float((z_a + z_b) / np.sqrt(n_functions))


# ------------------------------------------------- Stage 1: oracle and subset

# The backend the CAMPAIGN runs on.  `NumpyCMAES` is the second implementation of
# the seam, kept for the M8 comparison; it is not something the controller can
# choose at run time.  `design.REF_BACKEND` must agree, and a test asserts it.
PRODUCTION_BACKEND = "PyCMAAdapter"


def static_oracle(df: pd.DataFrame, *, split_seed: int = 0,
                  exclude=(), backend: str | None = PRODUCTION_BACKEND) -> pd.DataFrame:
    """The C06-equivalent bar: the best FIXED configuration, per function.

    This is the baseline the learned controller has to beat, and it is a hard
    one on purpose: it is allowed to pick a different configuration for every
    function, which is precisely the per-function adaptation the controller is
    supposed to provide.  Beating a single constant is not the claim.

    HINDSIGHT IS THE TRAP.  Picking the best arm per function and then reporting
    that same arm's score is picking the maximum of many noisy estimates and
    calling it performance: with 200 cells and 25 seeds the winner on a function
    is often the luckiest cell, not the best one.  That inflates the oracle --
    and since the oracle is the bar, an inflated oracle makes the controller
    look worse than it is, in a way no amount of seeds on the CONTROLLER side
    fixes.

    So the honest oracle uses a **seed split**: choose the arm on one half of
    the seeds, score it on the other half.  The selection and the estimate then
    come from disjoint data.  `q_naive` is reported alongside because the
    published C06-style numbers are computed that way, and the GAP between them
    is the selection bias, which is worth seeing rather than arguing about.

    RESTRICTED TO THE PRODUCTION BACKEND (ruled 2026-09-23).  The oracle is the
    bar the CONTROLLER must clear, and the controller runs on pycma; it cannot
    swap in another CMA-ES implementation mid-episode.  Left unrestricted, the
    first pilot's oracle picked `m8_NumpyCMAES_sbf0p04` on 9 of 28 functions --
    a real M8 finding (a weaker local optimizer wins small amounts on multimodal
    functions and loses ~11 decades on the ill-conditioned ones) but not a
    configuration the controller could have chosen.  Pass `backend=None` to
    include every backend, which is what the M8 block's own analysis wants.
    """
    d = df[~df["arm"].isin(set(exclude))].copy()
    if backend is not None and "backend" in d.columns:
        present = sorted(set(d["backend"].dropna()))
        d = d[d["backend"] == backend]
        if d.empty and present:
            # Never return an empty answer to a question that had data: the
            # caller would read "no disagreement" or "no oracle" as a finding.
            raise ValueError(
                f"no rows on backend {backend!r}; the records carry {present}. "
                "Pass backend=None to analyse across backends deliberately.")
    d["q"] = q_score(d["error"])
    rows = []
    for fid, g in d.groupby("function_id"):
        # A PER-FUNCTION RNG, not one shared generator advanced through the
        # loop.  Sharing it made every function's split depend on how many
        # functions preceded it -- and the `len(seeds) < 4` branch below does not
        # consume the generator, so adding or removing one thin function
        # reshuffled the split of every function after it.  `split_seed` has to
        # pin what its name says it pins.
        rng = np.random.default_rng(
            [int(split_seed), int(hashlib.sha256(str(fid).encode()).hexdigest()[:8], 16)])
        seeds = np.sort(g["seed"].unique())
        # ONE ARM SET FOR BOTH FIGURES.  `q_naive` used to range over every arm
        # on the function while `best` was restricted to arms present in both
        # halves -- so an arm whose few finished seeds all landed in the pick
        # half was structurally ineligible to be chosen yet still competed for
        # naive.max().  That manufactured 4.96 decades of "selection bias" out
        # of nothing.
        if len(seeds) < 4:
            byarm = g.groupby("arm")["q"].median()
            best = byarm.idxmax()
            rows.append({"function_id": fid, "arm": best,
                         "q_oracle": float(byarm.max()), "q_naive": float(byarm.max()),
                         "split": False, "n_arms": int(g["arm"].nunique())})
            continue
        pick = set(rng.permutation(seeds)[: len(seeds) // 2].tolist())
        sel = g[g["seed"].isin(pick)].groupby("arm")["q"].median()
        hold = g[~g["seed"].isin(pick)].groupby("arm")["q"].median()
        common = sel.index.intersection(hold.index)
        if len(common) == 0:
            continue
        best = sel.loc[common].idxmax()
        naive = g[g["arm"].isin(set(common))].groupby("arm")["q"].median()
        rows.append({"function_id": fid, "arm": best,
                     "q_oracle": float(hold.loc[best]),
                     "q_naive": float(naive.max()),
                     "split": True, "n_arms": int(len(common))})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["selection_bias"] = out["q_naive"] - out["q_oracle"]
    return out


def disagreement(df: pd.DataFrame, ref: "FrozenReference | None" = None, *,
                 backend: str | None = PRODUCTION_BACKEND) -> pd.DataFrame:
    """Where the static configurations DISAGREE -- the training-subset criterion.

    A function on which every configuration performs the same teaches a
    controller nothing: there is no decision to learn, and episodes spent there
    are episodes not spent where the decision matters.  The training subset
    should therefore be the functions where the choice of configuration moves
    the result most, not a convenience sample or a spread of names.

    Spread is measured in `q` (decades), and also in z against the frozen
    reference when one is supplied, because a decade is worth a very different
    amount on a function whose seed-to-seed SD is 0.05 than on one where it is
    3.  z is the comparable number; q is the one a reader recognises.

    Same backend restriction as `static_oracle`, and for the same reason: a
    function looks contentious if one arm ran a different CMA-ES implementation,
    but that is not a decision the controller gets to make, so it must not steer
    which functions the controller is trained on.  `backend=None` lifts it.
    """
    d = df.copy()
    if backend is not None and "backend" in d.columns:
        present = sorted(set(d["backend"].dropna()))
        d = d[d["backend"] == backend]
        if d.empty and present:
            # Never return an empty answer to a question that had data: the
            # caller would read "no disagreement" or "no oracle" as a finding.
            raise ValueError(
                f"no rows on backend {backend!r}; the records carry {present}. "
                "Pass backend=None to analyse across backends deliberately.")
    d["q"] = q_score(d["error"])
    pf = d.groupby(["arm", "function_id"])["q"].median().reset_index()

    # SPREAD OVER A COMMON ARM SET.  max-minus-min over whichever arms happen to
    # be present makes a function's rank depend on which of its jobs died: a
    # function whose two expensive arms timed out reports n_arms = 1 and a
    # spread of 0, and sorts LAST -- so the training subset would systematically
    # avoid the functions where the expensive configurations failed, which is
    # backwards from the intent.
    counts = pf.groupby("function_id")["arm"].nunique()
    full = int(counts.max()) if len(counts) else 0
    common = set.intersection(*[set(g["arm"]) for _, g in pf.groupby("function_id")]) \
        if len(counts) else set()
    if common:
        pf = pf[pf["arm"].isin(common)]

    g = pf.groupby("function_id")["q"]
    agg = g.agg(n_arms="size", q_best="max", q_worst="min",
                q_iqr=lambda s: s.quantile(0.75) - s.quantile(0.25)).reset_index()
    agg["q_spread"] = agg["q_best"] - agg["q_worst"]
    agg["arms_on_disk"] = agg["function_id"].map(counts).astype("Int64")
    agg["ragged"] = agg["arms_on_disk"] < full
    out = agg[["function_id", "n_arms", "arms_on_disk", "ragged",
               "q_best", "q_worst", "q_spread", "q_iqr"]]
    if ref is not None:
        # A function ABSENT from the reference used to get `S_FLOOR` -- the
        # smallest divisor on the scale, hence the largest possible z_spread --
        # which sorted unmeasured functions to the top of the very table that
        # picks the RL training subset.  It is excluded instead, and named.
        known = out["function_id"].isin(set(ref.sd))
        missing = sorted(out.loc[~known, "function_id"],
                         key=lambda x: (len(x), x))
        out = out[known].copy()
        s = out["function_id"].map(ref.sd).astype(float).clip(lower=S_FLOOR)
        out["z_spread"] = out["q_spread"].to_numpy() / s.to_numpy()
        out.attrs["not_in_reference"] = missing
        out = out.sort_values("z_spread", ascending=False)
    else:
        out = out.sort_values("q_spread", ascending=False)
    return out.reset_index(drop=True)

