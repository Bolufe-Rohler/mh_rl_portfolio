"""One command, one document.

The methodology plan calls this the piece that protects the attention budget:
the campaign's bottleneck is the hours available to read and judge results, not
the cores available to produce them, so the pipeline has to hand back a document
rather than a directory of CSVs.

The document always opens with **completeness**, before any statistic. de-rl2's
own campaign report defines its function set as "anything else = missing data",
which is exactly how an 11-function set comes to look like a scientific choice
rather than the record of which jobs finished. Print what is missing first.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from uescmaes_rl import provenance, results, stats


def _table(df: pd.DataFrame, floatfmt="{:.4g}") -> str:
    if df.empty:
        return "_(empty)_\n"
    cols = list(df.columns)
    head = "| " + " | ".join(str(c) for c in cols) + " |"
    rule = "|" + "|".join("---" for _ in cols) + "|"
    lines = [head, rule]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float) and np.isfinite(v):
                cells.append(floatfmt.format(v))
            else:
                cells.append("" if pd.isna(v) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def build(root, reference_arm, *, layout="native", frozen=None,
          expect_provenance=None, title="Campaign report", arms=None,
          suite=None) -> str:
    root = Path(root)
    df = results.load(root, arms=arms, layout=layout)
    if df.empty:
        return f"# {title}\n\nNo records under `{root}`.\n"

    out = [f"# {title}", ""]

    # -- ONE SUITE PER REPORT ----------------------------------------------
    # `function_id` is only meaningful WITHIN a suite: CEC'13 f4 is a rotated
    # discus, BBOB f4 is Buche-Rastrigin.  Nothing downstream carries a suite
    # key -- z, the paired tests, the oracle and the multiplicity correction all
    # join on function_id alone -- so leaving two suites in one frame silently
    # compares unrelated functions.
    #
    # MEASURED 2026-09-22, and it is not subtle: with the CEC'13 reference and
    # the BBOB arms in the same results root, the report announced that
    # `REF_bbob` beat `REF` by +23.85 sigma, p = 0.0039, significant after
    # Holm.  REF_bbob IS REF, run on the other suite.  An arm cannot beat
    # itself; the whole table was CEC'13 functions paired against BBOB ones.
    #
    # The frozen reference declares its own suite, so it decides.  Arms with no
    # rows in that suite are dropped and NAMED, because silently dropping an arm
    # is how a campaign loses a cell without anyone noticing.
    if suite is None and frozen is not None:
        # `frozen` is a FrozenReference or a path to one; both know their suite.
        _ref = (frozen if isinstance(frozen, stats.FrozenReference)
                else stats.FrozenReference.from_json(frozen))
        suite = _ref.suite or None
    if suite is None and df["suite"].nunique() > 1:
        raise ValueError(
            f"{df['suite'].nunique()} suites in {root} ({sorted(df['suite'].unique())}) "
            "and no frozen table to say which one this report is about. "
            "Pass suite= explicitly: function_id does not mean the same thing in two suites.")
    if suite is not None:
        keep = df["suite"] == suite
        dropped = sorted(set(df.loc[~keep, "arm"].unique()) - set(df.loc[keep, "arm"].unique()))
        df = df[keep]
        if df.empty:
            return f"# {title}\n\nNo `{suite}` records under `{root}`.\n"
        out += [f"*Restricted to suite `{suite}`, which the frozen reference defines. "
                f"`function_id` is only comparable within a suite.*", ""]
        if dropped:
            out += [f"**Excluded, no `{suite}` rows:** " + ", ".join(f"`{a}`" for a in dropped)
                    + ". Scoring these against this reference would pair unrelated "
                      "functions that happen to share an id.", ""]

    # -- provenance ---------------------------------------------------------
    metas = {}
    for arm in sorted(df["arm"].unique()):
        m = provenance.load(root / arm)
        if m:
            metas[arm] = m
    if metas:
        prov = pd.DataFrame([
            {"arm": a, "status": m.get("exit_status"), "backend": m.get("backend"),
             "d": m.get("dimension"), "budget": m.get("budget"),
             "shards": (f"{m.get('n_shards_present')}/{m.get('n_shards_expected')}"
                        if m.get("n_shards_present") else ""),
             "commit": (m.get("git_commit") or "")[:8],
             "dirty": m.get("git_dirty"),
             "config_sha": (m.get("config_sha256") or "")[:14]
             if str(m.get("config_sha256", "")).startswith("MIXED")
             else (m.get("config_sha256") or "")[:8]}
            for a, m in metas.items()])
        out += ["## Provenance", "",
                "A run still marked `running` died without writing its finish record; "
                "`dirty` means the working tree had uncommitted changes. For a sharded "
                "arm the status is the WORST of its array tasks, and `shards` is "
                "present/expected.", "",
                _table(prov), ""]
        bad = [a for a, m in metas.items() if m.get("exit_status") != "completed"]
        if bad:
            out += [f"**{len(bad)} arm(s) did not complete:** {', '.join(bad)}.", ""]
            for a in bad:
                rows = provenance.shard_report(root / a)
                dead = [r for r in rows if r.get("exit_status") != "completed"]
                if dead:
                    out += [f"Array tasks of `{a}` to re-queue:", "",
                            _table(pd.DataFrame(dead)), ""]
        short = [a for a, m in metas.items()
                 if m.get("n_shards_present") and isinstance(m.get("n_shards_expected"), int)
                 and m["n_shards_present"] < m["n_shards_expected"]]
        if short:
            out += [f"**{len(short)} arm(s) are missing array tasks entirely** "
                    f"({', '.join(short)}): a task that never started writes no record "
                    "at all, so its functions are absent rather than incomplete.", ""]
        mixed = {a: m["mixed_fields"] for a, m in metas.items()
                 if m.get("mixed_fields")}
        if mixed:
            for a, fields in sorted(mixed.items()):
                att = provenance.attestation(root / a)
                if att and set(fields) <= set(att.get("fields", [])):
                    out += [f"Arm `{a}` has shards that differ on "
                            f"{', '.join(sorted(fields))}, **checked and "
                            f"attested benign** by {att['checked_by']} on "
                            f"{att['attested_at']}:", "",
                            f"> {att['note']}", "",
                            "Read the claim, not the absence of a warning — "
                            "nothing here verified it automatically.", ""]
                    continue
                out += [f"**Arm `{a}` has shards that DISAGREE on "
                        f"{', '.join(sorted(fields))}.** "
                        + "; ".join(f"`{k}`: {v}" for k, v in sorted(fields.items()))
                        + ". The array tasks did not run the same experiment, so "
                        "these rows are not one arm and must not be pooled. A "
                        "differing `git_commit` with a matching `config_sha256` "
                        "is the quiet case: some tasks were re-queued after a "
                        "code change.", ""]
        backends = {m.get("backend") for m in metas.values() if m.get("backend")}
        if len(backends) > 1:
            out += [f"**Mixed backends across arms: {sorted(backends)}.** These are not "
                    "interchangeable; comparisons across them are not valid.", ""]

        # RESULTS WITH NO PROVENANCE RECORD.  Shard ids must be unique within an
        # arm; reusing one silently overwrites the earlier record, which is the
        # very collision sharding exists to prevent, defeated by hand-assigning
        # ids across separate runs.  The records survive (they are append-only)
        # while the metadata describing them does not, so the check is: does the
        # union of every shard's `shard_functions` cover the functions actually
        # on disk?  A function with data and no record cannot be reproduced.
        for arm in sorted(df["arm"].unique()):
            rows = provenance.shard_report(root / arm)
            if not rows:
                continue
            claimed = set()
            for r in rows:
                claimed |= {x for x in (r.get("functions") or "").split(",") if x}
            if not claimed:
                continue
            have = set(df[df["arm"] == arm]["function_id"])
            orphan = sorted(have - claimed, key=lambda x: (len(x), x))
            if orphan:
                out += [f"**Arm `{arm}` has {len(orphan)} function(s) with data "
                        f"but NO provenance record:** "
                        f"{', '.join('f' + f for f in orphan)}. Their records "
                        "were overwritten — shard ids must be unique within an "
                        "arm, and reusing one destroys the earlier metadata "
                        "while leaving its rows on disk. The numbers are still "
                        "there; what produced them is not.", ""]

    # -- completeness -------------------------------------------------------
    comp = results.completeness(df)
    n_seeds = comp["seeds"]
    out += ["## Completeness", "",
            f"{df['arm'].nunique()} arm(s), "
            f"{df['function_id'].nunique()} function(s), "
            f"{len(df):,} evaluation runs. "
            f"Seeds per (arm, function): min {int(n_seeds.min())}, "
            f"max {int(n_seeds.max())}.", ""]
    dupes = results.duplicate_records(root, arms=arms, layout=layout)
    if not dupes.empty:
        disagreeing = dupes[dupes["distinct_errors"] > 1]
        out += [f"**{len(dupes)} (arm, function, seed) cell(s) appear more than "
                "once on disk.** The loader kept the last of each. Records are "
                "append-only and a re-queued array task rewrites what it already "
                "wrote, so this is the documented recovery path leaving a trace — "
                "but where `distinct_errors > 1` the two runs disagreed, which "
                "means the re-run was not the same experiment.", "",
                _table(dupes.head(25)), ""]
        if not disagreeing.empty:
            out += [f"**{len(disagreeing)} of them produced DIFFERENT results "
                    "under the same seed.** A seed that is not reproducible "
                    "breaks the pairing every test here depends on; find out "
                    "what changed between the runs before reading anything "
                    "below.", ""]

    gaps = results.coverage_gaps(df)
    if not gaps.empty:
        out += ["**Ragged coverage — these arms are missing functions entirely.** "
                "The unit of analysis is the function, so each of these is a dropped "
                "data point in every paired test below, not a cosmetic hole.", "",
                _table(gaps), ""]
    ragged = comp[comp["seeds"] != n_seeds.max()]
    if not ragged.empty:
        out += ["**Ragged coverage — these cells have fewer seeds than the rest:**", "",
                _table(ragged), ""]
    nans = comp[comp["nan_errors"] > 0]
    if not nans.empty:
        out += ["**Non-finite errors present:**", "", _table(nans), ""]

    # -- per-function -------------------------------------------------------
    pf = stats.per_function(df)
    wide = pf.pivot(index="function_id", columns="arm", values="error_median").reset_index()
    out += ["## Median error per function", "",
            "`q = -log10(error + 1e-8)`; the statistics below use `q`, this table "
            "shows the raw medians because that is what a reader recognises.", "",
            _table(wide, "{:.4e}"), ""]

    # -- z-scores and tests -------------------------------------------------
    if frozen is not None:
        ref = (frozen if isinstance(frozen, stats.FrozenReference)
               else stats.FrozenReference.from_json(frozen))
        zt = stats.z_table(df, ref, expect_provenance=expect_provenance)
        sat = stats.saturated(ref)
        # n is the number of functions ACTUALLY analysed, not the reference's
        # count: under ragged coverage the two differ, and leverage and MDE
        # computed from the wrong one make `outvotes_mde` anti-conservative.
        n_all = int(zt["function_id"].nunique())
        lev = stats.leverage(ref, n_analysed=n_all)

        out += ["## Score against the frozen reference", "",
                f"Reference `{ref.arm}` at d = {ref.dimension}, "
                f"{ref.n_seeds} seeds, hash `{ref.provenance[:12]}`. "
                "`mu_f` is the MEDIAN of q, matching the arm statistic it is "
                "subtracted from, so the reference scores exactly 0 against "
                "itself. z is standard deviations better than the reference, "
                "per function.", ""]
        if getattr(ref, "note", ""):
            out += [f"> **Caveat carried by the frozen table:** {ref.note}", ""]

        if sat:
            out += [f"### {len(sat)} of {n_all} functions are SATURATED: "
                    f"{', '.join('f' + f for f in sat)}", "",
                    "The reference reaches the solved floor (`error <= 1e-8`, "
                    "`q = 8`) on **every seed** of these. **Ruled 2026-09-16: "
                    "every benchmark function is kept**, on both suites. The "
                    "adaptive method should go on solving these, and a "
                    "deterioration on one is a result worth seeing — possibly "
                    "an acceptable one, if it buys a meaningful gain on harder "
                    "multimodal functions. Dropping them would hide exactly the "
                    "trade-off No Free Lunch predicts.", "",
                    "What to watch for, given that ruling:", "",
                    "* No arm can show an improvement here — z <= 0 by "
                    "construction, so these functions can only ever pull the "
                    "mean down.",
                    f"* Their `s_f` is ~0, so `S_FLOOR = {stats.S_FLOOR}` governs "
                    f"and one decade of loss is {1/stats.S_FLOOR:.0f} sigma — "
                    f"**{1/stats.S_FLOOR/n_all:.2f} sigma of mean z from a single "
                    f"function**, against an MDE of {stats.mde(n_all):.2f} at "
                    f"n = {n_all}.", "",
                    "So read `mean_z` as a descriptive effect size, not as the "
                    "test. **The paired tests below are rank-based and immune to "
                    "this**: a saturated function going wrong is one loss out of "
                    f"{n_all}, not a {1/stats.S_FLOOR/n_all:.2f} sigma pull. The "
                    "solved-rate table is the direct check on whether anything "
                    "deteriorated, and the score excluding them is printed for "
                    "comparison so \"was this driven by the sphere?\" is "
                    "answerable at a glance.", ""]
            watch = sorted(set(sat) | set(stats.near_ceiling(ref)),
                           key=lambda x: (len(x), x))
            sr = stats.solved_rate(df, functions=watch, ref=ref)
            if not sr.empty:
                piv = sr.pivot(index="function_id", columns="arm",
                               values="rate").reset_index()
                zpv = sr.pivot(index="function_id", columns="arm",
                               values="z").reset_index()
                out += ["**Solved rate on the saturated and near-ceiling "
                        "functions** (fraction of runs reaching 1e-8):", "",
                        _table(piv, "{:.2f}"), "",
                        "The rate alone is NOT the deterioration check: "
                        "`saturated` means error <= 2.3e-11 while *solved* means "
                        "error <= 1e-8, a factor of ~430, so an arm can score "
                        "1.00 here while giving up 6 sigma. **z on the same "
                        "functions is the check**:", "",
                        _table(zpv, "{:+.2f}"), ""]
                bad = sr[sr.get("degraded", False) == True]  # noqa: E712
                if not bad.empty:
                    byarm = {}
                    for _, r in bad.iterrows():
                        byarm.setdefault(r["arm"], []).append(
                            f"f{r['function_id']} ({r['z']:+.1f}z)")
                    out += ["**Deterioration on functions the reference "
                            "solves:** "
                            + "; ".join(f"`{a}` on {', '.join(fs)}"
                                        for a, fs in sorted(byarm.items()))
                            + ".", ""]
                else:
                    out += ["No arm degraded materially on these functions "
                            "(every z above -0.5).", ""]

        hot = lev[lev["outvotes_mde"] & ~lev["saturated"]]
        if not hot.empty:
            out += [f"**{len(hot)} further function(s) can outvote the MDE on "
                    "their own** — one decade there moves the mean by more than "
                    "the smallest effect this design can detect. Not a defect, "
                    "but read the per-function z before trusting the mean.", "",
                    _table(hot[["function_id", "s_f", "z_per_decade",
                                "mean_z_per_decade"]]), ""]

        headline = stats.scores(zt, exclude_saturated=False)
        out += [f"### Headline score ({n_all} function(s) analysed"
                + (f" of {len(ref.mu)} in the reference"
                   if n_all != len(ref.mu) else "") + ")", "",
                _table(headline), ""]
        if sat:
            out += [f"### Excluding the {len(sat)} saturated function(s), "
                    "for diagnosis only", "",
                    "Not the published number. A large gap between this and the "
                    "headline means the headline is mostly about the functions "
                    "that were already solved.", "",
                    _table(stats.scores(zt, exclude_saturated=True)), ""]

        zwide = zt.pivot(index="function_id", columns="arm", values="z").reset_index()
        out += ["### z per function", "", _table(zwide, "{:+.2f}"), ""]

        if reference_arm in set(df["arm"]):
            tests = stats.paired_vs_reference(zt, reference_arm)
            # n per arm, not the union across arms: the union overstates n and
            # understates the MDE whenever coverage is ragged.
            n_f = (int(tests["n_functions"].min()) if not tests.empty
                   else int(zt["function_id"].nunique()))
            out += [f"## Paired tests against `{reference_arm}`", "",
                    f"Unit of analysis is the **function** (n = {n_f}), not the seed. "
                    f"Smallest reliably detectable effect at 80% power: "
                    f"**{stats.mde(n_f):.2f} sigma**. Effect sizes are mean z with a "
                    "bootstrap CI over functions.", "",
                    _table(tests), "",
                    "**How to read this (ruled 2026-09-16).** The reference is "
                    "UES-CMA-ES with restarts, already a state-of-the-art "
                    "method, and recent literature on CEC'13-class benchmarks "
                    "reports improvements over such baselines that are usually "
                    "marginal. A consistent gain on the order of 10%, with "
                    "small losses on some functions and larger gains on three "
                    "or four hard multimodal ones, is a strong result — not a "
                    "weak one. No Free Lunch says the trade-off is expected, so "
                    "the `wins`/`ties`/`losses` profile carries as much of the "
                    "finding as the aggregate does. Significance across the "
                    "whole function set is not the standard being applied.", ""]
            pv = dict(zip(tests["arm"], tests["p_wilcoxon"]))
            if pv:
                out += ["### Multiplicity", "",
                        "Screening uses Benjamini-Hochberg at q = 0.10; confirmation "
                        "uses Holm-Bonferroni at alpha = 0.05.", "",
                        "**Benjamini-Hochberg (screening):**", "",
                        _table(stats.benjamini_hochberg(pv)), "",
                        "**Holm-Bonferroni (confirmation):**", "",
                        _table(stats.holm(pv)), ""]
    else:
        out += ["## Score against the frozen reference", "",
                "_No frozen reference supplied._ Build one with "
                "`stats.freeze_reference(...)` and pass `--frozen`; standardising "
                "against whatever is in the current directory makes earlier results "
                "change when later arms are added.", ""]

    return "\n".join(out)


def write(path, *args, **kwargs) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build(*args, **kwargs))
    return path

