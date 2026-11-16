"""Open-loop replay of learned controllers (analytics paper, rung R3; 2026-11-16).

Labels (never reused for anything else):
  rpmed_<src>    R3a  per-decision median of <src>'s deterministic actions on the extraction band
  rpmedb_<src>   R3a with a budget-fraction clock (UES only; sensitivity check)
  rpyoke_<src>   R3b  yoked replay: test run i replays the full action sequence of extraction run
                      i mod n of <src>_stoch (the sampled policy)
  rpmean_<src>   R1'  the time-average of <src>'s deterministic actions, held constant
<src> is a deterministic RL label of the same cell (e.g. ppo_res_e10_s3_tf, ppo_g12_s3).
"""
PREFIXES = ("rpmed", "rpmedb", "rpyoke", "rpmean")


def parse(label):
    """(kind, source label) for a replay label, else None."""
    head, sep, src = str(label).partition("_")
    if sep and head in PREFIXES and src:
        return head, src
    return None


def is_replay(label):
    return parse(label) is not None
