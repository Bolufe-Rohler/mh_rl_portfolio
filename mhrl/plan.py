"""Generate inbox files for the standard per-cell pipeline:

    eval/default  ->  tune_static -> eval/static  ->  train_rl/<variant> -> eval/<variant>

usage:  python -m mhrl.plan --algo lshade --dim 20 --fids 15 21 24 --priority 100 \
            --variant ppo_lstm --timesteps 1000000 --name 010_pilot
"""
import argparse
import json

from .config import INBOX


def cell_jobs(algo, fid, dim, priority, variant, timesteps, hyperparams=None):
    base = f"{algo}/f{fid:02d}/d{dim}"
    p = {"algo": algo, "fid": fid, "dim": dim}
    train = {**p, "variant": variant, "timesteps": timesteps}
    if hyperparams:
        train["hyperparams"] = hyperparams
    return [
        {"key": f"{base}/eval/default", "kind": "eval", "params": {**p, "label": "default"},
         "priority": priority + 2},
        {"key": f"{base}/tune_static", "kind": "tune_static", "params": p,
         "priority": priority + 2},
        {"key": f"{base}/eval/static", "kind": "eval", "params": {**p, "label": "static"},
         "depends": [f"{base}/tune_static"], "priority": priority + 2},
        {"key": f"{base}/train/{variant}", "kind": "train_rl", "params": train,
         "priority": priority},
        {"key": f"{base}/eval/{variant}", "kind": "eval", "params": {**p, "label": variant},
         "depends": [f"{base}/train/{variant}"], "priority": priority + 1},
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", default="lshade")
    ap.add_argument("--dim", type=int, default=20)
    ap.add_argument("--fids", type=int, nargs="+", required=True)
    ap.add_argument("--priority", type=int, default=50)
    ap.add_argument("--variant", default="ppo_lstm")
    ap.add_argument("--timesteps", type=int, default=1_000_000)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    jobs = []
    for fid in a.fids:
        jobs += cell_jobs(a.algo, fid, a.dim, a.priority, a.variant, a.timesteps)
    (INBOX / f"{a.name}.json").write_text(json.dumps({"jobs": jobs}, indent=1))
    print(f"wrote {len(jobs)} jobs to inbox/{a.name}.json")


if __name__ == "__main__":
    main()
