"""python -m mhrl.status  — quick overview of the queue and the portfolio."""
import collections
import json

from . import jobqueue as queue
from .config import RESULTS, STATE


def main():
    queue.ingest_inbox()
    jobs = queue.all_jobs()
    c = collections.Counter(j["status"] for j in jobs)
    print("jobs:", dict(c))
    hb = STATE / "heartbeat.json"
    if hb.exists():
        print("daemon heartbeat:", json.loads(hb.read_text()))
    for j in jobs:
        if j["status"] in ("running", "failed"):
            print(f"  {j['status']:8s} {j['key']}  {j['message'] or ''}")
    nxt = [j["key"] for j in jobs if j["status"] == "pending"][:5]
    if nxt:
        print("next up:", *nxt, sep="\n  ")
    pm = RESULTS / "portfolio.md"
    if pm.exists():
        print()
        print(pm.read_text())


if __name__ == "__main__":
    main()
