"""The long-running worker. Start with ./start.sh (or the systemd service).

Loop: pick up inbox files -> run the next runnable job in a fresh subprocess
(so code updates take effect from the next job) -> repeat. Interrupted jobs are
re-queued on restart; RL training resumes from its last checkpoint.
"""
import csv
import json
import os
import signal
import subprocess
import sys
import time

from . import jobqueue as queue
from .config import LOGS, RESULTS, ROOT, STATE, settings

_child = None
_stop = False


# Wall-clock limit per job kind, in hours (added 2026-11-02 after a job ran 11+ h).
# Override in settings.json: {"job_timeout_hours": {"eval": 3, ...}}. A job that hits
# its limit is killed (whole process group, incl. pool workers) and marked failed.
TIMEOUT_HOURS = {"eval": 3, "tune_static": 4, "tune_schedule": 6, "train_rl": 12,
                 "train_ues": 12, "default": 12}


def _kill_child(sig=signal.SIGTERM):
    if _child is not None and _child.poll() is None:
        try:
            os.killpg(_child.pid, sig)
        except (ProcessLookupError, PermissionError):
            _child.send_signal(sig)


def _handle(sig, frame):
    global _stop
    _stop = True
    _kill_child()


def write_heartbeat(current=None, job_started=None):
    hb = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "pid": os.getpid(), "current": current}
    if job_started is not None:
        hb["job_started"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(job_started))
        hb["job_elapsed_min"] = round((time.time() - job_started) / 60, 1)
    (STATE / "heartbeat.json").write_text(json.dumps(hb))


def write_status(current=None):
    jobs = queue.all_jobs()
    with open(RESULTS / "queue_status.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["key", "kind", "status", "priority", "attempts", "started", "finished",
                    "message"])
        for j in jobs:
            fmt = lambda t: time.strftime("%Y-%m-%d %H:%M", time.localtime(t)) if t else ""
            w.writerow([j["key"], j["kind"], j["status"], j["priority"], j["attempts"],
                        fmt(j["started"]), fmt(j["finished"]), (j["message"] or "")[:300]])
    write_heartbeat(current)


def main():
    global _child
    import fcntl
    lock = open(STATE / "daemon.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("[daemon] another daemon is already running; exiting", flush=True)
        return
    (STATE / "daemon.pid").write_text(str(os.getpid()))
    signal.signal(signal.SIGTERM, _handle)
    signal.signal(signal.SIGINT, _handle)
    queue.reset_running()
    print(f"[daemon] started pid={os.getpid()} root={ROOT}", flush=True)
    while not _stop:
        s = settings()
        n = queue.ingest_inbox()
        if n:
            print(f"[daemon] ingested {n} jobs", flush=True)
        job = queue.next_job()
        if job is None:
            write_status()
            if "--exit-when-idle" in sys.argv:
                break
            for _ in range(s["poll_seconds"]):
                if _stop:
                    break
                time.sleep(1)
            continue
        key = job["key"]
        queue.mark(key, "running")
        write_status(key)
        log = LOGS / (key.replace("/", "__") + ".log")
        print(f"[daemon] {time.strftime('%H:%M:%S')} start {key}", flush=True)
        t0 = time.time()
        with open(log, "a") as lf:
            lf.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} attempt "
                     f"{job['attempts'] + 1} =====\n")
            lf.flush()
            _child = subprocess.Popen([sys.executable, "-m", "mhrl.run_job", key],
                                      cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT,
                                      start_new_session=True)
            limits = dict(TIMEOUT_HOURS)
            limits.update(s.get("job_timeout_hours", {}) or {})
            limit = 3600.0 * float(limits.get(job["kind"], limits["default"]))
            timed_out = False
            while True:
                try:
                    rc = _child.wait(timeout=60)
                    break
                except subprocess.TimeoutExpired:
                    write_heartbeat(key, t0)  # the heartbeat now ticks while a job runs
                    if time.time() - t0 > limit and not _stop:
                        timed_out = True
                        _kill_child(signal.SIGTERM)
                        try:
                            rc = _child.wait(timeout=30)
                        except subprocess.TimeoutExpired:
                            _kill_child(signal.SIGKILL)
                            rc = _child.wait()
                        lf.write(f"\n[daemon] killed: wall-clock limit {limit / 3600:.2g} h\n")
                        break
            _child = None
        if _stop:
            queue.mark(key, "pending", "interrupted")
            break
        if timed_out:
            queue.mark(key, "failed", f"timeout after {limit / 3600:.2g} h, see logs/{log.name}")
            print(f"[daemon] TIMEOUT {key} after {time.time() - t0:.0f}s -> failed", flush=True)
        elif rc == 0:
            msg = (STATE / "last_message.txt").read_text() if (STATE / "last_message.txt").exists() else ""
            queue.mark(key, "done", msg)
            print(f"[daemon] done  {key} ({time.time() - t0:.0f}s) {msg}", flush=True)
        else:
            j = queue.get(key)
            status = "failed" if j["attempts"] >= s["max_attempts"] else "pending"
            queue.mark(key, status, f"exit code {rc}, see logs/{log.name}")
            print(f"[daemon] FAIL  {key} rc={rc} -> {status}", flush=True)
            time.sleep(5)
        write_status()
    write_status()
    print("[daemon] stopped", flush=True)


if __name__ == "__main__":
    main()
