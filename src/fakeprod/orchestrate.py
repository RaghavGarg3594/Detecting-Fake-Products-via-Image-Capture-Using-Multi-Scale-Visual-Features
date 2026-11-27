"""Detached, resumable pipeline orchestrator.

Runs the stages listed in configs/pipeline_stages.json one after another. A stage that exits with
code 0 gets results/_state/<name>.done and is never re-run; a failed stage gets <name>.failed and
is retried once on the next pass. The stage file is re-read after every stage, so new stages can be
appended while the orchestrator runs; when nothing is left it keeps polling for up to IDLE_HOURS.
A lock file prevents two orchestrators running at once.

Launch detached (survives the terminal / Claude session):
  powershell Start-Process -WindowStyle Hidden -FilePath .venv\\Scripts\\python.exe \
      -ArgumentList '-m','src.fakeprod.orchestrate' -WorkingDirectory <repo>
Re-running the same command after a crash or reboot resumes from the first unfinished stage.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime

from .common import ROOT

import argparse

_ap = argparse.ArgumentParser()
_ap.add_argument("--lane", default="main")
_ARGS, _ = _ap.parse_known_args()
LANE = _ARGS.lane
STAGES = ROOT / "configs" / ("pipeline_stages.json" if LANE == "main" else f"pipeline_stages_{LANE}.json")
STATE = ROOT / "results" / "_state"
LOGS = ROOT / "logs"
LOCK = STATE / ("orchestrator.lock" if LANE == "main" else f"orchestrator_{LANE}.lock")
IDLE_HOURS = 14


def log(msg):
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}"
    with open(LOGS / "orchestrator.log", "a", encoding="utf-8") as f:
        f.write(f"[{LANE}] " + line + "\n")


def pid_alive(pid):
    try:
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True).stdout
        return str(pid) in out
    except Exception:
        return False


def main():
    STATE.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    if LOCK.exists():
        old = LOCK.read_text().strip()
        if old.isdigit() and pid_alive(int(old)) and int(old) != os.getpid():
            print(f"orchestrator already running (pid {old})")
            return
    LOCK.write_text(str(os.getpid()))
    log(f"orchestrator started pid={os.getpid()}")
    idle_since = None
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONWARNINGS="ignore")
    try:
        while True:
            stages = json.load(open(STAGES))
            todo = None
            for s in stages:
                n = s["name"]
                if (STATE / f"{n}.done").exists():
                    continue
                fails = int((STATE / f"{n}.failed").read_text()) if (STATE / f"{n}.failed").exists() else 0
                if fails >= s.get("retries", 1) + 1:
                    continue
                todo = s
                break
            if todo is None:
                idle_since = idle_since or time.time()
                if time.time() - idle_since > IDLE_HOURS * 3600:
                    log("idle limit reached, exiting")
                    break
                time.sleep(60)
                continue
            idle_since = None
            n = todo["name"]
            cmd = [sys.executable, "-W", "ignore"] + todo["cmd"]
            log(f"START {n}: {' '.join(todo['cmd'])}")
            t0 = time.time()
            with open(LOGS / f"stage_{n}.log", "a", encoding="utf-8") as lf:
                lf.write(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} {' '.join(todo['cmd'])}\n")
                lf.flush()
                rc = subprocess.run(cmd, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT, env=env).returncode
            dt = (time.time() - t0) / 60
            if rc == 0:
                (STATE / f"{n}.done").write_text(f"{datetime.now():%Y-%m-%d %H:%M:%S} {dt:.1f} min")
                log(f"DONE  {n} ({dt:.1f} min)")
            else:
                f = STATE / f"{n}.failed"
                k = int(f.read_text()) + 1 if f.exists() else 1
                f.write_text(str(k))
                log(f"FAIL  {n} rc={rc} attempt={k} ({dt:.1f} min)")
    finally:
        if LOCK.exists() and LOCK.read_text().strip() == str(os.getpid()):
            LOCK.unlink()
        log("orchestrator stopped")


if __name__ == "__main__":
    main()
