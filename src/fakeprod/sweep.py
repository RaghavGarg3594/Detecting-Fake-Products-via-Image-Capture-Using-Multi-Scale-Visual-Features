"""Sequential, resumable runner for fine-tuning jobs.

  python -m src.fakeprod.sweep --plan finetune_screen --brand adidas
A job is skipped if its cfg__/cv__ output already exists, so a sweep can be restarted safely.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time

from .common import RESULTS, ROOT

ARCH_SCREEN = ["mobilenetv3", "effnet_b0", "effnet_b2", "resnet50", "densenet121", "convnext_t",
               "effnetv2_s", "vit_s16", "deit_s", "swin_t", "dinov2_s"]


def job_name(arch, size, variant, person, zooms, loss, seed, tag=""):
    return f"{arch}_{size}_{variant}_{person}_{zooms.replace(',', '-')}_{loss}_s{seed}{tag}"


def plan(name, brand, archs=None, variants=("raw",), seeds=(0,), persons=("raghav", "shashwat"), cv=False,
         size=224, loss="bce", zooms="all"):
    jobs = []
    for arch in archs or ARCH_SCREEN:
        for v in variants:
            for s in seeds:
                for p in persons:
                    jobs.append(dict(brand=brand, person=p, arch=arch, size=size, variant=v, seed=s, cv=cv, loss=loss,
                                     zooms=zooms))
    return jobs


def done(j):
    n = job_name(j["arch"], j["size"], j["variant"], j["person"], j["zooms"], j["loss"], j["seed"])
    d = RESULTS / j["brand"] / "finetune"
    return (d / f"cv__{n}.csv").exists() if j["cv"] else (d / f"cfg__{n}.json").exists()


def run(jobs):
    failed = []
    for k, j in enumerate(jobs):
        if done(j):
            print(f"[{k + 1}/{len(jobs)}] skip {j}", flush=True)
            continue
        cmd = [sys.executable, "-W", "ignore", "-m", "src.fakeprod.finetune", "--brand", j["brand"], "--person",
               j["person"], "--arch", j["arch"], "--size", str(j["size"]), "--variant", j["variant"], "--seed",
               str(j["seed"]), "--loss", j["loss"], "--zooms", j["zooms"]] + (["--cv"] if j["cv"] else [])
        # watchdog: a hung job (e.g. a Windows DataLoader-worker spawn deadlock) is detected when its training log has not
        # been written for STALL_MIN minutes; its whole process tree is killed and the job retried once
        STALL_MIN = 12
        name = job_name(j["arch"], j["size"], j["variant"], j["person"], j["zooms"], j["loss"], j["seed"])
        logf = RESULTS / j["brand"] / "finetune" / f"{name}{'_cv' if j['cv'] else ''}.log"
        for attempt in (1, 2):
            t0 = time.time()
            print(f"[{k + 1}/{len(jobs)}] run (attempt {attempt}) {' '.join(cmd[4:])}", flush=True)
            errf = open(ROOT / "logs" / "sweep_last_stderr.txt", "w")
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=errf, text=True)
            hung = False
            while proc.poll() is None:
                time.sleep(30)
                last = logf.stat().st_mtime if logf.exists() else t0
                if time.time() - max(last, t0) > STALL_MIN * 60:
                    subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
                    hung = True
                    break
            errf.close()
            if hung:
                print(f"   STALLED (no log output for {STALL_MIN} min) - killed process tree", flush=True)
                continue
            if logf.exists():
                print(" | ".join(logf.read_text(errors="ignore").strip().splitlines()[-2:]), flush=True)
            if proc.returncode != 0:
                err_txt = (ROOT / "logs" / "sweep_last_stderr.txt").read_text(errors="ignore")[-2000:]
                print("FAILED: " + err_txt, flush=True)
            print(f"   {time.time() - t0:.0f}s", flush=True)
            if proc.returncode == 0:
                break
        if not done(j):
            failed.append(job_name(j["arch"], j["size"], j["variant"], j["person"], j["zooms"], j["loss"], j["seed"]))
    if failed:
        print("JOBS FAILED:", failed, flush=True)
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--brand", required=True)
    ap.add_argument("--archs", default="")
    ap.add_argument("--variants", default="raw")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--persons", default="raghav,shashwat")
    ap.add_argument("--cv", action="store_true")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--loss", default="bce")
    ap.add_argument("--zooms", default="all")
    a = ap.parse_args()
    jobs = plan("x", a.brand, a.archs.split(",") if a.archs else None, a.variants.split(","),
                [int(s) for s in a.seeds.split(",")], a.persons.split(","), a.cv, a.size, a.loss, a.zooms)
    run(jobs)


if __name__ == "__main__":
    main()
