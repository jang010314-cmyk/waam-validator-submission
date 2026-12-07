"""Colab(Linux) 계산 시간 측정 실행기 — 제출 레시피 6건을 CPU 하나에 고정해 하나씩 실행.

측정 = 로컬 단독 측정(scripts/slow_test.py)과 같은 정의:
  t0 직후 solve 프로세스 시작 ~ (후처리가 있으면) 후처리 프로세스 끝 = STL 입력 ~ trajectory.csv 출력.
  설치·압축 해제·판정(Validator)은 시간에 넣지 않는다.
사용: python colab_run.py [--cpu 0] [--cases 01,02,03,04,05,06] [--out out]
출력: OUT/colab_timing.csv (case, seconds, makespan, PASS, min_layer_iou, sha256, sha_match), OUT/cpu_info.txt
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
LAUNCH = str(ROOT / "work_1207" / "launch.py")
POST_PY = str(ROOT / "v102" / "trim_ends.py")
JUDGE_SRC = str(ROOT / "judge_v102_src")
CLEAR = [k for k in os.environ if k.startswith("WAAM_")]


def env(cpu, extra=None):
    e = {k: v for k, v in os.environ.items() if k not in CLEAR}
    e.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONIOENCODING="utf-8",
             PYTHONPATH=JUDGE_SRC, STEP1_CPU=str(cpu), WAAM_T0=repr(time.time()))
    e.update({k: str(v) for k, v in (extra or {}).items()})
    return e


def timed(cmd, log, cpu, extra=None, limit=900):
    t = time.perf_counter()
    with open(log, "ab") as f:
        f.write(("\n$ " + " ".join(map(str, cmd)) + "\n").encode())
        f.flush()
        p = subprocess.Popen(list(map(str, cmd)), cwd=ROOT, env=env(cpu, extra), stdout=f, stderr=subprocess.STDOUT)
        try:
            rc = p.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            rc = "TIMEOUT"
    return rc, time.perf_counter() - t


def judge(d, log, cpu):
    ev = d / "eval"
    shutil.rmtree(ev, ignore_errors=True)
    timed([PY, ROOT / "scripts" / "judge_cli.py", "run", d, "--output", ev], log, cpu, limit=3600)
    s = list(ev.rglob("summary.json"))
    if not s:
        return {"status": "NO_SUMMARY"}
    sm = json.load(open(s[0], encoding="utf-8"))
    ious = [float(r["iou"]) for r in csv.DictReader(open(s[0].parent / "layer_metrics.csv", encoding="utf-8"))]
    return {"status": sm["status"], "makespan": sm["schedule"].get("makespan_s"), "min_layer_iou": min(ious),
            "failure_reasons": sm.get("failure_reasons")}


def run_one(j, out, cpu):
    jobdir = ROOT / "cases" / j["c"]
    d = out / j["c"]
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    log = d / "run.log"
    t0 = time.time()
    cmd = [PY, LAUNCH] + [str(jobdir) if c == "{JOB}" else str(d / "s1") if c == "{OUT}" else
                          repr(t0 + 270) if c == "{DL_EPOCH}" else c for c in j["args"]]
    rc, w = timed(cmd, log, cpu, j["env"])                                   # ---- 시간 측정 구간 시작
    m = {"case": j["c"], "name": j["n"], "rc": rc, "solve_s": round(w, 2)}
    src = d / "s1"
    if j.get("post") and (src / "trajectory.csv").exists():
        pd = d / "post"
        pd.mkdir()
        prc, pw = timed([PY, LAUNCH, "exec", POST_PY, src / "trajectory.csv", jobdir, pd / "trajectory.csv",
                         *shlex.split(j["post"]), "--deadline-epoch", repr(t0 + 270)], log, cpu, j["env"])
        m.update(post_rc=prc, post_s=round(pw, 2))
        src = pd                                                             # ---- 시간 측정 구간 끝
    m["seconds"] = round(m["solve_s"] + m.get("post_s", 0.0), 2)
    tr = src / "trajectory.csv"
    if not tr.exists():
        m["judge"] = {"status": "NO_TRAJECTORY"}
        return m, None
    for n in ("config.yaml", "target.stl"):
        if not (src / n).exists():
            shutil.copyfile(jobdir / n, src / n)
    m["judge"] = judge(src, log, cpu)                                        # 판정: 시간 제외
    for n in ("deadline.txt", "guard.txt", "solve.txt"):
        p = d / "s1" / n
        if p.exists():
            m[n] = p.read_text(encoding="utf-8")[:1500]
    return m, tr


def cpu_info(cpu):
    lines = [f"time_utc\t{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())}",
             f"platform\t{platform.platform()}", f"python\t{sys.version.split()[0]}",
             f"os.cpu_count\t{os.cpu_count()}", f"pinned_cpu\t{cpu}"]
    try:
        import numpy
        import shapely
        lines += [f"numpy\t{numpy.__version__}", f"shapely\t{shapely.__version__} (GEOS {shapely.geos_version_string})"]
    except Exception as e:  # noqa: BLE001
        lines.append(f"versions\t{e!r}")
    for cmd in (["lscpu"], ["nproc"], ["free", "-m"]):
        try:
            lines += ["", "$ " + " ".join(cmd), subprocess.run(cmd, capture_output=True, text=True).stdout.strip()]
        except Exception as e:  # noqa: BLE001
            lines.append(f"{cmd}: {e!r}")
    try:
        model = [x for x in open("/proc/cpuinfo").read().splitlines() if x.startswith("model name")]
        lines += ["", "/proc/cpuinfo model name:", *sorted(set(model))]
    except OSError:
        lines.append(platform.processor())
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", type=int, default=0)
    ap.add_argument("--cases", default="01,02,03,04,05,06")
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    out = (ROOT / a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    jobs = {j["c"]: j for j in json.load(open(ROOT / "jobs_final.json", encoding="utf-8-sig"))}
    expected = json.load(open(ROOT / "expected.json", encoding="utf-8"))
    (out / "cpu_info.txt").write_text(cpu_info(a.cpu), encoding="utf-8")
    rows = []
    for c in a.cases.split(","):
        m, tr = run_one(jobs[c], out, a.cpu)
        sha = hashlib.sha256(tr.read_bytes()).hexdigest() if tr else ""
        jd = m["judge"]
        row = {"case": c, "seconds": m["seconds"], "makespan": jd.get("makespan"), "PASS": jd.get("status"),
               "min_layer_iou": jd.get("min_layer_iou"), "sha256": sha,
               "sha_match": sha == expected[c]["sha256"],
               "solve_s": m["solve_s"], "post_s": m.get("post_s", 0.0), "local_seconds": expected[c]["local_seconds"]}
        rows.append(row)
        (out / c / "metrics.json").write_text(json.dumps(m, indent=1, default=str), encoding="utf-8")
        print(f"{c}  {row['seconds']:7.1f} s  makespan {row['makespan']}  {row['PASS']}  sha_match {row['sha_match']}",
              flush=True)
        with open(out / "colab_timing.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print("total", round(sum(r["seconds"] for r in rows), 1), "s ->", out / "colab_timing.csv")


if __name__ == "__main__":
    main()
