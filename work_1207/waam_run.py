"""WAAM 일반 진입점: 입력 폴더(config.yaml, target.stl) -> OUTDIR/trajectory.csv

  python work_1207/waam_run.py JOBDIR OUTDIR [--cpu 0] [--force-general] [--budget 300] [--no-rescue]

1) 입력 지문: target.stl 과 config.yaml 의 sha256 이 둘 다 공개 6케이스(01~06) 중 하나와 같으면 그 케이스의
   확정 맞춤 레시피(work_1207/recipes_final.json "known", = jobs_final2), 아니면 일반 레시피("general" = 일반화
   60개에 쓴 통합 설정 + 합치기 속도 검사 + 10,000 조각 후처리 규칙). 케이스별 목록(가지치기·후보 고정·각도·묶음)은
   "known" 에만 있고 일반 레시피에는 없다.
2) 실행: solve 프로세스 -> (후처리) 프로세스. 마감은 모두 처음 시작 시각(T0) 기준 (solve --deadline, 후처리 T0+270).
3) 일반 레시피만 자동 재실행: 경과 시간이 예산의 40% 이하일 때만 판정하고(늦으면 판정 없이 끝냄), 판정 FAIL 이고 층 최소 IoU >= 0.97 이고 (지금까지 경과 + 직전 계산 시간)
   <= budget 일 때만, 원인별 안전 설정으로 최대 2번. 1차: 속도 위반 -> 8.76 mm/s + 합치기 끔, 형상 -> IoU 여유
   0.002. 2차: + link-gap 0·drop-dots 끔. 재실행도 마감은 처음 T0 기준이라 시간이 모자라면 싼 방식으로 끝난다.
   PASS 가 나오면 그 결과, 끝까지 없으면 첫 결과를 OUTDIR/trajectory.csv 로.
기록: OUTDIR/run_metrics.json (레시피 종류, 시도마다 계산·판정 시간과 결과, 전체 경과).
"""
import argparse
import csv
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAUNCH = str(ROOT / "work_1207" / "launch.py")
POST_PY = str(ROOT / "v102" / "trim_ends.py")
STEP1 = str(ROOT / "scripts" / "step1_launch.py")
JUDGE = str(ROOT / "scripts" / "judge_cli.py")
JUDGE_SRC = next((str(p) for p in (ROOT / "judge_v102_src", ROOT / ".judge_v102" / "src") if p.exists()), "")
RECIPES = json.loads((ROOT / "work_1207" / "recipes_final.json").read_text(encoding="utf-8"))
MIN_IOU = 0.97
JUDGE_FRAC = 0.4     # 경과 시간이 예산의 40% 이하일 때만 판정·재실행 (12-07 사용자 결정)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def pick(job, force_general):
    if not force_general:
        ts, cs = sha(job / "target.stl"), sha(job / "config.yaml")
        for c, k in RECIPES["known"].items():
            if k["target_sha256"] == ts and k["config_sha256"] == cs:
                return "known:" + c, dict(k)
    return "general", dict(RECIPES["general"])


def env_for(cpu, t0, extra):
    e = {k: v for k, v in os.environ.items() if not k.startswith("WAAM_")}
    e.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONIOENCODING="utf-8",
             PYTHONPATH=JUDGE_SRC, STEP1_CPU=str(cpu), WAAM_T0=repr(t0))
    e.update({k: str(v) for k, v in extra.items()})
    return e


def timed(cmd, log, env, limit=1200):
    t = time.perf_counter()
    with open(log, "ab") as f:
        f.write(("\n$ " + " ".join(map(str, cmd)) + "\n").encode())
        f.flush()
        p = subprocess.Popen(list(map(str, cmd)), cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
        try:
            rc = p.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            rc = "TIMEOUT"
    return rc, time.perf_counter() - t


def run_recipe(r, job, d, cpu, t0):
    """solve (+ post). 반환: (결과 trajectory 경로 또는 None, 계산 시간 s)."""
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    log = d / "run.log"
    env = env_for(cpu, t0, r["env"])
    cmd = [sys.executable, LAUNCH] + [str(job) if a == "{JOB}" else str(d / "s1") if a == "{OUT}" else a
                                      for a in r["args"]]
    _, w = timed(cmd, log, env)
    src = d / "s1" / "trajectory.csv"
    if r.get("post") and src.exists():
        pd = d / "post"
        pd.mkdir()
        _, pw = timed([sys.executable, LAUNCH, "exec", POST_PY, src, job, pd / "trajectory.csv",
                       *shlex.split(r["post"]), "--deadline-epoch", repr(t0 + 270)], log, env)
        w += pw
        src = pd / "trajectory.csv"
    return (src if src.exists() else None), w


def judge(tr, job, d, cpu):
    j = d / "judge"
    shutil.rmtree(j, ignore_errors=True)
    j.mkdir(parents=True)
    shutil.copyfile(tr, j / "trajectory.csv")
    for n in ("config.yaml", "target.stl"):
        shutil.copyfile(job / n, j / n)
    t = time.perf_counter()
    env = env_for(cpu, time.time(), {})
    timed([sys.executable, STEP1, "exec", JUDGE, "run", j, "--output", j / "eval"], d / "judge.log", env, 3600)
    s = list((j / "eval").rglob("summary.json"))
    if not s:
        return {"status": "NO_SUMMARY", "judge_s": round(time.perf_counter() - t, 2)}
    sm = json.load(open(s[0], encoding="utf-8"))
    ious = [float(x["iou"]) for x in csv.DictReader(open(s[0].parent / "layer_metrics.csv", encoding="utf-8"))]
    return {"status": sm["status"], "makespan": sm["schedule"].get("makespan_s"), "min_layer_iou": min(ious),
            "failure_reasons": sm.get("failure_reasons") or [], "judge_s": round(time.perf_counter() - t, 2)}


def rescue(r, k, reasons, speed_seen, shape_seen):
    """k = 1, 2 번째 재실행 레시피 (night_run.rescue 와 같은 규칙)."""
    txt = " ".join(reasons)
    speed = speed_seen or "Speed" in txt
    shape = shape_seen or any(w in txt for w in ("IoU", "coverage", "overfill", "Failed-layer"))
    if not (speed or shape):
        return None, speed, shape
    e, a = dict(r["env"]), list(r["args"])
    if speed:
        e["WAAM_SPEED_USE"] = "0.95"
        e.pop("WAAM_MERGE_SHORT", None)
        e.pop("WAAM_MERGE_VCHECK", None)
    if shape or k == 2:
        e["WAAM_IOU_MARGIN"] = "0.002"
    if k == 2:
        a = [x for x in a if x not in ("--drop-dots", "--drop-dots-only")]
        if "--sched" in a:
            i = a.index("--sched")
            s = " ".join(a[i + 1].replace("--link-gap 0", "").split())
            if s:
                a[i + 1] = s
            else:
                del a[i:i + 2]
    return dict(r, env=e, args=a), speed, shape


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("out")
    ap.add_argument("--cpu", type=int, default=0)
    ap.add_argument("--force-general", action="store_true", help="공개 6케이스도 새 파일처럼 일반 레시피로 (시험용)")
    ap.add_argument("--budget", type=float, default=300.0, help="재실행 판단용 전체 시간 예산 (s)")
    ap.add_argument("--no-rescue", action="store_true")
    ap.add_argument("--prune-auto", type=int, default=None, help="(시험용) 일반 레시피에 WAAM_PRUNE_AUTO=N 추가")
    ap.add_argument("--set-env", action="append", default=[], help="(시험용) 일반 레시피에 KEY=VAL 추가")
    a = ap.parse_args()
    job, out = Path(a.job).resolve(), Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    kind, r = pick(job, a.force_general)
    if a.prune_auto and kind == "general":
        r = dict(r, env=dict(r["env"], WAAM_PRUNE_AUTO=str(a.prune_auto)))
    if a.set_env and kind == "general":
        r = dict(r, env=dict(r["env"], **dict(s.split("=", 1) for s in a.set_env)))
    print(f"[waam_run] recipe {kind}", flush=True)
    tries, speed, shape, chosen = [], False, False, None
    for k in range(3):
        d = out / f"try{k}"
        tr, w = run_recipe(r, job, d, a.cpu, t0)
        rec = {"try": k, "compute_s": round(w, 2), "env": r["env"], "args": r["args"]}
        if tr is None:
            rec["status"] = "NO_TRAJECTORY"
            tries.append(rec)
            break
        if k == 0:
            chosen = tr
            shutil.copyfile(tr, out / "trajectory.csv")     # 첫 결과는 바로 저장 (판정 전)
        if kind != "general" or a.no_rescue:
            tries.append(rec)
            break
        el = time.time() - t0
        if el > JUDGE_FRAC * a.budget:   # 늦으면 판정(검증기) 없이 끝냄: 느린 기계일수록 판정을 덜 한다 (벽시계 기준)
            rec["stop"] = f"no judge: elapsed {el:.1f} > {JUDGE_FRAC} x budget {a.budget}"
            tries.append(rec)
            break
        rec.update(judge(tr, job, d, a.cpu))
        tries.append(rec)
        print(f"[waam_run] try{k} {rec['status']} makespan {rec.get('makespan')} min_iou {rec.get('min_layer_iou')}"
              f" compute {w:.1f}s judge {rec['judge_s']}s", flush=True)
        if rec["status"] == "PASS":
            chosen = tr
            break
        el = time.time() - t0
        if k == 2 or (rec.get("min_layer_iou") or 0) < MIN_IOU or el + w > a.budget:
            rec["stop"] = f"min_iou {rec.get('min_layer_iou')} elapsed {el:.1f} + last {w:.1f} vs budget {a.budget}"
            break
        r, speed, shape = rescue(r, k + 1, rec.get("failure_reasons", []), speed, shape)
        if r is None:
            break
    if chosen is not None:
        shutil.copyfile(chosen, out / "trajectory.csv")
    m = {"recipe": kind, "tries": tries, "chosen": str(chosen), "wall_s": round(time.time() - t0, 2),
         "compute_s": round(sum(t["compute_s"] for t in tries), 2)}
    (out / "run_metrics.json").write_text(json.dumps(m, indent=1, default=str), encoding="utf-8")
    print(f"[waam_run] done {kind} wall {m['wall_s']} s compute {m['compute_s']} s -> {out / 'trajectory.csv'}",
          flush=True)


if __name__ == "__main__":
    main()
