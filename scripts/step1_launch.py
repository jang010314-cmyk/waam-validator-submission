"""Step 1 launcher: pin this process to CPU 0, apply option patches in memory (no file is edited), then run.

  python scripts/step1_launch.py exec SCRIPT [args...]
      run SCRIPT as __main__ (hosukim solve.py, v102/solve_trim.py, v102/trim_ends.py)
  python scripts/step1_launch.py solve [--overlap] [--drop-dots-only] [--sched "ARGS"] JOB OUT [solve.py args...]
      hosukim src/solve.py with:
        --overlap         import v102/icpbl_overlap first (local precedence, same as solve_trim --overlap)
        --drop-dots-only  solve_trim._drop_dots on every layer's chosen paths, no end trimming
        --sched "ARGS"    schedule_v8 args appended to every portfolio variant (argparse: last value wins)

Timing (by the caller) is the process wall time: STL read .. trajectory.csv written, judge excluded.
"""

import ctypes
import os
import runpy
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ICPBL = (Path(__file__).resolve().parent.parent / "icpbl_src")
V102 = ROOT / "v102"


def pin_cpu0():
    if hasattr(os, "sched_setaffinity"):          # [colab bundle] Linux: taskset 과 같은 CPU 고정
        cpu = int(os.environ.get("STEP1_CPU", "0"))
        os.sched_setaffinity(0, {cpu})
        got = os.sched_getaffinity(0)
        print(f"[step1_launch] affinity {sorted(got)}", flush=True)
        if got != {cpu}:
            raise SystemExit(f"[step1_launch] not pinned to CPU {cpu}")
        return
    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    k.GetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
    h = k.GetCurrentProcess()
    cpu = int(os.environ.get("STEP1_CPU", "0"))  # logical CPU to pin to (parallel runs: 0,2,4,6)
    if not k.SetProcessAffinityMask(h, 1 << cpu):
        raise SystemExit("[step1_launch] SetProcessAffinityMask failed")
    pm, sm = ctypes.c_size_t(), ctypes.c_size_t()
    k.GetProcessAffinityMask(h, ctypes.byref(pm), ctypes.byref(sm))
    print(f"[step1_launch] affinity mask={pm.value:#x} (system {sm.value:#x})", flush=True)
    if pm.value != 1 << cpu:
        raise SystemExit(f"[step1_launch] not pinned to CPU {cpu}")


def iou_margin_flag():
    """Feature flag (env WAAM_IOU_MARGIN, unset = off): toolpath.IOU_MARGIN before the solver configures its
    shape targets (IoU/coverage target = config minimum + margin; hosukim default 0.002)."""
    m = os.environ.get("WAAM_IOU_MARGIN")
    if m is None:
        return
    sys.path.insert(0, str(ICPBL))
    import toolpath
    toolpath.IOU_MARGIN = float(m)
    print(f"[step1_launch] toolpath.IOU_MARGIN = {toolpath.IOU_MARGIN}", flush=True)


def plan_split(solve, out):
    """Measurement only (env WAAM_PLAN_SPLIT=1): time spent inside solve.best_of_all in the short trials
    (candidates x sample layers) vs the full candidate plans; written to OUT/plan_split.json at exit."""
    import atexit
    import json
    import time

    rec = {"trial": {}, "plan": {}}
    orig = solve.best_of_all

    def boa(names, trial, plan, *a, **kw):
        def trial2(nm, only):
            t = time.perf_counter()
            r = trial(nm, only)
            rec["trial"][nm] = {"s": round(time.perf_counter() - t, 2), "makespan": r}
            return r

        def plan2(nm, bound):
            t = time.perf_counter()
            r = plan(nm, bound)
            rec["plan"][nm] = {"s": round(time.perf_counter() - t, 2), "pruned": r is None,
                               "makespan": None if r is None else r[0]}
            return r
        return orig(names, trial2, plan2, *a, **kw)

    solve.best_of_all = boa

    def dump():
        rec["trial_total_s"] = round(sum(v["s"] for v in rec["trial"].values()), 2)
        rec["plan_total_s"] = round(sum(v["s"] for v in rec["plan"].values()), 2)
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "plan_split.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")

    atexit.register(dump)


def main():
    pin_cpu0()
    iou_margin_flag()
    mode, rest = sys.argv[1], sys.argv[2:]
    if mode == "exec":
        script = Path(rest[0]).resolve()
        sys.path.insert(0, str(script.parent))
        sys.argv = [str(script), *rest[1:]]
        runpy.run_path(str(script), run_name="__main__")
        return
    assert mode == "solve", mode
    overlap = drop_dots = False
    sched = []
    deadline_s = None
    v9_flags = []
    add_variants = []
    guard_spec = None
    reuse_diff = None
    while rest and rest[0].startswith("--"):
        o = rest.pop(0)
        if o == "--overlap":
            overlap = True
        elif o == "--drop-dots-only":
            drop_dots = True
        elif o == "--sched":
            sched = shlex.split(rest.pop(0))
        elif o == "--deadline":
            deadline_s = float(rest.pop(0))
        elif o == "--v9":
            v9_flags = [f for f in rest.pop(0).split(",") if f]
        elif o == "--add-variant":
            add_variants.append(rest.pop(0))
        elif o == "--guard":
            guard_spec = rest.pop(0)
        elif o == "--reuse-diff":
            reuse_diff = float(rest.pop(0))
        else:
            raise SystemExit(f"unknown launcher option {o}")
    sys.path.insert(0, str(ICPBL))
    sys.path.insert(0, str(V102))
    if overlap:
        import icpbl_overlap  # noqa: F401  (must precede `import solve`)
    import solve
    import toolpath
    if reuse_diff is not None:  # flag: hosukim REUSE_DIFF (only matters with solve --reuse); off when absent
        solve.REUSE_DIFF = reuse_diff
        print(f"[step1_launch] REUSE_DIFF {reuse_diff}", flush=True)
    if add_variants:  # register NAME=BASE:ARGS variants exactly like solve_trim --add-variant (no trimming here)
        import solve_trim
        av = ["x"]
        for s in add_variants:
            av += ["--add-variant", s]
        solve_trim.setup_variants(av)
    if sched:
        for k, v in list(solve.VARIANTS.items()):
            solve.VARIANTS[k] = (v[0], [*v[1], *sched], v[2])
        print(f"[step1_launch] appended to every variant: {sched}", flush=True)
    if drop_dots:
        import numpy as np
        import solve_trim as st  # module import only: it does not replace toolpath.best_paths unless run as main
        orig = toolpath.best_paths

        def one(A, r):
            paths, sc, extra = r
            if not paths:
                return r
            new = st._drop_dots(A, [np.asarray(P, float) for P in paths])
            return r if len(new) == len(paths) else (new, toolpath.score(A, new), extra)

        def bp(A, *a, **kw):
            res = orig(A, *a, **kw)
            return tuple(one(A, r) for r in res) if kw.get("both") else one(A, res)

        toolpath.best_paths = bp
        print("[step1_launch] drop-dots only (no end trim)", flush=True)
    if v9_flags:  # result-preserving speed-ups (v102/schedule_v9.py), byte-identity verified
        import schedule_v8 as s8
        import schedule_v9
        schedule_v9.install(s8, v9_flags)
        print(f"[step1_launch] schedule_v9 flags {v9_flags}", flush=True)
    if os.environ.get("WAAM_PLAN_SPLIT"):
        plan_split(solve, rest[1])
    if guard_spec is not None:  # feature flag: v102/guard.py reuse switch (hosukim paths: no end trim here)
        import guard
        guard.install_spec(guard_spec, rest[1], st=None)
        print(f"[step1_launch] guard {guard_spec}", flush=True)
    if deadline_s is not None:
        import deadline
        deadline.install(deadline_s, rest[0], rest[1])
        print(f"[step1_launch] deadline {deadline_s} s from WAAM_T0", flush=True)
    sys.argv = [str(ICPBL / "solve.py"), *rest]
    sys.exit(solve.main())


if __name__ == "__main__":
    main()
