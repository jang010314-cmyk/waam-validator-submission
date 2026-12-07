"""Deadline structure for hosukim's solve.main (feature flag; nothing changes unless install() is called).

  install(deadline_s, job, out)   # call after `import solve` (and after icpbl_overlap, if used), before solve.main()

T0 = env WAAM_T0 (time.time() taken by the caller just before launching the process) or this module's import time.
DEADLINE = T0 + deadline_s.

  - Every full candidate plan that finishes with a makespan strictly below the best so far is written at once to
    OUT/trajectory.csv (written to a temp file, then os.replace), so a valid file exists as early as possible and
    is only ever replaced by a better one.  solve.main's own final write (same or better plan) is untouched.
  - Once a solution is saved and the deadline has passed: candidates not started are skipped, a running candidate
    or the local search stops at its next layer (schedule_v8.Pruned, the same exit the pruning rule uses), and the
    local search result is discarded (solve.main keeps the plan it already has).
  - Before the first solution exists nothing is stopped (there would be no answer at all).
STATE is written to OUT/deadline.txt at exit (saves, stops, whether the deadline was hit).
"""

import atexit
import os
import time
from pathlib import Path

T0 = float(os.environ.get("WAAM_T0") or time.time())
STATE = {"deadline": None, "best": None, "saves": [], "skipped": [], "stopped_runs": 0, "ls_dropped": False}


def past():
    return STATE["deadline"] is not None and STATE["best"] is not None and time.time() > STATE["deadline"]


def install(deadline_s, job, out):
    import schedule_v8 as s8
    import solve

    job, out = Path(job).resolve(), Path(out).resolve()
    STATE["deadline"] = T0 + float(deadline_s)

    def save(mk, robots):
        tmp = out / "_deadline_tmp"
        s8.write(job, tmp, robots)
        out.mkdir(parents=True, exist_ok=True)
        for n in ("config.yaml", "target.stl"):
            if not (out / n).exists():
                os.replace(tmp / n, out / n)
        os.replace(tmp / "trajectory.csv", out / "trajectory.csv")
        for p in tmp.iterdir():
            p.unlink()
        tmp.rmdir()
        STATE["best"] = mk
        STATE["saves"].append((round(time.time() - T0, 2), round(mk, 6)))

    orig_boa = solve.best_of_all

    def best_of_all(names, trial, plan, *a, **kw):
        def plan2(nm, bound):
            if past():
                STATE["skipped"].append(nm)
                return None
            r = plan(nm, bound)
            if r is not None and (STATE["best"] is None or r[0] < STATE["best"] - 1e-9):
                save(r[0], r[1])
            return r
        return orig_boa(names, trial, plan2, *a, **kw)

    solve.best_of_all = best_of_all

    orig_place = s8._place_layer

    def _place_layer(*a, **kw):
        if past():
            STATE["stopped_runs"] += 1
            raise s8.Pruned("deadline")
        return orig_place(*a, **kw)

    s8._place_layer = _place_layer

    orig_run = s8.run

    def run(job_, opts, *a, **kw):
        try:
            return orig_run(job_, opts, *a, **kw)
        except s8.Pruned:
            if int(getattr(opts, "ls", 0) or 0) > 0 and STATE["best"] is not None:
                STATE["ls_dropped"] = True  # solve.main: r2, mk2 = ...; mk2 < mk is False -> keeps its plan
                return None, float("inf"), None, None, None
            raise

    s8.run = run

    def report():
        out.mkdir(parents=True, exist_ok=True)
        (out / "deadline.txt").write_text(
            f"deadline_s\t{deadline_s}\nhit\t{time.time() > STATE['deadline']}\nsaves\t{STATE['saves']}\n"
            f"skipped\t{STATE['skipped']}\nstopped_runs\t{STATE['stopped_runs']}\nls_dropped\t{STATE['ls_dropped']}\n"
            f"end_s\t{time.time() - T0:.2f}\n", encoding="utf-8")

    atexit.register(report)
