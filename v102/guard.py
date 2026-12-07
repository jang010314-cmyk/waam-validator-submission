"""Elapsed-time safety guard (feature flag `--guard SPEC`; nothing changes unless installed).

T0 = env WAAM_T0 (set by the launcher just before the process starts) or import time.

SPEC
  "S1[,S2]"  fixed times: after S1 s skip solve_trim's per-layer end trim; after S2 s (default S1+30) turn on
             hosukim's own path `reuse` rule for the remaining layers.
  "auto:P"   projection: before each layer, project when the path stage will end at the current per-layer rate
             (measured since the last switch).  If it exceeds P s since T0: mode 1 = skip end trim; if it still
             exceeds P after the next layers: mode 2 = also reuse.  Normal-speed runs whose path stage ends well
             before P never switch (byte-identical).
Both switches only make the path stage cheaper; every path set still meets the shape targets (untrimmed = the
solver's own target-meeting paths; reuse = only if the lower layer's paths meet this layer's targets).
Optional stages after the first plan are time-bounded elsewhere: candidate plans / solve LS by deadline.py
(--deadline), post-processing by trim_ends --deadline-epoch/--reserve, ls3 by its budget clamp.
STATS -> OUT/guard.txt at exit.
"""

import atexit
import os
import time
from pathlib import Path

T0 = float(os.environ.get("WAAM_T0") or time.time())
STATS = {"spec": None, "mode": 0, "switches": [], "trimmed": 0, "skipped": 0, "reused": 0}
CFG = {"trim_after": None, "reuse_after": None, "auto": None}
MIN_LAYERS = 3        # layers measured after a switch before the next projection
MIN_FRAC = 0.01       # ... and at least this fraction of all layers
# flag WAAM_GUARD_V2=1 (unset = off = byte-identical): the first layer (one-off warm-up cost) is left out of the
# per-layer rate, and at least 10% of the layers are measured before projecting (12-07: 24/74 unseen-shape runs
# switched at layer 3 with projections 2~20x the real path-stage end).
V2 = os.environ.get("WAAM_GUARD_V2") == "1"
if V2:
    MIN_FRAC = 0.10


def _el():
    return time.time() - T0


def trim_off():
    if CFG["auto"] is not None:
        return STATS["mode"] >= 1
    return CFG["trim_after"] is not None and _el() > CFG["trim_after"]


def reuse_on():
    if CFG["auto"] is not None:
        return STATS["mode"] >= 2
    return CFG["reuse_after"] is not None and _el() > CFG["reuse_after"]


def install_paths(solve, toolpath):
    """solve.build_paths copied, with the reuse switch (and the auto projection) per layer."""

    def build_paths(layers, n, need, reuse=False):
        out_ = {t: {} for t in need}
        prev, prevA = None, None
        ks = [k for k in range(n) if not layers[k].is_empty]
        total = len(ks)
        if CFG.get("reuse_auto") is not None and not reuse:
            # automatic rule (no case numbers): many layers (>= min_layers) and most consecutive sections nearly
            # equal (hosukim's REUSE_DIFF test) -> turn on hosukim's own reuse for this part
            sim = [layers[b].symmetric_difference(layers[a]).area / max(layers[b].area, 1e-9) < solve.REUSE_DIFF
                   for a, b in zip(ks, ks[1:])]
            frac = sum(sim) / max(len(sim), 1)
            reuse = total >= CFG["reuse_auto"] and frac >= 0.5
            STATS["reuse_auto"] = {"layers": total, "similar_frac": round(frac, 3), "on": reuse}
        k_mode, t_mode = 0, _el()
        for i, k in enumerate(ks):
            A = layers[k]
            if CFG["auto"] is not None and STATS["mode"] < 2:
                done = i - k_mode
                if done >= max(MIN_LAYERS, MIN_FRAC * total):
                    el = _el()
                    proj = el + (el - t_mode) / done * (total - i)
                    if proj > CFG["auto"]:
                        STATS["mode"] += 1
                        STATS["switches"].append({"mode": STATS["mode"], "at_s": round(el, 1), "layer": i,
                                                  "of": total, "projected_s": round(proj, 1)})
                        k_mode, t_mode = i, el
            got = {}
            reuse_now = reuse or reuse_on()
            if reuse_now and prev is not None and \
                    A.symmetric_difference(prevA).area / max(A.area, 1e-9) < solve.REUSE_DIFF:
                for t in need:
                    sc = toolpath.score(A, prev[t])
                    if toolpath.meets(sc):
                        got[t] = (prev[t], sc["iou"])
                        if not reuse:
                            STATS["reused"] += 1
            todo = need - set(got)
            if CFG["auto"] is not None and STATS["mode"] >= 1 and "sp" in todo and len(need) > 1:
                # switched: one path family only ("sp"); the other families reuse it (still target-meeting paths)
                p, sc, _ = toolpath.best_paths(A, spiral=True)
                for t in todo:
                    got[t] = (p, sc["iou"])
                STATS["one_family"] = STATS.get("one_family", 0) + 1
                todo = set()
            if todo == {"sp", "ring"}:
                (p1, s1, _), (p2, s2, _) = toolpath.best_paths(A, spiral=True, both=True)
                got["sp"], got["ring"] = (p1, s1["iou"]), (p2, s2["iou"])
            else:
                for t in todo:
                    p, sc, _ = toolpath.best_paths(A, spiral=(t == "sp"))
                    got[t] = (p, sc["iou"])
            for t in need:
                out_[t][k] = got[t]
            prev, prevA = {t: got[t][0] for t in need}, A
            if V2 and i == 0 and k_mode == 0 and STATS["mode"] == 0:
                k_mode, t_mode = 1, _el()           # rate measured from the end of the first layer
        STATS["paths_end_s"] = round(_el(), 1)
        return out_

    solve.build_paths = build_paths

    # switched (mode >= 1): skip the extra candidate settings -> plan only the first candidate, no short trials
    o_boa = solve.best_of_all

    first_only = int(os.environ.get("WAAM_FIRST_ONLY_LAYERS") or 0)   # 12-07 시험용 flag (unset = off)

    def best_of_all(names, trial, plan, *a, **kw):
        n_layers = a[1] if len(a) > 1 else kw.get("n", 0)              # solve.best_of_all(names, trial, plan, layers, n, m1)
        if first_only and n_layers >= first_only and len(names) > 1:  # 층이 많으면 짧은 시험 없이 첫 설정만
            STATS["only_first"] = names[0]
            STATS["first_only_layers"] = n_layers
            names = names[:1]
        if CFG["auto"] is not None and STATS["mode"] >= 1 and len(names) > 1:
            STATS["only_first"] = names[0]
            names = names[:1]
        return o_boa(names, trial, plan, *a, **kw)

    solve.best_of_all = best_of_all


def install_trim(st):
    orig = st._trim

    def _trim(A, res):
        if trim_off():
            STATS["skipped"] += 1
            return res
        STATS["trimmed"] += 1
        return orig(A, res)

    st._trim = _trim


def install_reuse_auto(min_layers, out, have_spec=False):
    """--reuse-auto N (flag): reuse when the part has >= N layers and >= 50% consecutive near-equal sections."""
    import solve
    import toolpath
    CFG["reuse_auto"] = int(min_layers)
    if not have_spec:
        install_paths(solve, toolpath)
        _register(out)


_REG = {"done": False}


def _register(out):
    if _REG["done"]:
        return
    _REG["done"] = True

    def report():
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "guard.txt").write_text(repr(STATS), encoding="utf-8")

    atexit.register(report)


def install_spec(spec, out, st=None):
    import solve
    import toolpath
    spec = str(spec)
    STATS["spec"] = spec
    if spec.startswith("auto:"):
        CFG["auto"] = float(spec[5:])
    else:
        parts = [float(x) for x in spec.split(",") if x]
        CFG["trim_after"] = parts[0]
        CFG["reuse_after"] = parts[1] if len(parts) > 1 else parts[0] + 30.0
    if st is not None:
        install_trim(st)
    install_paths(solve, toolpath)
    _register(out)
