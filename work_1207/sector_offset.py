"""① sector reference-angle offset for hosukim balance.SectorLabeler (work_1207, flag; off = untouched).

Balanced sectors have one free degree of freedom: rotating all boundaries together while keeping the loads
balanced.  hosukim's minimax search picks one point of that family.  With offset θ (deg):
  - boundary 0 is moved by +θ from the balanced solution (clipped to its span between two base directions),
  - the remaining boundaries are re-searched (same minimax load + reach penalty, finer grid) with boundary 0 fixed.
θ = 0 leaves the labeler unchanged (no recomputation).  Must be installed before schedule_v8 is loaded
(schedule_v8 does `from balance import SectorLabeler`).
"""
import math
import os

import numpy as np


CURRENT = {"deg": 0.0}   # offset in use (auto mode switches it per variant through solve.options)


def install(offset_deg: float):
    import balance

    if not offset_deg and offset_deg is not None:
        return
    if offset_deg is not None:
        CURRENT["deg"] = float(offset_deg)
    base_cls = balance.SectorLabeler

    class OffsetSectorLabeler(base_cls):
        def __init__(self, paths, bases, reach=None, steps=48, passes=3, shift=None):
            # 3 robots: a 120 deg rotation of the pattern maps back onto itself, so θ is wrapped to [-60, 60)
            # (75/90/105 deg = -45/-30/-15) instead of being clipped at the end of the span.
            off = math.radians(((CURRENT["deg"] + 60.0) % 120.0) - 60.0)
            if not off:
                super().__init__(paths, bases, reach=reach, steps=steps, passes=passes, shift=shift)
                return
            # mode "noshift" (default, = the 12-06 16:00 sweep): offset only on unshifted labelers; hosukim's LS
            # boundary shifts (shift != None) keep the original balanced base.  mode "both": offset, then shift.
            both = os.environ.get("WAAM_SECTOR_OFFSET_MODE", "noshift") == "both"
            super().__init__(paths, bases, reach=reach, steps=steps, passes=passes, shift=None if both else shift)
            if self.bounds is None or (shift and not both):
                return
            pts, wts = [], []
            for P in paths:
                P = np.asarray(P, float)[:, :2]
                if len(P) < 2:
                    continue
                pts.append((P[1:] + P[:-1]) / 2)
                wts.append(np.hypot(*np.diff(P, axis=0).T))
            X, W = np.vstack(pts), np.concatenate(wts)
            ang = np.arctan2(X[:, 1] - self.c[1], X[:, 0] - self.c[0])
            reach_ok = np.stack([np.hypot(*(X - b).T) <= self.reach for b in self.bases])
            n, spans, order = len(self.order), self.spans, self.order

            def cost(ts):
                bnd = [spans[k][0] + spans[k][1] * ts[k] for k in range(n)]
                own = np.full(len(ang), order[0], int)
                for k in range(n):
                    lo = bnd[k - 1]
                    width = (bnd[k] - lo) % (2 * np.pi)
                    own[((ang - lo) % (2 * np.pi)) < width] = order[k]
                load = np.array([W[own == i].sum() for i in range(n)])
                bad = W[~reach_ok[own, np.arange(len(own))]].sum()
                return load.max() + 50.0 * bad

            ts = np.array(self.ts, float)
            ts[0] = float(np.clip(ts[0] + off / spans[0][1], 0.02, 0.98))
            grid = np.linspace(0.02, 0.98, 97)
            best = cost(ts)
            for _ in range(3):
                improved = False
                for k in range(1, n):
                    for g in grid:
                        tr = ts.copy()
                        tr[k] = g
                        c = cost(tr)
                        if c < best - 1e-6:
                            best, ts, improved = c, tr, True
                if not improved:
                    break
            if shift:
                ts = np.clip(ts + np.array([shift.get(k, 0.0) for k in range(n)]), 0.02, 0.98)
            self.ts = ts
            self.bounds = [spans[k][0] + spans[k][1] * ts[k] for k in range(n)]

    balance.SectorLabeler = OffsetSectorLabeler
    print(f"[work_1207] sector offset {offset_deg} deg installed", flush=True)


def install_auto(offsets):
    """① automatic: every candidate variant V of solve.candidates() is also tried as 'V@θ' for θ in offsets
    (same paths/cache, SectorLabeler offset θ).  solve.best_of_all's short trials rank them like any variant;
    solve.options(name) sets CURRENT before each s8.run, so plan / hosukim LS / ls3-auto all use the chosen θ.
    Installed through an import hook on `solve` (solve must be imported after icpbl_overlap)."""
    import importlib.abc
    import importlib.machinery
    import sys

    install(None)
    offs = [float(x) for x in offsets if float(x)]

    def patch(solve):
        o_opts, o_cand = solve.options, solve.candidates

        def base(nm):
            return nm.split("@")[0]

        def options(name, job, out):
            CURRENT["deg"] = float(name.split("@")[1]) if "@" in name else 0.0
            return o_opts(base(name), job, out)

        def candidates(feat):
            names = o_cand(feat)
            out = list(names)
            for nm in names:
                if solve.uses_sectors(nm):
                    for th in offs:
                        v = f"{nm}@{th:g}"
                        solve.VARIANTS[v] = solve.VARIANTS[nm]
                        out.append(v)
            print(f"[work_1207] sector auto: {len(names)} -> {len(out)} candidates", flush=True)
            return out

        solve.options, solve.candidates = options, candidates

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != "solve":
                return None
            sys.meta_path.remove(self)
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            sys.meta_path.insert(0, self)
            if spec is None:
                return None
            ex = spec.loader.exec_module

            def exec_module(module):
                ex(module)
                patch(module)
                sys.meta_path[:] = [f for f in sys.meta_path if f is not self]
            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, Finder())
