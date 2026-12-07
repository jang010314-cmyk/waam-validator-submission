"""schedule_v9: speed-ups for hosukim's schedule_v8 that must NOT change any result (feature flags, default off).

hosukim's files are never edited.  install(s8, flags) patches the already-loaded schedule_v8 module object
(original, or the icpbl_overlap variant) in memory; without install() nothing changes.

  import schedule_v8 as s8; import schedule_v9; schedule_v9.install(s8, ["fast_broad"])

Flags
  fast_broad : arm-hull broad phase in Checker._check_coarse.  For each other robot j, before any per-sample
               distance, the exact distance between
                 H_i = conv{ base_i, bbox(my planned TCP positions) }  and
                 H_j = conv{ base_j, bbox(j's TCP over every time the check can look at) }
               is computed.  Every arm segment base->TCP of robot i (resp. j) in that time span lies in H_i (resp.
               H_j), so arm distance >= dist(H_i, H_j) at every instant.  If dist(H_i, H_j) >= required + margin
               (Checker.req, the very threshold the original compares samples against), robot j can neither mark a
               candidate as colliding nor add itself to `hit` in the original code -> j is left out of the per-sample
               work.  Otherwise the original code runs unchanged for j.  Arm-link based, exact (no TCP-only test).
               Time span checked for j: [min start, max(max start + plan duration, end of j's timeline)], which
               covers the plan stage and the 'standing tail' stage of _check_coarse.
  ready_cache: (only with icpbl_overlap) memoise the per-layer precedence lookup ready(chunk) (pure per layer tree).
"""

import inspect
import textwrap

import numpy as np

STATS = {"calls": 0, "pairs": 0, "skipped": 0}


# ------------------------------------------------------------------ exact convex-hull distance (tiny polygons)
def _hull(pts):
    pts = sorted(set(pts))
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lo, up = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return lo[:-1] + up[:-1]


def _pt_seg(p, a, b):
    abx, aby = b[0] - a[0], b[1] - a[1]
    den = abx * abx + aby * aby
    u = 0.0 if den <= 0 else max(0.0, min(1.0, ((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / den))
    dx, dy = p[0] - (a[0] + u * abx), p[1] - (a[1] + u * aby)
    return (dx * dx + dy * dy) ** 0.5


def _cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _seg_seg(a, b, c, d):
    if (_cross(a, b, c) * _cross(a, b, d) < 0) and (_cross(c, d, a) * _cross(c, d, b) < 0):
        return 0.0
    return min(_pt_seg(a, c, d), _pt_seg(b, c, d), _pt_seg(c, a, b), _pt_seg(d, a, b))


def _inside(p, H):
    """p inside or on the convex polygon H (counter-clockwise, >= 3 vertices)."""
    n = len(H)
    return all(_cross(H[k], H[(k + 1) % n], p) >= 0 for k in range(n))


def _edges(H):
    if len(H) == 1:
        return [(H[0], H[0])]
    if len(H) == 2:
        return [(H[0], H[1])]
    return [(H[k], H[(k + 1) % len(H)]) for k in range(len(H))]


def hull_gap(base_a, bbox_a, base_b, bbox_b):
    """Exact distance between conv{base_a, corners of bbox_a} and conv{base_b, corners of bbox_b} (0 if they meet)."""
    def poly(base, bb):
        x0, y0, x1, y1 = bb
        return _hull([(float(base[0]), float(base[1])), (x0, y0), (x1, y0), (x1, y1), (x0, y1)])

    A, B = poly(base_a, bbox_a), poly(base_b, bbox_b)
    if len(A) >= 3 and _inside(B[0], A):
        return 0.0
    if len(B) >= 3 and _inside(A[0], B):
        return 0.0
    return min(_seg_seg(p, q, r, s) for p, q in _edges(A) for r, s in _edges(B))


# ------------------------------------------------------------------ install
def _patched_check_coarse(s8):
    """Original _check_coarse source with one extra parameter `_skip` (robots left out of the per-sample work)."""
    src = textwrap.dedent(inspect.getsource(s8.Checker._check_coarse))
    old_sig = "def _check_coarse(self, i, rel_ts, rel_xy, starts):"
    old_others = "others = [j for j in range(len(self.robots)) if j != i]"
    assert src.count(old_sig) == 1 and src.count(old_others) == 1, "schedule_v8._check_coarse changed; v9 needs review"
    src = src.replace(old_sig, "def _check_coarse_v9(self, i, rel_ts, rel_xy, starts, _skip=frozenset()):")
    src = src.replace(old_others, "others = [j for j in range(len(self.robots)) if j != i and j not in _skip]")
    ns = {}
    exec(compile(src, f"<schedule_v9 from {s8.__file__}>", "exec"), s8.__dict__, ns)
    return ns["_check_coarse_v9"]


def _extra_pass(s8, self, i, rel_ts, rel_xy, starts, ok, hit, mode):
    """RESULT-CHANGING checks added after the original check (flags bp_samples / cont_safe).

    bp_samples: distance also at every breakpoint (CSV row time) of each other robot inside the checked window
                (plan stage: my position interpolated on my plan; tail stage: I stand at my last point).
    cont_safe : between every pair of consecutive plan samples (and tail samples), the arm-link lower bound
                (d_a + d_b - my TCP motion - other TCP motion) / 2 must be >= Checker.req (continuous guarantee).
    Only candidates still ok are examined; a failing candidate becomes not ok and the robot joins its hit set.
    """
    seg_dist, _at = s8.seg_dist, s8._at
    starts = np.asarray(starts, float)
    K = len(starts)
    dur, last = float(rel_ts[-1]), rel_xy[-1]
    base_i = self.robots[i].base
    req = self.req
    run_i = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(rel_xy, axis=0).T))])
    others = [j for j in range(len(self.robots)) if j != i]
    # Callers only use: the first ok candidate (argmax) or, if none is ok, every hit set.  So candidates are examined
    # in index order and the pass stops at the first one that survives (later ok flags are then irrelevant).
    for k in np.nonzero(ok)[0]:
        s = float(starts[k])
        for j in others:
            tl = self.tl[j]
            base_j = self.robots[j].base
            T, X, Y, C = tl.window(s, max(s + dur, tl.end))
            if _bad_one(s8, mode, s, dur, rel_ts, rel_xy, run_i, last, base_i, base_j, T, X, Y, C, tl.end, req):
                ok[k] = False
                hit[k].add(j)
        if ok[k]:
            break
        STATS[f"{mode}_rejected"] = STATS.get(f"{mode}_rejected", 0) + 1
    return ok, hit


def _bad_one(s8, mode, s, dur, rel_ts, rel_xy, run_i, last, base_i, base_j, T, X, Y, C, t_end_j, req):
    seg_dist, _at = s8.seg_dist, s8._at
    if mode == "bp":
        # plan stage: other robot's breakpoints inside [s, s + dur]
        m = (T >= s) & (T <= s + dur)
        if m.any():
            tb = T[m]
            mine = np.column_stack([np.interp(tb - s, rel_ts, rel_xy[:, 0]), np.interp(tb - s, rel_ts, rel_xy[:, 1])])
            if (seg_dist(base_i, mine, np.broadcast_to(base_j, (len(tb), 2)), np.column_stack([X[m], Y[m]])) < req).any():
                return True
        # tail stage: I stand at `last` after s + dur while the other robot finishes
        m = T >= s + dur
        if m.any():
            n = int(m.sum())
            if (seg_dist(base_i, np.broadcast_to(last, (n, 2)), np.broadcast_to(base_j, (n, 2)),
                         np.column_stack([X[m], Y[m]])) < req).any():
                return True
        return False
    # cont_safe: continuous lower bound between consecutive samples
    tt = s + rel_ts
    d = seg_dist(base_i, rel_xy, np.broadcast_to(base_j, (len(tt), 2)), _at(tt, T, X, Y))
    if d.min() < req:
        return True
    if len(tt) > 1:
        cj = np.interp(tt, T, C)
        if ((d[:-1] + d[1:] - np.diff(run_i) - np.diff(cj)) * 0.5).min() < req:
            return True
    if t_end_j > tt[-1]:  # tail: I stand at `last`, the other robot moves until its end
        t2 = np.append(np.arange(tt[-1], t_end_j, s8.DT), t_end_j)
        d2 = seg_dist(base_i, np.broadcast_to(last, (len(t2), 2)), np.broadcast_to(base_j, (len(t2), 2)),
                      _at(t2, T, X, Y))
        if d2.min() < req:
            return True
        if len(t2) > 1 and ((d2[:-1] + d2[1:] - np.diff(np.interp(t2, T, C))) * 0.5).min() < req:
            return True
    return False


def install(s8, flags):
    flags = set(flags)
    # RESULT-CHANGING candidate-selection flags (item 3): prune=X (schedule_v8.PRUNE_MARGIN, default 1.15),
    # keep=X (solve.KEEP: short-trial cut, default 0.10; keep=0 -> only the best trial is planned in full)
    for f in list(flags):
        if f.startswith("prune="):
            s8.PRUNE_MARGIN = float(f.split("=")[1])
            flags.discard(f)
        elif f.startswith("keep="):
            import solve
            solve.KEEP = float(f.split("=")[1])
            flags.discard(f)
    unknown = flags - {"fast_broad", "ready_cache", "bp_samples", "cont_safe"}
    if "ready_cache" in flags and hasattr(s8, "_ready_fn"):
        # icpbl_overlap (--overlap): _ready_fn(robots, z_prev) builds one STRtree per layer and returns ready(ch),
        # a pure function of the chunk's XY for that tree.  _place_layer asks it again for the same chunk at every
        # candidate start -> memoise per returned function (key = the chunk's float64 XY bytes).
        orig_ready_fn = s8._ready_fn

        def _ready_fn(robots, z_prev):
            ready = orig_ready_fn(robots, z_prev)
            memo = {}

            def ready_cached(ch):
                a = np.asarray(ch, float)[:, :2]
                key = (a.shape, a.tobytes())
                v = memo.get(key)
                if v is None:
                    v = memo[key] = ready(ch)
                    STATS["ready_miss"] = STATS.get("ready_miss", 0) + 1
                else:
                    STATS["ready_hit"] = STATS.get("ready_hit", 0) + 1
                return v
            return ready_cached

        s8._ready_fn = _ready_fn
    if unknown:
        raise SystemExit(f"[schedule_v9] unknown flags {sorted(unknown)}")
    if "fast_broad" in flags:
        body = _patched_check_coarse(s8)

        def _check_coarse(self, i, rel_ts, rel_xy, starts):
            STATS["calls"] += 1
            st = np.asarray(starts, float)
            lo_t = float(st.min())
            hi_t = float(st.max() + rel_ts[-1])
            mine = (float(rel_xy[:, 0].min()), float(rel_xy[:, 1].min()),
                    float(rel_xy[:, 0].max()), float(rel_xy[:, 1].max()))
            skip = set()
            for j in range(len(self.robots)):
                if j == i:
                    continue
                STATS["pairs"] += 1
                tl = self.tl[j]
                T, X, Y, _ = tl.window(lo_t, max(hi_t, tl.end))
                if len(T) == 0:
                    continue
                other = (float(X.min()), float(Y.min()), float(X.max()), float(Y.max()))
                if hull_gap(self.robots[i].base, mine, self.robots[j].base, other) >= self.req:
                    skip.add(j)
            STATS["skipped"] += len(skip)
            if len(skip) == len(self.robots) - 1:
                # no robot can reach me: the original returns ok for every candidate and no hits
                STATS["all_skipped"] = STATS.get("all_skipped", 0) + 1
                return np.ones(len(st), bool), [set() for _ in range(len(st))]
            return body(self, i, rel_ts, rel_xy, starts, frozenset(skip))

        s8.Checker._check_coarse = _check_coarse
    for mode, flag in (("bp", "bp_samples"), ("cont", "cont_safe")):
        if flag not in flags:
            continue
        prev = s8.Checker._check_coarse

        def _check_coarse_x(self, i, rel_ts, rel_xy, starts, _prev=prev, _mode=mode):
            ok, hit = _prev(self, i, rel_ts, rel_xy, starts)
            return _extra_pass(s8, self, i, rel_ts, rel_xy, starts, ok.copy(), [set(h) for h in hit], _mode)

        s8.Checker._check_coarse = _check_coarse_x
    if "bp_samples" in flags:
        # sample spacing like the Validator: <= 0.1 s and <= 5 mm of TCP motion at the (fastest) travel speed
        orig_apply = s8.apply_config

        def apply_config(cfg, arc=False):
            orig_apply(cfg, arc)
            s8.DT = min(0.1, 5.0 / float(s8.TRAVEL_V))
            STATS["DT"] = s8.DT

        s8.apply_config = apply_config
    s8._V9_FLAGS = sorted(flags)
