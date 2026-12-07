"""hosukim's solver with end trimming moved into Stage 1 (before scheduling).

  .venv/Scripts/python.exe v102/solve_trim.py JOB_DIR OUT_DIR [--max-trim MM] [--drop-dots] [--overlap]
        [--keep-links G] [--trim-margin M] [--add-variant NAME=BASE:EXTRA_ARGS ...] [solve.py options]

--keep-links G: ends that schedule_v8 --link-gap could join (see link_caps) are not trimmed; use the
variant's link-gap (sp_r1c160: 13, sp_r2c160m5a: 9).  --trim-margin M: trim targets IoU/cov + M, overfill - M.
  .venv/Scripts/python.exe v102/solve_trim.py --selftest      (parsing/registration checks, no solve)

--path-cache FILE: pickle solve.build_paths' (already trimmed) result to FILE and reuse it next run; the key
(n/need/reuse, trim settings, layer-section sha1, STEP_RATIOS, toolpath shape params) must match, else stop
with an error.  --path-cache-rebuild: recompute and overwrite FILE.

--add-variant registers NAME = portfolio.VARIANTS[BASE] + EXTRA_ARGS (schedule_v8 args, shell-split) at
runtime; PRESETS below are always registered.  Unknown --variants names are an error here (solve.py
would drop them silently).  solve.txt gets 'trim' and 'added' lines appended.

Every layer's chosen paths get the trim_ends.trim_layer greedy (same shape targets the solver uses:
config thresholds + its margins), so the scheduler plans the shorter beads directly and all robots
benefit, not only the tails that happen to have the other robots parked.  A trimmed layer is kept
only if the solver's own score still meets its targets.
"""

import hashlib
import os
import pickle
import sys
from pathlib import Path

ICPBL = (Path(__file__).resolve().parent.parent / "icpbl_src")
sys.path.insert(0, str(ICPBL))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from shapely.geometry import LineString  # noqa: E402

if "--overlap" in sys.argv:  # local precedence instead of the layer barrier (must load before solve)
    sys.argv.remove("--overlap")
    import icpbl_overlap  # noqa: E402,F401

import solve  # noqa: E402
import toolpath  # noqa: E402
from trim_ends import cut, trim_layer  # noqa: E402

MAX_TRIM = None  # default: one bead width
DROP_DOTS = False
DOT_MAX = 3.0  # mm: pieces shorter than this are removal candidates (--drop-dots)
KEEP_LINKS = None  # mm (--keep-links): ends that schedule_v8 --link-gap could join get no trim; None = off
TRIM_MARGIN = 0.0  # (--trim-margin): trim targets IoU/cov + M, overfill - M; meets() check unchanged
STATS = {"ends": 0, "locked": 0, "skipped": 0}  # per _trim call (a layer may be trimmed more than once)
_orig = toolpath.best_paths


def _drop_dots(A, paths):
    """Remove short pieces (each costs a lift-travel-lower hop) while the layer still meets its targets."""
    keep = list(paths)
    short = sorted((P for P in paths if LineString(P[:, :2]).length < DOT_MAX), key=lambda P: LineString(P[:, :2]).length)
    for P in short:
        trial = [Q for Q in keep if Q is not P]
        if trial and toolpath.meets(toolpath.score(A, trial)):
            keep = trial
    return keep


def _closed(P):
    """schedule_v1.order_pieces' closed-loop test (it rotates such a loop to start at its nearest vertex)."""
    return len(P) > 3 and float(np.hypot(*(P[0] - P[-1]))) < 1e-6


def link_caps(pts, gap, cap):
    """Per-path (start_max, end_max) trims that keep schedule_v8's --link-gap joins possible.

    schedule_v8._place_layer (link_gap) joins two consecutive pieces of one robot when the next piece's first
    point is within link_gap of the previous piece's last point (dist <= link_gap).  order_pieces may reverse an
    open piece and rotates a closed loop to its vertex nearest the current position, and the piece order is
    decided after trimming, so the test here is order-free and conservative: an end gets cap 0 if, within gap,
    there is (a) an end of another path, (b) this path's other end (closed loop / near-closed path), or
    (c) any vertex of another closed path.  Other ends keep `cap`.
    """
    P = [np.asarray(p, float)[:, :2] for p in pts]
    E = [(p[0], p[-1]) for p in P]
    closed = [_closed(p) for p in P]
    out = []
    for i, p in enumerate(P):
        caps = []
        for side in (0, 1):
            e = E[i][side]
            near = float(np.hypot(*(e - E[i][1 - side]))) <= gap
            for j, q in enumerate(P):
                if near:
                    break
                if j == i:
                    continue
                if min(float(np.hypot(*(e - E[j][0]))), float(np.hypot(*(e - E[j][1])))) <= gap:
                    near = True
                elif closed[j] and float(np.min(np.hypot(*(q - e).T))) <= gap:
                    near = True
            caps.append(0.0 if near else cap)
        out.append(tuple(caps))
    return out


def _trim(A, res):
    paths, sc, extra = res
    if not paths:
        return res
    if DROP_DOTS:
        paths = _drop_dots(A, [np.asarray(P, float) for P in paths])
    pts = [[tuple(p[:2]) for p in P] for P in paths]
    max_trim = MAX_TRIM if MAX_TRIM is not None else toolpath.W
    if KEEP_LINKS is not None:
        max_trim = link_caps(pts, KEEP_LINKS, max_trim)
        STATS["ends"] += 2 * len(pts)
        STATS["locked"] += sum((a == 0) + (b == 0) for a, b in max_trim)
    try:
        trims, _ = trim_layer(A, pts, toolpath.R, toolpath.QUAD, toolpath.IOU_TARGET + TRIM_MARGIN,
                              toolpath.COVERAGE_MIN + TRIM_MARGIN, toolpath.OVERFILL_MAX - TRIM_MARGIN, max_trim)
    except AssertionError:
        # trim_layer only pre-checks IoU; a layer already below the (margin-raised) coverage / overfill target
        # admits no trim and fails its final assert -> keep the solver's untrimmed paths
        STATS["skipped"] += 1
        return res
    except AttributeError:
        # bug fix 2026-12-05 (unseen shapes u13/u19): a (near) zero-length path has no bead polygon (bead() -> None)
        # and trim_layer crashes on it -> keep the solver's untrimmed paths for this layer
        STATS["skipped"] += 1
        return res
    new = [np.asarray(cut(p, a, b) if (a or b) else p, dtype=float) for p, (a, b) in zip(pts, trims)]
    sc2 = toolpath.score(A, new)
    return (new, sc2, extra) if toolpath.meets(sc2) else res


def best_paths(A, *args, **kw):
    res = _orig(A, *args, **kw)
    if kw.get("both"):
        return tuple(_trim(A, r) for r in res)
    return _trim(A, res)


# ---------------------------------------------------------------- path cache (--path-cache FILE)
# solve.main calls solve.build_paths(layers, n, need, reuse=...) once (solve.py:204); trial/plan/ls/eval all
# reuse that dict via s8.run(path_cache=...).  The cache stores build_paths' whole return value, i.e. paths
# already passed through best_paths -> _trim, so a hit never calls best_paths/_trim again.
PATH_CACHE = None          # Path or None (= off)
PATH_CACHE_REBUILD = False
PATH_CACHE_STATE = "off"   # off | hit | miss  (written to the solve.txt trim line)
PATH_CACHE_VERSION = 1
_orig_build = solve.build_paths


def _layers_sha1(layers, n):
    h = hashlib.sha1()
    for k in range(n):
        A = layers[k]
        h.update(f"{k}:".encode())
        h.update(b"EMPTY" if A.is_empty else A.wkb)
        h.update(b";")
    return h.hexdigest()


def _path_key(layers, n, need, reuse):
    """Everything build_paths' (trimmed) result depends on, as a plain picklable dict."""
    return {
        "version": PATH_CACHE_VERSION,
        "n": int(n), "need": sorted(need), "reuse": bool(reuse),
        "max_trim": MAX_TRIM, "drop_dots": bool(DROP_DOTS), "dot_max": DOT_MAX,
        "keep_links": KEEP_LINKS, "trim_margin": float(TRIM_MARGIN),
        "layers_sha1": _layers_sha1(layers, n),
        "step_ratios": [float(x) for x in toolpath.STEP_RATIOS],
        # set from config by s8.apply_config / solve --slow-voronoi; they change the paths too
        "tp": {k: getattr(toolpath, k, None) for k in ("W", "R", "QUAD", "IOU_TARGET", "COVERAGE_MIN",
                                                         "OVERFILL_MAX", "FAST_VORONOI")},
    }


def _key_diff(old, new):
    """Names of differing key fields ([] = same)."""
    if not isinstance(old, dict):
        return ["<no key>"]
    return sorted(k for k in set(old) | set(new) if old.get(k, "<missing>") != new.get(k, "<missing>"))


def _cached_build(inner, layers, n, need, reuse=False):
    global PATH_CACHE_STATE
    p = Path(PATH_CACHE)
    key = _path_key(layers, n, need, reuse)
    if p.exists() and not PATH_CACHE_REBUILD:
        try:
            with open(p, "rb") as f:
                blob = pickle.load(f)
        except Exception as e:
            raise SystemExit(f"[solve_trim] path_cache unreadable {p}: {e!r} (use --path-cache-rebuild)")
        diff = _key_diff(blob.get("key") if isinstance(blob, dict) else None, key)
        if diff:
            print(f"[solve_trim] WARNING path_cache key mismatch {p}: {diff}", flush=True)
            raise SystemExit(f"[solve_trim] path_cache key mismatch ({', '.join(diff)}); not overwriting {p}. "
                             "Use another file or --path-cache-rebuild")
        out = blob["paths"]
        assert set(out) == set(need), (sorted(out), sorted(need))
        for k, v in blob.get("stats", {}).items():
            STATS[k] += v
        PATH_CACHE_STATE = "hit"
        print(f"path_cache hit {p}", flush=True)
        return out                                   # no build_paths / best_paths / _trim call on a hit
    PATH_CACHE_STATE = "miss"
    print(f"path_cache miss {p} ({'rebuild' if PATH_CACHE_REBUILD else 'no file'})", flush=True)
    s0 = dict(STATS)
    out = inner(layers, n, need, reuse=reuse)
    blob = {"key": key, "paths": out, "stats": {k: STATS[k] - s0[k] for k in STATS}}
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        pickle.dump(blob, f, protocol=pickle.HIGHEST_PROTOCOL)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)
    print(f"path_cache saved {p}", flush=True)
    return out


def build_paths_cached(layers, n, need, reuse=False):
    return _cached_build(_orig_build, layers, n, need, reuse=reuse)


# ---------------------------------------------------------------- runtime variants (round 1, items 2-3)
# Built-in names so the leader can just list them in --variants.  Each = (base variant, extra schedule_v8 args).
# Extra args are appended after the base args; schedule_v8 uses argparse, so a repeated option takes the last value.
# --pair is 1-based (schedule_v8 converts to 0-based).  --rollout choices come from schedule_v8.ROLLOUTS.
PRESETS = {
    "sp_r2c160m5a_p13": ("sp_r2c160m5a", ["--pair", "1,3"]),
    "sp_r2c160m5a_p23": ("sp_r2c160m5a", ["--pair", "2,3"]),
    "sp_r2c160m5a_rob": ("sp_r2c160m5a", ["--rollout", "rob"]),
    "sp_r2c160m5a_sw":  ("sp_r2c160m5a", ["--sweep"]),
}
# portfolio.py defines sp_r2c80m5a already; this fallback mirrors its definition (portfolio.py:84-87)
# and is used only if a different portfolio.py lacks it.
_FALLBACK_BASE = {
    "sp_r2c80m5a": ("schedule_v8.py", ["--robots", "2", "--chunk", "80", "--margin", "5", "--band-dir", "alt",
                                       "--no-park-layer", "--link-gap", "9", "--lookahead", "25"], "sp"),
}
ADDED = []  # (name, base, extra) actually registered in this run


def _check_args(args):
    """Parse the variant's args with schedule_v8's own parser (no run) so typos fail loudly here."""
    s8 = solve.s8
    try:
        s8.parser().parse_args(["JOB", "OUT", *args])
    except SystemExit:
        raise SystemExit(f"[solve_trim] schedule_v8 rejects variant args: {args}")


def register(name, base, extra):
    """Put NAME into portfolio.VARIANTS (same dict object solve.py imported) as base args + extra."""
    V = solve.VARIANTS
    if base not in V:
        raise SystemExit(f"[solve_trim] base variant '{base}' not in VARIANTS (for '{name}')")
    script, args, tag = V[base]
    new = (script, [*args, *extra], tag)
    _check_args(new[1])
    if name in V and V[name] != new:
        raise SystemExit(f"[solve_trim] variant '{name}' already defined differently in portfolio.py")
    V[name] = new
    ADDED.append((name, base, list(extra)))


def parse_add_variant(spec):
    """'NAME=BASE:EXTRA ARGS' -> (name, base, [args]).  EXTRA may be empty ('NAME=BASE:' = alias)."""
    import shlex
    if "=" not in spec or ":" not in spec.split("=", 1)[1]:
        raise SystemExit(f"[solve_trim] --add-variant needs NAME=BASE:EXTRA_ARGS, got {spec!r}")
    name, rest = spec.split("=", 1)
    base, extra = rest.split(":", 1)
    name, base = name.strip(), base.strip()
    if not name or not base:
        raise SystemExit(f"[solve_trim] empty name/base in --add-variant {spec!r}")
    return name, base, shlex.split(extra, posix=True)


def _pop_add_variants(argv):
    """Remove every '--add-variant X' / '--add-variant=X' from argv, return the specs."""
    specs, out, i = [], [argv[0]], 1
    while i < len(argv):
        a = argv[i]
        if a == "--add-variant":
            if i + 1 >= len(argv):
                raise SystemExit("[solve_trim] --add-variant needs a value")
            specs.append(argv[i + 1])
            i += 2
            continue
        if a.startswith("--add-variant="):
            specs.append(a.split("=", 1)[1])
        else:
            out.append(a)
        i += 1
    argv[:] = out
    return specs


def _pop_opt(argv, name, conv=float):
    """Remove '--name V' / '--name=V' from argv (last one wins, like argparse); return conv(V) or None."""
    val, out, i = None, [argv[0]], 1
    while i < len(argv):
        a = argv[i]
        if a == name:
            if i + 1 >= len(argv):
                raise SystemExit(f"[solve_trim] {name} needs a value")
            val = argv[i + 1]
            i += 2
            continue
        if a.startswith(name + "="):
            val = a.split("=", 1)[1]
        else:
            out.append(a)
        i += 1
    argv[:] = out
    if val is None:
        return None
    try:
        return conv(val)
    except ValueError:
        raise SystemExit(f"[solve_trim] bad value for {name}: {val!r}")


def _requested_variants(argv):
    for i, a in enumerate(argv):
        if a == "--variants" and i + 1 < len(argv):
            return [v for v in argv[i + 1].split(",") if v]
        if a.startswith("--variants="):
            return [v for v in a.split("=", 1)[1].split(",") if v]
    return []


def setup_variants(argv):
    """Register fallback base, presets and --add-variant specs; fail if any --variants name is unknown
    (solve.py would silently drop it)."""
    import portfolio
    assert solve.VARIANTS is portfolio.VARIANTS, "solve.VARIANTS is not portfolio.VARIANTS"
    for k, v in _FALLBACK_BASE.items():
        solve.VARIANTS.setdefault(k, v)
    specs = _pop_add_variants(argv)
    for name, (base, extra) in PRESETS.items():
        if name not in solve.VARIANTS:
            register(name, base, extra)
    for s in specs:
        register(*parse_add_variant(s))
    missing = [v for v in _requested_variants(argv) if v not in solve.VARIANTS]
    if missing:
        raise SystemExit(f"[solve_trim] unknown variants (solve.py would drop them): {missing}")


def _selftest():
    """No-solve checks of the parsing/registration logic: python v102/solve_trim.py --selftest"""
    argv = ["x", "J", "O", "--add-variant", "a1=sp_r2c160m5a:--pair 1,3", "--variants", "a1,a2",
            "--add-variant=a2=sp_r2c160m5a:", "--drop-dots"]
    specs = _pop_add_variants(argv)
    assert argv == ["x", "J", "O", "--variants", "a1,a2", "--drop-dots"], argv
    assert specs == ["a1=sp_r2c160m5a:--pair 1,3", "a2=sp_r2c160m5a:"], specs
    assert parse_add_variant(specs[0]) == ("a1", "sp_r2c160m5a", ["--pair", "1,3"])
    assert parse_add_variant(specs[1]) == ("a2", "sp_r2c160m5a", [])
    assert parse_add_variant("b=sp_r2c160m5a:--rollout rob --sweep") == ("b", "sp_r2c160m5a",
                                                                       ["--rollout", "rob", "--sweep"])
    assert _requested_variants(argv) == ["a1", "a2"]
    setup_variants(["x", "J", "O", "--add-variant", "zz_test=sp_r2c160m5a:--pair 1,3 --sweep",
                    "--variants", "sp_r2c80m5a,zz_test,sp_r2c160m5a_p13"])
    V = solve.VARIANTS
    base = V["sp_r2c160m5a"]
    for nm, (b, extra) in PRESETS.items():
        assert V[nm] == (base[0], [*base[1], *extra], base[2]), nm
        assert solve.options(nm, Path("J"), Path("O")) is not None
    assert V["zz_test"][1] == [*base[1], "--pair", "1,3", "--sweep"] and V["zz_test"][2] == "sp"
    del V["zz_test"]
    o = solve.options("sp_r2c160m5a_p13", Path("J"), Path("O"))
    assert o.pair == "1,3" and o.robots == 2 and o.chunk == 160.0 and o.margin == 5.0 and o.band_dir == "alt"
    o = solve.options("sp_r2c160m5a_rob", Path("J"), Path("O"))
    assert o.rollout == "rob" and o.pair is None
    o = solve.options("sp_r2c160m5a_sw", Path("J"), Path("O"))
    assert o.sweep is True
    o = solve.options("sp_r2c80m5a", Path("J"), Path("O"))
    assert o.chunk == 80.0 and o.robots == 2 and o.band_dir == "alt"
    assert solve.uses_sectors("sp_r2c160m5a_p13") == solve.uses_sectors("sp_r2c160m5a")
    for bad in (["x", "J", "O", "--variants", "no_such_variant"],
                ["x", "J", "O", "--add-variant", "q=sp_r2c160m5a:--no-such-flag"],
                ["x", "J", "O", "--add-variant", "q=no_base:"],
                ["x", "J", "O", "--add-variant", "q_noco"]):
        try:
            setup_variants(bad)
        except SystemExit:
            pass
        else:
            raise AssertionError(f"should have failed: {bad}")
    _selftest_keep_links()
    _selftest_path_cache()
    print("selftest ok:", ", ".join(f"{n}={V[n][1]}" for n in [*PRESETS, "sp_r2c80m5a"]))


def _selftest_keep_links():
    """--keep-links / --trim-margin parsing, link_caps on small synthetic layers, trim_layer cap handling."""
    argv = ["x", "J", "O", "--keep-links", "13", "--variants", "sp_r1c160", "--trim-margin=0.0001", "--overlap"]
    assert _pop_opt(argv, "--keep-links") == 13.0
    assert _pop_opt(argv, "--trim-margin") == 0.0001
    assert _pop_opt(argv, "--max-trim") is None
    assert argv == ["x", "J", "O", "--variants", "sp_r1c160", "--overlap"], argv
    for bad in (["x", "--keep-links"], ["x", "--keep-links", "abc"]):
        try:
            _pop_opt(bad, "--keep-links")
        except SystemExit:
            pass
        else:
            raise AssertionError(f"should have failed: {bad}")
    W = toolpath.W
    # two segments meeting end to start: the touching ends get 0, the free ends keep W
    a = [(0.0, 0.0), (50.0, 0.0)]
    b = [(50.0, 0.0), (100.0, 0.0)]
    assert link_caps([a, b], 13.0, W) == [(W, 0.0), (0.0, W)]
    # a gap of 13 is still joined (schedule_v8 uses <= link_gap), 13.5 is not
    b13 = [(63.0, 0.0), (113.0, 0.0)]
    assert link_caps([a, b13], 13.0, W) == [(W, 0.0), (0.0, W)]
    b135 = [(63.5, 0.0), (113.5, 0.0)]
    assert link_caps([a, b135], 13.0, W) == [(W, W), (W, W)]
    # reversed piece: end-to-end and start-to-start also count (order_pieces may flip an open piece)
    assert link_caps([a, b[::-1]], 13.0, W) == [(W, 0.0), (W, 0.0)]
    # closed loop: its own two ends are joined -> both 0; an open end near a loop vertex (not the loop's
    # start) is 0 too (order_pieces rotates the loop to that vertex); the far end of the open path keeps W
    sq = [(0.0, 0.0), (40.0, 0.0), (40.0, 40.0), (0.0, 40.0), (0.0, 0.0)]
    tail = [(40.0, 50.0), (40.0, 120.0)]
    assert link_caps([sq, tail], 13.0, W) == [(0.0, 0.0), (0.0, W)]
    # trim_layer: list caps equal to the scalar give identical trims; a 0 cap is never trimmed
    LS = LineString
    p1 = [(0.0, 0.0), (1000.0, 0.0)]
    p2 = [(0.0, 30.0), (1000.0, 30.0)]
    R, Q = toolpath.R, toolpath.QUAD
    tgt = LS(p1).buffer(R, quad_segs=Q).union(LS(p2).buffer(R, quad_segs=Q))
    args = (tgt, [p1, p2], R, Q, 0.97, 0.97, 0.05)
    t_s, m_s = trim_layer(*args, W)
    t_l, m_l = trim_layer(*args, [(W, W), (W, W)])
    assert t_s == t_l and m_s == m_l, (t_s, t_l)
    assert all(x > 0 for t in t_s for x in t), t_s
    t_c, _ = trim_layer(*args, [(0.0, W), (W, 0.0)])
    assert t_c[0][0] == 0.0 and t_c[1][1] == 0.0 and t_c[0][1] > 0 and t_c[1][0] > 0, t_c
    assert all(x <= W + 1e-9 for t in t_c for x in t), t_c
    print("selftest keep-links ok:", t_s, t_c)


def _selftest_path_cache():
    """--path-cache parsing, key comparison, hit/miss/mismatch/rebuild with a fake build (no solve)."""
    global PATH_CACHE, PATH_CACHE_REBUILD, PATH_CACHE_STATE, MAX_TRIM, TRIM_MARGIN
    import shutil
    import tempfile
    from shapely.geometry import Polygon, box
    argv = ["x", "J", "O", "--path-cache", "c.pkl", "--path-cache-rebuild", "--variants", "a"]
    assert _pop_opt(argv, "--path-cache", str) == "c.pkl"
    assert argv == ["x", "J", "O", "--path-cache-rebuild", "--variants", "a"], argv
    argv = ["x", "--path-cache=d.pkl"]
    assert _pop_opt(argv, "--path-cache", str) == "d.pkl" and argv == ["x"]
    try:
        _pop_opt(["x", "--path-cache"], "--path-cache", str)
    except SystemExit:
        pass
    else:
        raise AssertionError("--path-cache without value should fail")
    # '--path-cache-rebuild' must not be eaten by _pop_opt('--path-cache') (prefix is '--path-cache=')
    argv = ["x", "--path-cache-rebuild"]
    assert _pop_opt(argv, "--path-cache", str) is None and argv == ["x", "--path-cache-rebuild"]

    layers = {0: box(0, 0, 10, 10), 1: Polygon(), 2: box(0, 0, 10, 11)}
    k0 = _path_key(layers, 3, {"sp", "ring"}, False)
    assert _key_diff(k0, _path_key(layers, 3, {"ring", "sp"}, False)) == []
    assert _key_diff(k0, _path_key(layers, 3, {"sp"}, False)) == ["need"]
    assert _key_diff(k0, _path_key(layers, 3, {"sp", "ring"}, True)) == ["reuse"]
    assert _key_diff(k0, _path_key({**layers, 2: box(0, 0, 10, 12)}, 3, {"sp", "ring"}, False)) == ["layers_sha1"]
    assert _key_diff(None, k0) == ["<no key>"]
    saved = (PATH_CACHE, PATH_CACHE_REBUILD, PATH_CACHE_STATE, MAX_TRIM, TRIM_MARGIN, dict(STATS))
    try:
        MAX_TRIM = 2.0
        assert _key_diff(k0, _path_key(layers, 3, {"sp", "ring"}, False)) == ["max_trim"]
        MAX_TRIM = saved[3]
        TRIM_MARGIN = 0.001
        assert _key_diff(k0, _path_key(layers, 3, {"sp", "ring"}, False)) == ["trim_margin"]
        TRIM_MARGIN = saved[4]

        calls = []

        def fake(lay, n, need, reuse=False):
            calls.append(n)
            STATS["ends"] += 4
            return {t: {0: ([np.zeros((2, 3))], 0.99), 2: ([np.ones((2, 3))], 0.99)} for t in need}

        d = Path(tempfile.mkdtemp())
        try:
            PATH_CACHE, PATH_CACHE_REBUILD = d / "sub" / "pc.pkl", False
            r1 = _cached_build(fake, layers, 3, {"sp", "ring"}, reuse=False)
            assert PATH_CACHE_STATE == "miss" and calls == [3] and PATH_CACHE.exists()
            assert not list(PATH_CACHE.parent.glob("*.tmp*"))
            STATS["ends"] = 0
            r2 = _cached_build(fake, layers, 3, {"sp", "ring"}, reuse=False)
            assert PATH_CACHE_STATE == "hit" and calls == [3], calls          # no recompute on a hit
            assert STATS["ends"] == 4                                          # stats restored from cache
            assert all(np.array_equal(r1[t][k][0][0], r2[t][k][0][0]) for t in r1 for k in r1[t])
            before = PATH_CACHE.read_bytes()
            try:
                _cached_build(fake, layers, 3, {"sp", "ring"}, reuse=True)
            except SystemExit:
                pass
            else:
                raise AssertionError("key mismatch should stop")
            assert calls == [3] and PATH_CACHE.read_bytes() == before      # not recomputed, not overwritten
            PATH_CACHE_REBUILD = True
            _cached_build(fake, layers, 3, {"sp", "ring"}, reuse=True)
            assert PATH_CACHE_STATE == "miss" and calls == [3, 3]
            PATH_CACHE_REBUILD = False
            _cached_build(fake, layers, 3, {"sp", "ring"}, reuse=True)
            assert PATH_CACHE_STATE == "hit" and calls == [3, 3]
            PATH_CACHE.write_bytes(b"garbage")
            try:
                _cached_build(fake, layers, 3, {"sp", "ring"}, reuse=True)
            except SystemExit:
                pass
            else:
                raise AssertionError("corrupt cache should stop")
        finally:
            shutil.rmtree(d, ignore_errors=True)
    finally:
        PATH_CACHE, PATH_CACHE_REBUILD, PATH_CACHE_STATE, MAX_TRIM, TRIM_MARGIN = saved[:5]
        STATS.clear()
        STATS.update(saved[5])
    assert solve.build_paths is _orig_build or solve.build_paths is build_paths_cached
    print("selftest path-cache ok")


def _append_solve_txt(argv):
    """Record what was registered next to solve.py's candidate list."""
    if len(argv) < 3:
        return
    p = Path(argv[2]).resolve() / "solve.txt"
    if not p.exists():
        return
    extra = [f"trim\tdrop_dots={int(DROP_DOTS)} max_trim={MAX_TRIM if MAX_TRIM is not None else 'W'} "
             f"overlap={int('icpbl_overlap' in sys.modules)} "
             f"keep_links={KEEP_LINKS if KEEP_LINKS is not None else 'off'} trim_margin={TRIM_MARGIN:g} "
             f"locked_ends={STATS['locked']}/{STATS['ends']} assert_skipped={STATS['skipped']} "
             f"path_cache={PATH_CACHE_STATE}"]
    extra += [f"added\t{n}={b}:{' '.join(e)}" for n, b, e in ADDED]
    with open(p, "a", encoding="utf-8") as f:
        f.write("\n".join(extra) + "\n")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
        sys.exit(0)
    setup_variants(sys.argv)
    if "--max-trim" in sys.argv:
        i = sys.argv.index("--max-trim")
        MAX_TRIM = float(sys.argv[i + 1])
        del sys.argv[i:i + 2]
    KEEP_LINKS = _pop_opt(sys.argv, "--keep-links")
    TRIM_MARGIN = _pop_opt(sys.argv, "--trim-margin") or 0.0
    if (KEEP_LINKS is not None and KEEP_LINKS < 0) or TRIM_MARGIN < 0:
        raise SystemExit("[solve_trim] --keep-links / --trim-margin must be >= 0")
    if "--drop-dots" in sys.argv:
        sys.argv.remove("--drop-dots")
        DROP_DOTS = True
    PATH_CACHE = _pop_opt(sys.argv, "--path-cache", str)
    if "--path-cache-rebuild" in sys.argv:
        sys.argv.remove("--path-cache-rebuild")
        PATH_CACHE_REBUILD = True
        if PATH_CACHE is None:
            raise SystemExit("[solve_trim] --path-cache-rebuild needs --path-cache FILE")
    if PATH_CACHE is not None:
        solve.build_paths = build_paths_cached
    # --trim-priority (flag): trim after all paths are built, most-pieces layers first; --trim-max-layers N,
    # --trim-until S (seconds after WAAM_T0) cap it.  See v102/trim_priority.py.  Off when absent.
    TP_MAX = _pop_opt(sys.argv, "--trim-max-layers", int)
    TP_UNTIL = _pop_opt(sys.argv, "--trim-until")
    if "--trim-priority" in sys.argv:
        sys.argv.remove("--trim-priority")
        import time as _time
        import trim_priority
        _t0 = float(os.environ.get("WAAM_T0") or _time.time())
        trim_priority.install(solve, sys.modules[__name__], toolpath, max_layers=TP_MAX,
                              until=None if TP_UNTIL is None else _t0 + TP_UNTIL)

        def _tp_report():
            Path(sys.argv[2]).mkdir(parents=True, exist_ok=True)
            (Path(sys.argv[2]) / "trim_priority.txt").write_text(repr(trim_priority.STATS), encoding="utf-8")

        import atexit
        atexit.register(_tp_report)
    if "--dyn-assign" in sys.argv:  # flag [C]: v102/dyn_assign.py work stealing (re-execs schedule_v8 first)
        sys.argv.remove("--dyn-assign")
        import dyn_assign
        _s8d = dyn_assign.install()
        import atexit as _ax

        def _dyn_report():
            Path(sys.argv[2]).mkdir(parents=True, exist_ok=True)
            (Path(sys.argv[2]) / "dyn_assign.txt").write_text(repr(_s8d.DYN_STATS), encoding="utf-8")
        _ax.register(_dyn_report)
    V9 = _pop_opt(sys.argv, "--v9", str)  # result-preserving speed-ups (v102/schedule_v9.py); off when absent
    if V9:
        import schedule_v8 as _s8
        import schedule_v9
        schedule_v9.install(_s8, [f for f in V9.split(",") if f])
    DEADLINE = _pop_opt(sys.argv, "--deadline")  # feature flag (E): see v102/deadline.py; off when absent
    if DEADLINE is not None:
        import deadline
        deadline.install(DEADLINE, sys.argv[1], sys.argv[2])
    GUARD = _pop_opt(sys.argv, "--guard", str)  # feature flag "S1[,S2]" / "auto:P": v102/guard.py (off when absent)
    if GUARD is not None:
        import guard
        guard.install_spec(GUARD, sys.argv[2], st=sys.modules[__name__])
    SCHED = _pop_opt(sys.argv, "--sched", str)  # flag: append these schedule args to every variant (e.g. "--link-gap 0")
    if SCHED:
        import shlex
        for _k, _v in list(solve.VARIANTS.items()):
            solve.VARIANTS[_k] = (_v[0], [*_v[1], *shlex.split(SCHED)], _v[2])
    REUSE_AUTO = _pop_opt(sys.argv, "--reuse-auto", int)  # flag: v102/guard.py install_reuse_auto (off when absent)
    if REUSE_AUTO is not None:
        import guard
        guard.install_reuse_auto(REUSE_AUTO, sys.argv[2], have_spec=GUARD is not None)
    LS3_AUTO = None
    if "--ls3-auto" in sys.argv:  # flag: v102/ls3_auto.py (needs --deadline); off when absent
        sys.argv.remove("--ls3-auto")
        import schedule_v8 as _s8b
        import ls3_auto
        LS3_EVALS = _pop_opt(sys.argv, "--ls3-evals", int)  # reproducible LS: stop after N evaluations
        LS3_AUTO = ls3_auto.install(solve, _s8b, sys.argv[1], sys.argv[2], DEADLINE if DEADLINE is not None else 270,
                                    max_evals=LS3_EVALS)
    toolpath.best_paths = best_paths
    rc = solve.main()
    if LS3_AUTO is not None:
        LS3_AUTO[0]()
        LS3_AUTO[1]()
    _append_solve_txt(sys.argv)
    sys.exit(rc)
