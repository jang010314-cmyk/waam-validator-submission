"""Stage-1 post-pass: trim bead ends that only re-cover already deposited area.

  PYTHONPATH=.judge_v102/src .venv/Scripts/python.exe v102/trim_ends.py SRC_TRAJ CASE_DIR OUT_TRAJ

Each D run (consecutive D rows) may lose up to bead_width/2 at either end.  Trims are
chosen greedily per layer (largest length saved per IoU lost) while every layer keeps
IoU >= max(min_layer_iou, min_overall_iou) + margin, coverage >= min_coverage + margin
and overfill <= max_overfill - over_margin (all from config.yaml).  Time saved at the
tail of a run is removed from the global clock only while every other robot is in W
(static), so relative timing of all motion is unchanged; otherwise the robot waits.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import math
import shutil
import time
from collections import defaultdict
from pathlib import Path

import shapely
from shapely.geometry import LineString
from shapely.ops import unary_union

from waam_validator.config.loader import load_config
from waam_validator.shape.layer_index import determine_layer_index
from waam_validator.shape.target import load_target_mesh, slice_target_layers

STEP = 0.5  # mm per greedy trim step


def read_rows(path):
    by = defaultdict(list)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            by[int(r["robot_id"])].append(
                [float(r["time_s"]), float(r["x_mm"]), float(r["y_mm"]), float(r["z_mm"]), r["mode"]])
    return dict(by)


def d_runs(rows):
    """[(i0, i1)]: rows i0..i1-1 are D, row i1 ends the run."""
    runs, i = [], 0
    while i < len(rows) - 1:
        if rows[i][4] == "D":
            j = i
            while j < len(rows) - 1 and rows[j][4] == "D":
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    return runs


def cut(pts, a, b):
    """Polyline pts with length a removed from the start and b from the end."""
    line = LineString(pts)
    L = line.length
    if a + b >= L - 1e-6:
        return None
    from shapely.ops import substring
    return list(substring(line, a, L - b).coords)


def layer_metrics(polys, target):
    dep = unary_union(polys)
    inter = dep.intersection(target).area
    T = target.area
    over = dep.area - inter
    return inter / (T + over), inter / T, over / T


def bead(pts, a, b, r, qs):
    p = cut(pts, a, b)
    if p is None:
        return None
    line = LineString(p)
    if not line.is_simple:  # buffer a self-touching line piecewise, like the Validator's per-segment capsules
        line = shapely.node(line)
    return line.buffer(r, quad_segs=qs, cap_style="round", join_style="round")


def trim_layer(tgt, paths, r, qs, iou_t, cov_t, over_t, max_trim):
    """Greedy end trims [[a, b], ...] for the polylines of one layer, and the exact (IoU, cov, over).

    max_trim: one number for every end, or one (start_max, end_max) pair per path (0 = never trim that end).
    """
    trims = [[0.0, 0.0] for _ in paths]
    polys = [bead(p, 0, 0, r, qs) for p in paths]
    if isinstance(max_trim, (int, float)):
        caps = [(max_trim, max_trim)] * len(paths)
    else:
        caps = [(float(a), float(b)) for a, b in max_trim]
        assert len(caps) == len(paths), (len(caps), len(paths))
    # a trim step only changes area within this radius of the end (per end: its own upper bound)
    reach_box = [tuple(r + c + STEP for c in cp) for cp in caps]
    dep = unary_union(polys)
    T = tgt.area
    inter, dep_a = dep.intersection(tgt).area, dep.area
    if T <= 0 or inter / (T + dep_a - inter) < iou_t:
        return trims, layer_metrics(polys, tgt)

    def evaluate(i, side):
        t = trims[i]
        if t[side] + STEP > caps[i][side] + 1e-9:
            return None
        nt = list(t)
        nt[side] += STEP
        p = bead(paths[i], *nt, r, qs)
        if p is None:
            return None
        end = cut(paths[i], *t)[0 if side == 0 else -1]
        box = LineString([end, end]).buffer(reach_box[i][side] + STEP, quad_segs=4)
        tb = tgt.intersection(box)
        near = [q.intersection(box) for k, q in enumerate(polys) if k != i]
        before = unary_union(near + [polys[i].intersection(box)])
        after = unary_union(near + [p.intersection(box)])
        return (end, nt, p, after.intersection(tb).area - before.intersection(tb).area,
                after.area - before.area)

    # local deltas stay valid until an end within the box changes
    moves = {(i, side): evaluate(i, side) for i in range(len(paths)) for side in (0, 1)}
    while True:
        best = None
        iou_now = inter / (T + dep_a - inter)
        for (i, side), mv in moves.items():
            if mv is None:
                continue
            i2, d2 = inter + mv[3], dep_a + mv[4]
            o2 = d2 - i2
            iou2 = i2 / (T + o2)
            if iou2 < iou_t or i2 / T < cov_t or o2 / T > over_t:
                continue
            loss = iou_now - iou2  # may be negative (trim removed overfill)
            if best is None or loss < best[0]:
                best = (loss, i, side, mv)
        if best is None:
            break
        _, i, side, (end, nt, p, di, dd) = best
        trims[i], polys[i] = nt, p
        inter, dep_a = inter + di, dep_a + dd
        rb = reach_box[i][side] + STEP
        for (k, s2), mv2 in list(moves.items()):
            # scalar max_trim: rb + rb == 2 * (reach_box + STEP) exactly (same as before)
            if k == i or (mv2 is not None and math.dist(mv2[0], end) < rb + (reach_box[k][s2] + STEP)):
                moves[(k, s2)] = evaluate(k, s2)
    m = layer_metrics(polys, tgt)  # exact re-check of the local updates
    assert m[0] >= iou_t and m[1] >= cov_t and m[2] <= over_t, m
    return trims, m


def tail_static_fn(robots):
    """(rid, t1) -> True iff every other robot is in a W segment just before t1 (or not moving at t1).

    Schedule-only necessary condition for collapsing a tail [s, t1] (main's other_static with s -> t1):
    the segment of each other robot that covers (t1 - eps, t1] must be W.  No geometry."""
    times = {rid: [r[0] for r in rows] for rid, rows in robots.items()}

    def ok(rid, t1):
        for oid, rows in robots.items():
            if oid == rid:
                continue
            k = bisect.bisect_left(times[oid], t1) - 1  # times[k] < t1 <= times[k+1]
            if 0 <= k < len(rows) - 1 and rows[k][4] != "W":
                return False
        return True

    return ok


def speed_violations(robots, cfg):
    """Count of intervals the Validator's speed / wait checks (trajectory/validator.py) would flag."""
    import numpy as np
    pr, va = cfg.process, cfg.validation
    eps = cfg.collision.geometry_epsilon_mm
    vmax = pr.travel_speed_mm_s * (1.0 + va.speed_relative_tolerance)
    n = 0
    for rows in robots.values():
        a = np.array([r[:4] for r in rows], float)
        m = np.array([r[4] for r in rows[:-1]])
        lengths = np.linalg.norm(np.diff(a[:, 1:4], axis=0), axis=1)
        dur = np.diff(a[:, 0])
        sp = lengths / np.where(dur > 0, dur, np.nan)
        isd, ist, isw = m == "D", m == "T", m == "W"
        bad = (isw & (lengths > va.wait_position_tolerance_mm)) | \
              (isd & (np.abs(sp - pr.deposition_speed_mm_s) / pr.deposition_speed_mm_s > va.speed_relative_tolerance)) | \
              (ist & (lengths <= eps)) | (ist & (sp > vmax)) | (dur <= 0)
        n += int(np.count_nonzero(bad))
    return n


def fallback_reason(orig, robots, windows, warp, cfg):
    """② post result vs input: None if the post result is not worse on speed checks or arm distance."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from arm_recheck import Rechecker
    written = {rid: [[float(f"{v:.6f}") for v in r[:4]] + [r[4]] for r in rows] for rid, rows in robots.items()}
    n0, n1 = speed_violations(orig, cfg), speed_violations(written, cfg)
    if n1 > n0:
        return f"speed/wait violations {n0} -> {n1}"
    if not windows:
        return None
    rp, ro = Rechecker(written, cfg), Rechecker(orig, cfg)
    for rid, t0, t1 in windows:
        b1 = rp.min_bound(rid, warp(t0), warp(t1))
        if b1 < rp.req:
            b0 = ro.min_bound(rid, t0, t1)
            if b1 < b0 - 1e-6:
                return f"arm bound robot {rid} [{t0:.2f}, {t1:.2f}] {b0:.3f} -> {b1:.3f} mm (required {rp.req:.3f})"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("case_dir")
    ap.add_argument("out")
    ap.add_argument("--margin", type=float, default=0.002)
    ap.add_argument("--over-margin", type=float, default=0.005)
    ap.add_argument("--max-trim", type=float, default=None, help="default bead_width/2")
    ap.add_argument("--tail-filter", dest="tail_filter", action="store_true", default=True,
                    help="(default on, user decision 2026-12-04) only runs whose end time has every other robot in W "
                         "are trim candidates (schedule only)")
    ap.add_argument("--no-tail-filter", dest="tail_filter", action="store_false",
                    help="old behaviour: every run is a trim candidate (byte-identical to the pre-filter code)")
    ap.add_argument("--deadline-epoch", type=float, default=None,
                    help="absolute time.time() deadline; if less than --reserve is left at start, skip the post step")
    ap.add_argument("--reserve", type=float, default=30.0, help="seconds kept for apply/collapse/write")
    ap.add_argument("--layer-deadline", dest="layer_deadline", action="store_true", default=True,
                    help="(default on, 2026-12-06 ①) check the deadline before every layer; once late, the remaining "
                         "layers are left untrimmed (unchanged output while time is sufficient)")
    ap.add_argument("--no-layer-deadline", dest="layer_deadline", action="store_false")
    ap.add_argument("--fallback-check", dest="fallback_check", action="store_true", default=True,
                    help="(default on, 2026-12-06 ②) if the post result has more speed violations than the input, or "
                         "a trimmed run's arm distance bound drops below the required distance and below the input's, "
                         "write the input (s1) unchanged instead")
    ap.add_argument("--no-fallback-check", dest="fallback_check", action="store_false")
    ap.add_argument("--skip-runs-over", type=int, default=None,
                    help="(flag, 2026-12-07) skip the post step when the input has more than N deposition runs. "
                         "Machine-independent (counts the file, not the clock): very finely dashed paths gain "
                         "almost nothing (05: 22,501 runs, 4 tail candidates, -3.05 s for 17 s of post time)")
    args = ap.parse_args()

    case = Path(args.case_dir)
    cfg = load_config(case / "config.yaml")
    sv, pr = cfg.shape_validation, cfg.process
    iou_t = max(sv.minimum_layer_iou, sv.minimum_overall_iou) + args.margin
    cov_t = sv.minimum_overall_coverage + args.margin
    over_t = sv.maximum_overall_overfill_ratio - args.over_margin
    r = pr.bead_width_mm / 2
    qs = sv.polygon_buffer_resolution
    max_trim = args.max_trim if args.max_trim is not None else r
    v_travel_max = pr.travel_speed_mm_s * (1 + cfg.validation.speed_relative_tolerance)
    v_trim = pr.travel_speed_mm_s  # nominal speed: short moves keep a wide margin against 6-decimal rounding

    robots = read_rows(args.src)
    runs = []  # (robot, i0, i1, layer, pts)
    for rid, rows in robots.items():
        for i0, i1 in d_runs(rows):
            pts = [(rows[k][1], rows[k][2]) for k in range(i0, i1 + 1)]
            z = (rows[i0][3] + rows[i1][3]) / 2
            runs.append([rid, i0, i1, determine_layer_index(z, cfg), pts])
    if args.skip_runs_over is not None and len(runs) > args.skip_runs_over:
        shutil.copyfile(args.src, args.out)
        print(f"post skipped: {len(runs)} deposition runs > {args.skip_runs_over}")
        print("makespan", max(rows[-1][0] for rows in robots.values()))
        return
    cand = None
    if args.tail_filter:
        static = tail_static_fn(robots)
        cand = {id(ru) for ru in runs if static(ru[0], robots[ru[0]][ru[2]][0])}
        print(f"tail filter: {len(cand)}/{len(runs)} runs are candidates")

    def late():
        return args.deadline_epoch is not None and time.time() > args.deadline_epoch - args.reserve

    if (cand is not None and not cand) or late():
        shutil.copyfile(args.src, args.out)
        print("post skipped:", "no candidate tails" if cand is not None and not cand else "not enough time left")
        print("makespan", max(rows[-1][0] for rows in robots.values()))
        return
    layers = sorted({ru[3] for ru in runs})
    mesh = load_target_mesh(case / "target.stl", cfg)
    targets = slice_target_layers(mesh, layers, cfg)

    trims = {}
    cache = {}
    n_nocand = 0
    n_late = 0
    for layer in layers:
        lr = [ru for ru in runs if ru[3] == layer]
        if args.layer_deadline and late():  # ①: out of time -> leave this layer untrimmed
            for ru in lr:
                trims[id(ru)] = [0.0, 0.0]
            n_late += 1
            continue
        caps = max_trim
        if cand is not None:
            if not any(id(ru) in cand for ru in lr):
                for ru in lr:
                    trims[id(ru)] = [0.0, 0.0]
                n_nocand += 1
                continue
            caps = [(max_trim, max_trim) if id(ru) in cand else (0.0, 0.0) for ru in lr]
        tgt = targets[layer]
        key = (tgt.wkb, tuple(tuple(round(c, 6) for p in ru[4] for c in p) for ru in lr))
        if cand is not None:
            key = key + (tuple(caps),)
        if key in cache:  # identical section and paths (e.g. repeated layers)
            for ru, t in zip(lr, cache[key][0]):
                trims[id(ru)] = list(t)
            print(f"layer {layer}: same as an earlier layer ({cache[key][1]})")
            continue
        t, (iou, cov, over) = trim_layer(tgt, [ru[4] for ru in lr], r, qs, iou_t, cov_t, over_t, caps)
        for ru, tt in zip(lr, t):
            trims[id(ru)] = tt
        cache[key] = (t, layer)
        print(f"layer {layer}: IoU {iou:.4f} cov {cov:.4f} over {over:.4f} trimmed {sum(map(sum, t)):.1f} mm")

    if n_late:
        print(f"layer deadline: {n_late} layers left untrimmed")
    if args.fallback_check:
        orig = {rid: [list(r) for r in rows] for rid, rows in robots.items()}
        windows = [(ru[0], robots[ru[0]][ru[1]][0], robots[ru[0]][ru[2]][0]) for ru in runs
                   if trims[id(ru)][0] or trims[id(ru)][1]]
    # Apply geometry; record (robot, t_cut_start, t_cut_end) tail intervals to collapse.
    cuts = []
    for ru in sorted(runs, key=lambda x: (x[0], -x[1])):  # back to front per robot keeps indices valid
        rid, i0, i1, _, pts = ru
        a, b = trims[id(ru)]
        if a == 0 and b == 0:
            continue
        rows = robots[rid]
        t0, t1 = rows[i0][0], rows[i1][0]
        L = LineString(pts).length
        v = L / (t1 - t0)
        new = cut(pts, a, b)
        z0, z1 = rows[i0][3], rows[i1][3]
        Ln = LineString(new).length
        # travel along the bead line over the trimmed parts so no existing T segment changes
        out = [[t0, *pts[0], z0, "T"]] if a else []
        ts = t0 + (a / v_trim if a else 0.0)
        acc = 0.0
        for k, (x, y) in enumerate(new):
            if k:
                acc += math.dist(new[k - 1], (x, y))
            out.append([ts + acc / v, x, y, z0 + (z1 - z0) * (acc / Ln if Ln else 0), "D"])
        end_mode = rows[i1][4]
        if b:
            out[-1][4] = "T"
            out.append([out[-1][0] + b / v_trim, *pts[-1], z1, "D"])
        out[-1][4] = end_mode
        tail = t1 - out[-1][0]
        # robot waits at the original end until t1; the wait is collapsed later if possible
        if tail > 1e-9:
            out[-1][4] = "W"
            out.append([t1, out[-1][1], out[-1][2], out[-1][3], end_mode])
            cuts.append((rid, out[-2][0], t1))
        rows[i0:i1 + 1] = out

    # Collapse a cut interval only if every other robot is in W across it with no row inside.
    def other_static(rid, s, e):
        for oid, rows in robots.items():
            if oid == rid:
                continue
            for k in range(len(rows) - 1):
                ts, te = rows[k][0], rows[k + 1][0]
                if te <= s or ts >= e:
                    continue
                if rows[k][4] != "W" or (s < ts < e) or (s < te < e):
                    return False
        return True

    removed = []
    for rid, s, e in sorted(cuts, key=lambda c: c[1]):
        if other_static(rid, s, e):
            removed.append((s, e))

    def warp(t):
        sh = 0.0
        for s, e in removed:
            if t >= e:
                sh += e - s
            elif t > s:
                sh += t - s
        return t - sh

    for rid, rows in robots.items():
        newrows = []
        for row in rows:
            t = warp(row[0])
            if newrows and t <= newrows[-1][0] + 1e-9:  # collapsed zero-length W
                newrows[-1] = [newrows[-1][0]] + row[1:4] + [row[4]] if newrows[-1][4] == "W" else newrows[-1]
                continue
            newrows.append([t] + row[1:])
        robots[rid] = newrows

    # Speed guard on travel segments whose endpoint moved.
    bad = 0
    for rid, rows in robots.items():
        for a, b in zip(rows, rows[1:]):
            if a[4] == "T" and b[0] > a[0]:
                v = math.dist(a[1:4], b[1:4]) / (b[0] - a[0])
                bad += v > v_travel_max * 0.995
    print(f"collapsed {len(removed)}/{len(cuts)} tails, saved {sum(e - s for s, e in removed):.2f} s, "
          f"fast travel segments {bad}")
    if cand is not None or args.deadline_epoch is not None:
        print(f"layers skipped: no candidate {n_nocand} (of {len(layers)})")

    if args.fallback_check:  # ②
        why = fallback_reason(orig, robots, windows, warp, cfg)
        if why:
            shutil.copyfile(args.src, args.out)
            print("post fallback to input:", why)
            print("makespan", max(rows[-1][0] for rows in orig.values()))
            return

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["robot_id", "time_s", "x_mm", "y_mm", "z_mm", "mode"])
        for rid in sorted(robots):
            for t, x, y, z, m in robots[rid]:
                w.writerow([rid, f"{t:.6f}", f"{x:.6f}", f"{y:.6f}", f"{z:.6f}", m])
    print("makespan", max(rows[-1][0] for rows in robots.values()))


if __name__ == "__main__":
    main()
