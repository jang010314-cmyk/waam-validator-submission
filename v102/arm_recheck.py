"""Continuous arm-envelope re-check of time intervals of a trajectory (used by trim_ends --recheck).

Arm = XY segment from the robot base to its TCP (same model as the Validator's check_arm_envelope_xy and
schedule_v8.Checker).  required = max(arm_envelope_radius)*2 + collision.arm_clearance_mm (>= tcp radius sum),
exactly schedule_v8.run's value.

For an interval [s, e] of robot r and every other robot o, samples = both robots' row times inside [s, e] plus
s and e, subdivided so that no sample gap exceeds 0.1 s or `step_mm` of TCP motion of either robot.  The interval
is safe iff every sample distance >= required AND between neighbouring samples the lower bound
(d_i + d_{i+1} - da - db) / 2 >= required (da, db = TCP motion of the two robots between the samples; an arm
segment with a fixed base moves at most as far as its TCP, so this bounds the whole continuous gap).
"""

import numpy as np


def required_distance(cfg):
    req = max(r.arm_envelope_radius_mm for r in cfg.robots) * 2 + cfg.collision.arm_clearance_mm
    return max(req, max(r.tcp_radius_mm for r in cfg.robots) * 2)


def _pt_seg(p, a, b):
    ab, ap = b - a, p - a
    den = np.einsum("ij,ij->i", ab, ab)
    u = np.clip(np.einsum("ij,ij->i", ap, ab) / np.where(den > 0, den, 1.0), 0.0, 1.0)
    u = np.where(den > 0, u, 0.0)
    return np.hypot(*(p - (a + ab * u[:, None])).T)


def seg_dist(a0, a1, b0, b1):
    d = np.minimum.reduce([_pt_seg(a0, b0, b1), _pt_seg(a1, b0, b1), _pt_seg(b0, a0, a1), _pt_seg(b1, a0, a1)])

    def c(o, a, b):
        return (a[:, 0] - o[:, 0]) * (b[:, 1] - o[:, 1]) - (a[:, 1] - o[:, 1]) * (b[:, 0] - o[:, 0])

    inter = (c(a0, a1, b0) * c(a0, a1, b1) < 0) & (c(b0, b1, a0) * c(b0, b1, a1) < 0)
    return np.where(inter, 0.0, d)


class Rechecker:
    def __init__(self, robots_rows, cfg, step_mm=2.0, dt=0.1):
        self.req = required_distance(cfg)
        self.base = {r.id: np.asarray(r.base_xyz_mm[:2], float) for r in cfg.robots}
        self.step, self.dt = float(step_mm), float(dt)
        self.tr = {}
        for rid, rows in robots_rows.items():
            a = np.array([[r[0], r[1], r[2]] for r in rows], float)
            self.tr[rid] = a

    def _pos(self, rid, t):
        a = self.tr[rid]
        return np.column_stack([np.interp(t, a[:, 0], a[:, 1]), np.interp(t, a[:, 0], a[:, 2])])

    def _times(self, rid, oid, s, e):
        ts = [np.array([s, e])]
        for q in (rid, oid):
            T = self.tr[q][:, 0]
            ts.append(T[(T > s) & (T < e)])
        t = np.unique(np.concatenate(ts))
        # subdivide: <= dt and <= step mm of TCP motion of either robot
        pa, pb = self._pos(rid, t), self._pos(oid, t)
        mv = np.maximum(np.hypot(*np.diff(pa, axis=0).T), np.hypot(*np.diff(pb, axis=0).T))
        k = np.maximum(np.ceil(np.diff(t) / self.dt), np.ceil(mv / self.step)).astype(int)
        k = np.maximum(k, 1)
        parts = [t[:-1, None] + (np.diff(t) / k)[:, None] * np.arange(int(k.max()))[None, :]]
        mask = np.arange(int(k.max()))[None, :] < k[:, None]
        return np.append(parts[0][mask], t[-1])

    def min_bound(self, rid, s, e):
        """Smallest of (sample distance, continuous lower bound) over [s, e] against all other robots."""
        worst = np.inf
        for oid in self.tr:
            if oid == rid:
                continue
            t = self._times(rid, oid, s, e)
            pa, pb = self._pos(rid, t), self._pos(oid, t)
            ba = np.repeat(self.base[rid][None, :], len(t), 0)
            bb = np.repeat(self.base[oid][None, :], len(t), 0)
            d = seg_dist(ba, pa, bb, pb)
            da = np.hypot(*np.diff(pa, axis=0).T)
            db = np.hypot(*np.diff(pb, axis=0).T)
            lb = (d[:-1] + d[1:] - da - db) / 2 if len(t) > 1 else d
            worst = min(worst, float(d.min()), float(lb.min()))
        return worst

    def ok(self, rid, s, e):
        return self.min_bound(rid, s, e) >= self.req
