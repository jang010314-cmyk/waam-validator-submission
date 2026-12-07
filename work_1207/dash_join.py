"""② 점선 고리 하나 = 일정 작업 하나 (12-06 승인; flag = env WAAM_PATH_DASH_JOIN=1, WAAM_PATH_DASH 와 함께. 없으면 import 안 함).

path_dash 가 고리(조각)를 점선 조각들로 나누던 것을 하나의 조각으로 다시 잇고, 이은 자리(틈 a→b)를 기록한다.
일정(schedule_v8, overlap 재구성)에서는 틈 선분을 적층(D)이 아니라 같은 높이의 이동(T, 이동 속도)으로 처리한다:
  - plan(): 시간 계산에서 틈 선분은 d / TRAVEL_V (충돌 검사용 키포인트도 같은 시각)
  - Robot.deposit(): 틈 선분은 T 행으로 쓴다(들어올림 없음, 아크 대기 0). 짧은 이동 반올림 여유 T_PAD 적용.
작업(조각) 수는 점선 전과 같고, 같은 조각 안의 다음 묶음은 기존 '이어 쌓기'(cont) 규칙으로 이어진다.
겹치기 모드 선행 조건(_ready)은 묶음 기하 그대로 적용(틈 구간 포함 → 보수적).
틈 판정: 층마다(_place_layer 시작) 그 층 경로 조각의 틈 목록을 모은다. 선분 (p,q) 의 한 끝이 틈 시작점(또는 끝점)과
일치하고 다른 끝이 같은 틈 선분 위에 있으면 틈(묶음 경계가 틈 안에서 잘려도 처리).
"""
import math

import numpy as np

REG = {}          # id(조각 배열) -> (조각 배열, [(a, b), ...])  — 배열을 붙잡아 id 재사용 방지
CUR = {"segs": [], "starts": {}, "ends": {}}
STATS = {"gaps_reg": 0, "gap_T": 0}


def _key(p):
    return (round(float(p[0]), 6), round(float(p[1]), 6))


def register(piece, gaps, dashes):
    REG[id(piece)] = (piece, gaps, dashes)
    STATS["gaps_reg"] += len(gaps)


def expand(paths):
    """형상 평가용: 이은 조각을 실제로 쌓이는 점선 조각들로 되돌린다(틈은 쌓이지 않음)."""
    out = []
    for P in paths:
        e = REG.get(id(P))
        if e is not None and e[0] is P:
            out.extend(e[2])
        else:
            out.append(P)
    return out


def set_layer(paths):
    segs, starts, ends = [], {}, {}
    for P in paths:
        e = REG.get(id(P))
        if e is None or e[0] is not P:
            continue
        for a, b in e[1]:   # e = (조각, 틈 목록, 점선 조각들)
            i = len(segs)
            segs.append((np.asarray(a, float), np.asarray(b, float)))
            starts[_key(a)] = i
            ends[_key(b)] = i
    CUR.update(segs=segs, starts=starts, ends=ends)


def _on(seg, p, tol=1e-6):
    a, b = seg
    ab = b - a
    L2 = float(ab @ ab)
    if L2 < 1e-12:
        return False
    t = float((np.asarray(p, float) - a) @ ab) / L2
    if t < -1e-9 or t > 1 + 1e-9:
        return False
    return float(np.hypot(*(a + t * ab - np.asarray(p, float)))) < tol + 1e-6


def is_gap(p, q):
    if not CUR["segs"]:
        return False
    kp, kq = _key(p), _key(q)
    # 고리를 반대 방향으로 그리는 층(층마다 진행 방향이 바뀜)에서는 틈을 b -> a 로 지나간다: 양방향 모두 확인
    for k_end, k_other, other in ((kp, "starts", q), (kp, "ends", q), (kq, "starts", p), (kq, "ends", p)):
        i = CUR[k_other].get(k_end)
        if i is not None and _on(CUR["segs"][i], other):
            return True
    return False


OLD_PLAN = "        t += d / vd\n        pts.append((t, float(q[0]), float(q[1])))\n    return pts, t\n"
NEW_PLAN = ("        t += (d / TRAVEL_V if _dj_is_gap(p, q) else d / vd)\n"
            "        pts.append((t, float(q[0]), float(q[1])))\n    return pts, t\n")
OLD_LAYER = "def _place_layer(ctx, k, paths, z, zl, P, policy=None):\n"
NEW_LAYER = "def _place_layer(ctx, k, paths, z, zl, P, policy=None):\n    _dj_set_layer(paths)\n"
HELPER = '''

def _dj_is_gap(p, q):
    import dash_join as _dj
    return _dj.is_gap(p, q)


def _dj_set_layer(paths):
    import dash_join as _dj
    _dj.set_layer(paths)
'''


def _rejoin(pieces, groups):
    """같은 원래 조각(group)에서 나온 연속 조각들을 다시 잇고 틈을 등록한다."""
    out, i = [], 0
    while i < len(pieces):
        j = i + 1
        while j < len(pieces) and groups[j] == groups[i] and groups[i] is not None:
            j += 1
        ps = [np.asarray(p, float) for p in pieces[i:j]]
        if len(ps) == 1:
            out.append(ps[0])
        else:
            J = np.vstack(ps)
            register(J, [(ps[m][-1].copy(), ps[m + 1][0].copy()) for m in range(len(ps) - 1)], ps)
            out.append(J)
        i = j
    return out


def wrap_trim(m):
    """solve_trim(__main__) 의 _trim 을 감싼다: 이은 조각을 점선 조각으로 펼쳐서(틈은 쌓이지 않는 것으로) 끝 깎기·짧은
    조각 지우기를 하고, 결과를 다시 이어 등록한다. 형상 평가가 틈을 '쌓인 것'으로 보지 않게 하고, 깎인 조각도 틈 정보를
    유지한다."""
    inner = m._trim

    def _trim(A, res):
        paths, sc, extra = res
        if not paths or not any(id(P) in REG and REG[id(P)][0] is P for P in paths):
            return inner(A, res)
        exp, groups = [], []
        for gi, P in enumerate(paths):
            e = REG.get(id(P))
            if e is not None and e[0] is P:
                exp.extend(e[2])
                groups.extend([gi] * len(e[2]))
            else:
                exp.append(P)
                groups.append(None)
        gid = {id(p): g for p, g in zip(exp, groups)}
        kept = exp
        if m.DROP_DOTS:
            kept = m._drop_dots(A, [np.asarray(P, float) for P in exp])
        kgroups = [gid.get(id(p)) for p in kept]
        save = m.DROP_DOTS
        m.DROP_DOTS = False
        try:
            r = inner(A, (kept, sc, extra))
        finally:
            m.DROP_DOTS = save
        new = r[0]
        if len(new) != len(kept):            # 예상 밖: 대응을 모르면 점선 조각 그대로(이음 없음)
            return r
        STATS["rejoined"] = STATS.get("rejoined", 0) + 1
        return _rejoin(new, kgroups), r[1], r[2]

    m._trim = _trim


def install_trim_hook():
    """solve 모듈이 로드되면 solve.main 시작 때 __main__._trim(guard 가 감싼 뒤의 것)을 wrap_trim 으로 한 번 더 감싼다."""
    import importlib.abc
    import importlib.machinery
    import sys

    def patch(solve):
        o_main = solve.main

        def main(*a, **kw):
            mm = sys.modules.get("__main__")
            if mm is not None and hasattr(mm, "_trim") and hasattr(mm, "_drop_dots"):
                wrap_trim(mm)
            return o_main(*a, **kw)
        solve.main = main

    if "solve" in sys.modules:
        patch(sys.modules["solve"])
        return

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


def install():
    import icpbl_overlap as io
    import schedule_v1 as v1

    for pair in ((OLD_PLAN, NEW_PLAN), (OLD_LAYER, NEW_LAYER)):
        if pair not in io.PATCHES:
            io.PATCHES.append(pair)
    if "_dj_is_gap" not in io.HELPER:
        io.HELPER = io.HELPER + HELPER
    io.__dict__.setdefault("_work_appliers", [])
    mod = io.load()
    for f in io._work_appliers:
        f(mod)

    o_dep = v1.Robot.deposit

    def deposit(self, pts, z, v):
        if not CUR["segs"]:
            return o_dep(self, pts, z, v)
        for p in pts[1:]:
            q = np.array([p[0], p[1], z])
            d = float(np.linalg.norm(q[:2] - self.pos[:2]))
            if d < 0.01:
                continue
            if is_gap(self.pos[:2], q[:2]):
                self._row(self.t, self.pos, "T")
                self.t += d / v1.TRAVEL_V + (v1.T_PAD_S if d < v1.T_PAD_BELOW_MM else 0.0)
                STATS["gap_T"] += 1
            else:
                self._row(self.t, self.pos, "D")
                self.t += d / v
            self.pos = q
            self._row(self.t, self.pos, "D")

    v1.Robot.deposit = deposit

    # 형상 평가(toolpath.score -> deposit)는 이은 조각을 점선으로 펼쳐서 잰다: 아래층 경로 재사용(--reuse) 판정,
    # 짧은 조각 지우기(drop-dots) 판정이 틈을 '쌓인 것'으로 착각하지 않게.
    import toolpath as tp
    o_tdep = tp.deposit
    tp.deposit = lambda paths: o_tdep(expand(paths))
    install_trim_hook()
    import atexit
    atexit.register(lambda: print(f"[dash_join] gaps registered {STATS['gaps_reg']} written as T {STATS['gap_T']}",
                                  flush=True))
    print("[work_1207] dash join installed (gap = same-height travel inside one task)", flush=True)
    return mod
