"""경로 단계 (d) 점선 고리 (12-06 승인; flag = env WAAM_PATH_DASH = g/W, 예 "1.0"; 없으면 import 안 함 = 바이트 일치).

toolpath.best_paths 가 고른 층 경로(형상 목표 통과)를 받아, 각 조각을 따라 간격 S 마다 길이 g 를 비운다.
검증기는 선분마다 둥근 끝(반지름 W/2)으로 부풀리므로 g ≤ W 인 빈칸은 양쪽 둥근 끝이 대부분 메운다.

S 고르기(층마다 평가 1~3회):
  빈칸 하나의 손실 넓이 δ(g) = 곧은 선에서 잰 값(한 번 계산).
  허용 손실 Δmax = min(I − IoU목표·U, I − Cov목표·A) × SAFETY   (I = 교집합, U = 합집합: 원래 경로 점수에서)
  빈칸 수 n = floor(Δmax / δ), S = 총길이 / n.  검증(toolpath.score + meets) 실패 시 n ×0.7 로 최대 3번, 그래도
  실패면 원래 경로 그대로.  끊는 위치: phase = frac(층 넓이 × 0.618…) 로 층마다 엇갈림.
both=True (나선+고리 두 묶음) 도 각각 처리.  통계 -> STATS (실행 끝에 OUT/path_dash.txt 는 쓰지 않고 stdout 요약).
"""
import atexit
import math
import os

import numpy as np

STATS = {"layers": 0, "dashed": 0, "evals": 0, "fallback": 0, "L0": 0.0, "L1": 0.0, "pieces0": 0, "pieces1": 0}
SAFETY = float(os.environ.get("WAAM_PATH_DASH_SAFETY", "0.9"))
JOIN = os.environ.get("WAAM_PATH_DASH_JOIN") == "1"   # ② (work_1207/dash_join.py)
# ② 자동 (12-07, 일반 레시피 시험용): 점선 뒤 그 층 조각 수가 이 값 이상인 층만 고리 묶기 (unset = off)
JOIN_MIN = int(os.environ.get("WAAM_PATH_DASH_JOIN_MIN") or 0)


def _dash(p, g, S, phase):
    seg = np.hypot(*np.diff(p, axis=0).T)
    cum = np.concatenate([[0], np.cumsum(seg)])
    tot = cum[-1]
    if tot < S + g:
        return [p]

    def at(s):
        k = min(max(int(np.searchsorted(cum, s)), 1), len(p) - 1)
        t = (s - cum[k - 1]) / max(seg[k - 1], 1e-12)
        return k, p[k - 1] + t * (p[k] - p[k - 1])

    def piece(a, b):
        ka, pa = at(a)
        kb, pb = at(b)
        return np.vstack([pa, p[ka:kb], pb])

    out, s0, c = [], 0.0, phase * S
    while c + g < tot - 1e-6:
        if c - s0 > 1e-6:
            out.append(piece(s0, c))
        s0 = c + g
        c += S
    if tot - s0 > 1e-6:
        out.append(piece(s0, tot))
    return out


def install(g_ratio: float):
    import shapely
    from shapely import LineString

    import toolpath as tp

    o_best = tp.best_paths
    cache = {}

    def delta(g):
        key = (g, tp.W, tp.QUAD)
        if key not in cache:
            L = 200.0
            full = LineString([(0, 0), (L, 0)]).buffer(tp.R, quad_segs=tp.QUAD)
            a = LineString([(0, 0), (L / 2 - g / 2, 0)]).buffer(tp.R, quad_segs=tp.QUAD)
            b = LineString([(L / 2 + g / 2, 0), (L, 0)]).buffer(tp.R, quad_segs=tp.QUAD)
            cache[key] = full.area - shapely.union(a, b).area
        return cache[key]

    def dash_set(A, P, sc):
        g = g_ratio * tp.W
        STATS["layers"] += 1
        L0 = float(sum(LineString(p).length for p in P))
        STATS["L0"] += L0
        STATS["pieces0"] += len(P)
        inter = sc["coverage"] * A.area
        union = inter / sc["iou"] if sc["iou"] > 0 else 0.0
        dmax = min(inter - tp.IOU_TARGET * union, inter - tp.COVERAGE_MIN * A.area) * SAFETY
        n = int(dmax / max(delta(g), 1e-9))
        phase = (A.area * 0.6180339887) % 1.0
        for _ in range(3):
            if n < 1:
                break
            S = L0 / n
            if S <= g + 1.0:
                S = g + 1.0
            parts = [_dash(np.asarray(p, float), g, S, phase) for p in P]
            Q = [q for ps in parts for q in ps]
            STATS["evals"] += 1
            sq = tp.score(A, Q)
            if tp.meets(sq):
                STATS["dashed"] += 1
                STATS["L1"] += sq["length"]
                STATS["pieces1"] += len(Q)
                if JOIN or (JOIN_MIN and len(Q) >= JOIN_MIN):   # ② 고리 하나 = 작업 하나: 다시 잇고 틈을 기록
                    import dash_join
                    out = []
                    for ps in parts:
                        if len(ps) == 1:
                            out.append(ps[0])
                            continue
                        J = np.vstack(ps)
                        dash_join.register(J, [(ps[i][-1].copy(), ps[i + 1][0].copy()) for i in range(len(ps) - 1)],
                                           ps)
                        out.append(J)
                    return out, sq
                return Q, sq
            n = int(n * 0.7)
        STATS["fallback"] += 1
        STATS["L1"] += L0
        STATS["pieces1"] += len(P)
        return P, sc

    def best_paths(A, legacy=False, spiral=True, both=False):
        res = o_best(A, legacy=legacy, spiral=spiral, both=both)
        if both:
            out = []
            for P, sc, name in res:
                if P and tp.meets(sc):
                    Q, sq = dash_set(A, P, sc)
                    out.append((Q, sq, name + "+dash"))
                else:
                    out.append((P, sc, name))
            return tuple(out)
        P, sc, name = res
        if P and tp.meets(sc):
            Q, sq = dash_set(A, P, sc)
            return Q, sq, name + "+dash"
        return res

    tp.best_paths = best_paths

    def report():
        s = STATS
        pct = 100 * (s["L1"] - s["L0"]) / s["L0"] if s["L0"] else 0.0
        print(f"[path_dash] g={g_ratio}W layers {s['layers']} dashed {s['dashed']} fallback {s['fallback']} "
              f"evals {s['evals']} length {s['L0']:.0f}->{s['L1']:.0f} ({pct:+.2f}%) pieces {s['pieces0']}->{s['pieces1']}",
              flush=True)

    atexit.register(report)
    print(f"[work_1207] path dash installed: g = {g_ratio} x W, safety {SAFETY}", flush=True)
