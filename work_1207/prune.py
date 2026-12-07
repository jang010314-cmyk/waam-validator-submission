"""③ 경로 후보 가지치기 (flag = env WAAM_PRUNE="이름,이름,...", 없으면 import 안 함).

toolpath.best_paths 안에서 이름이 목록에 있는 후보는 score(도형 연산)를 하지 않고 '기준 미달' 점수를 돌려준다.
케이스별로 전 층에서 한 번도 기준을 넘지 못한(그래서 뽑힐 수 없는) 후보만 넣는다 → 고른 경로·결과 파일이 바이트 동일.
진단 근거: work_1207/diag/prune05.py (05 전 350층, IoU 목표 0.9805). best_paths 원본 함수의 프레임에서만 동작
(path_dash 등 감싼 함수의 score 호출은 그대로).
"""
import sys

STATS = {"pruned": 0}


def install(spec: str):
    import toolpath as tp
    from shapely.geometry import LineString

    import inspect
    names = {s.strip() for s in spec.split(",") if s.strip()}
    fn = tp.best_paths
    while getattr(fn, "__module__", None) != "toolpath" and getattr(fn, "__wrapped__", None):
        fn = fn.__wrapped__
    assert fn.__module__ == "toolpath" and fn.__name__ == "best_paths", "prune must install before path wrappers"
    code = fn.__code__
    # 주 반복문의 'sc = score(A, P)' 한 줄에서만 가지친다(구조 대피 단계의 score 는 그대로)
    src, first = inspect.getsourcelines(fn)
    lines = [first + i for i, s in enumerate(src) if s.strip() == "sc = score(A, P)"]
    assert len(lines) == 1, lines
    LINE = lines[0]
    o_score = tp.score

    def score(A, P):
        f = sys._getframe(1)
        if f.f_code is code and f.f_lineno == LINE and f.f_locals.get("name") in names:
            STATS["pruned"] += 1
            return {"iou": -1.0, "coverage": -1.0, "overfill": 9.0,
                    "length": float(sum(LineString(p).length for p in P)), "pieces": len(P),
                    "vertices": int(sum(len(p) for p in P))}
        return o_score(A, P)

    tp.score = score

    # 비싼 후보 만들기(빈틈 중심선 보강)도 건너뛴다: 주 반복문의 'P = makers.pop(slot)()' 줄에서 불린 linked…+medial 만.
    # (mitre…+medial 은 '+fill' 후보의 바탕이라 건너뛰지 않는다.) None = '만들지 못한 후보' → 힙에 넣지 않음.
    mk = [first + i for i, s in enumerate(src) if s.strip() == "P = makers.pop(slot)()"]
    assert len(mk) == 1, mk
    MK = mk[0]
    o_gm = tp._gap_medial

    def _gap_medial(A, P, *a, **kw):
        f = sys._getframe(2)
        if f is not None and f.f_code is code and f.f_lineno == MK:
            nm = f.f_locals.get("name")
            if nm in names and nm.startswith("linked"):
                STATS["pruned_make"] = STATS.get("pruned_make", 0) + 1
                return None
        return o_gm(A, P, *a, **kw)

    tp._gap_medial = _gap_medial
    import atexit
    atexit.register(lambda: print(f"[prune] skipped scores {STATS['pruned']} makes {STATS.get('pruned_make', 0)}",
                                  flush=True))
    print(f"[work_1207] prune installed: {sorted(names)}", flush=True)
