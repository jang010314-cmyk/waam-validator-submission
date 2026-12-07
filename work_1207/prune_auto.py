"""3순위: 실행 중 경로 후보 가지치기 (flag = env WAAM_PRUNE_AUTO=N, 없으면 import 안 함; 일반 진입점 전용).

처음 N 층(best_paths 호출 N 번)은 그대로 돌리며 후보 이름마다 '점수를 쟀는지 / 형상 목표를 넘은 적 있는지'를 기록한다.
N 층이 지나면, 점수를 잰 적은 있지만 한 번도 목표를 넘지 못한 후보는 나머지 층에서 점수 계산(score)과 비싼 생성
(linked…+medial 의 빈틈 중심선)을 건너뛴다. 처음 N 층에서 재지 않은 후보(더 싼 후보가 먼저 통과해서)는 남긴다.
케이스 번호·목록 없음. 결과는 바뀔 수 있다(건너뛴 후보가 뒤 층에서 통과했을 수도 있음) → 일반 레시피에만.
구조는 prune.py 와 같다(best_paths 원본 프레임의 'sc = score(A, P)' 줄과 'P = makers.pop(slot)()' 줄에서만 동작).
"""
import inspect
import sys

STATS = {"layers": 0, "pruned": 0, "pruned_make": 0, "names": None}


def install(n_layers: int):
    import toolpath as tp
    from shapely.geometry import LineString

    fn = tp.best_paths
    while getattr(fn, "__module__", None) != "toolpath" and getattr(fn, "__wrapped__", None):
        fn = fn.__wrapped__
    assert fn.__module__ == "toolpath" and fn.__name__ == "best_paths", "prune_auto must install before path wrappers"
    code = fn.__code__
    src, first = inspect.getsourcelines(fn)
    LINE = [first + i for i, s in enumerate(src) if s.strip() == "sc = score(A, P)"]
    MK = [first + i for i, s in enumerate(src) if s.strip() == "P = makers.pop(slot)()"]
    assert len(LINE) == 1 and len(MK) == 1, (LINE, MK)
    LINE, MK = LINE[0], MK[0]
    scored, met = set(), set()
    seen_A = {"last": None}
    o_score, o_gm = tp.score, tp._gap_medial

    N = {"n": None}

    def limit():
        """N = max(n_layers, 전체 층의 10%). 전체 층 수는 경로 단계(build_paths)의 n 에서 읽는다."""
        if N["n"] is None:
            total = 0
            f = sys._getframe(1)
            while f is not None:
                if f.f_code.co_name == "build_paths" and "n" in f.f_locals:
                    total = int(f.f_locals["n"])
                    break
                f = f.f_back
            N["n"] = max(n_layers, -(-total // 10))
            STATS["N"], STATS["total_layers"] = N["n"], total
        return N["n"]

    def frozen():
        return STATS["layers"] > limit()

    def score(A, P):
        f = sys._getframe(1)
        if f.f_code is code and f.f_lineno == LINE:
            if seen_A["last"] is not A:                      # 새 층 (best_paths 가 같은 A 로 부르는 동안은 한 층)
                seen_A["last"] = A
                STATS["layers"] += 1
                if STATS["layers"] == limit() + 1:
                    STATS["names"] = sorted(scored - met)
                    print(f"[prune_auto] after {limit()} of {STATS['total_layers']} layers: skip {STATS['names']}",
                          flush=True)
            nm = f.f_locals.get("name")
            if frozen() and nm in scored and nm not in met:
                STATS["pruned"] += 1
                return {"iou": -1.0, "coverage": -1.0, "overfill": 9.0,
                        "length": float(sum(LineString(p).length for p in P)), "pieces": len(P),
                        "vertices": int(sum(len(p) for p in P))}
            r = o_score(A, P)
            if not frozen():
                scored.add(nm)
                if tp.meets(r):
                    met.add(nm)
            return r
        return o_score(A, P)

    def _gap_medial(A, P, *a, **kw):
        f = sys._getframe(2)
        if f is not None and f.f_code is code and f.f_lineno == MK and frozen():
            nm = f.f_locals.get("name")
            if nm in scored and nm not in met and nm.startswith("linked"):
                STATS["pruned_make"] += 1
                return None
        return o_gm(A, P, *a, **kw)

    tp.score, tp._gap_medial = score, _gap_medial
    import atexit
    atexit.register(lambda: print(f"[prune_auto] N {STATS.get('N')} layers {STATS['layers']} skipped scores {STATS['pruned']} "
                                  f"makes {STATS['pruned_make']} names {STATS['names']}", flush=True))
    print(f"[work_1207] prune_auto installed: first {n_layers} layers measured", flush=True)
