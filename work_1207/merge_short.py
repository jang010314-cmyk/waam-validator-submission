"""속도 반올림 대비: 0.1 mm 미만 적층(D) 구간을 옆 D 구간과 합친다 (12-06 승인; flag = env WAAM_MERGE_SHORT=길이mm).

원인: 길이 ~0.01 mm·시간 ~1 ms 인 D 구간은 좌표(소수 6자리·float32)·시각(소수 6자리) 반올림만으로 계산 속도가
8.80 mm/s 를 넘는다(05 기준선 1건, 05 (c) 6건). 그 구간의 끝점(다음 D 구간의 시작 행)을 지워 두 구간을 하나로
합치면 길이·시간이 앞뒤 구간과 합쳐져 반올림 영향이 사라진다. 다음 구간이 D 가 아니면 앞 D 구간과 합친다
(그 구간의 시작 행을 지움). 양옆이 모두 D 가 아닌 외톨이 짧은 D 구간은 그대로 두고 개수만 센다.
위치 변화 ≤ 0.1 mm(지운 점과 새 직선 사이), 시각은 그대로(행만 줄어듦) -> 다른 로봇과의 시간 관계 불변.
적용: work_1207/launch.py 가 solve / solve_trim / trim_ends 의 출력 trajectory.csv 를 프로세스 끝에 다시 쓴다.
"""
import csv
import math
from collections import defaultdict


def _v_ok(a, b, vrange):
    """a -> b 를 한 구간으로 합쳤을 때 속도가 vrange 안인가 (vrange None = 검사 안 함)."""
    if vrange is None:
        return True
    dt = b[0] - a[0]
    if dt <= 0:
        return False
    v = math.dist(a[1:4], b[1:4]) / dt
    return vrange[0] <= v <= vrange[1]


VSKIP = [0]   # 속도 검사로 합치지 않은 수 (보고용)


def merge_rows(rows, min_len, vrange=None):
    """rows: [(t, x, y, z, m, raw)] 한 로봇. 반환 (새 rows, 합친 수, 외톨이 수).
    vrange=(lo, hi): 합친 구간의 속도가 이 범위 밖이면 그쪽으로는 합치지 않는다 (env WAAM_MERGE_VCHECK, 기본 off)."""
    out = list(rows)
    merged = lonely = 0
    i = 0
    while i < len(out) - 1:
        t0, x0, y0, z0, m0, _ = out[i]
        t1, x1, y1, z1, m1, _ = out[i + 1]
        if m0 == "D" and abs(z1 - z0) < 1e-9 and math.hypot(x1 - x0, y1 - y0) < min_len:
            # 합친 구간이 다시 0 길이가 되면(짧게 나갔다 같은 점으로 돌아오는 경우) 그쪽으로는 합치지 않는다
            nxt_is_d = (i + 2 < len(out) and m1 == "D" and abs(out[i + 2][3] - z1) < 1e-9
                        and math.hypot(out[i + 2][1] - x0, out[i + 2][2] - y0) >= min_len)
            prv_is_d = (i > 0 and out[i - 1][4] == "D" and abs(out[i - 1][3] - z0) < 1e-9
                        and math.hypot(x1 - out[i - 1][1], y1 - out[i - 1][2]) >= min_len)
            if vrange is not None:
                ok_n = nxt_is_d and _v_ok(out[i], out[i + 2], vrange)
                ok_p = prv_is_d and _v_ok(out[i - 1], out[i + 1], vrange)
                if (nxt_is_d and not ok_n) or (prv_is_d and not ok_p):
                    VSKIP[0] += 1
                nxt_is_d, prv_is_d = ok_n, ok_p
            if nxt_is_d:
                del out[i + 1]           # 구간 i 와 i+1 을 하나로
                merged += 1
                continue
            if prv_is_d:
                del out[i]               # 구간 i-1 과 i 를 하나로 (행 i 의 모드 D 는 앞 행이 이어받음)
                merged += 1
                i = max(i - 1, 0)
                continue
            lonely += 1
        i += 1
    return out, merged, lonely


def merge_file(path, min_len=0.1, vrange=None):
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.reader(f)
        header = next(rd)
        by = defaultdict(list)
        order = []
        for r in rd:
            rid = r[0]
            if rid not in by:
                order.append(rid)
            by[rid].append((float(r[1]), float(r[2]), float(r[3]), float(r[4]), r[5].strip(), r))
    tot_m = tot_l = 0
    for rid in order:
        by[rid], m, l_ = merge_rows(by[rid], min_len, vrange)
        tot_m += m
        tot_l += l_
    if tot_m:
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(",".join(header) + "\n")
            for rid in order:
                for *_, raw in by[rid]:
                    f.write(",".join(raw) + "\n")
    return tot_m, tot_l
