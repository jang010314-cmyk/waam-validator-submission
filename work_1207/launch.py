"""work_1207 launcher: scripts/step1_launch.py + speed flag (12-06 승인 1).

env WAAM_SPEED_USE (unset = off = byte-identical to step1_launch): toolpath.SPEED_USE before the solver
configures (hosukim default 0.9 -> 8.72 mm/s deposition, 163.5 mm/s travel; 0.9875 -> 8.79 / 164.8).
Everything else (WAAM_IOU_MARGIN, args) is passed to step1_launch unchanged.
"""
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ICPBL = (Path(__file__).resolve().parent.parent / "icpbl_src")

u = os.environ.get("WAAM_SPEED_USE")
if u is not None:
    sys.path.insert(0, str(ICPBL))
    import toolpath
    toolpath.SPEED_USE = float(u)
    print(f"[work_1207 launch] toolpath.SPEED_USE = {toolpath.SPEED_USE}", flush=True)

so = os.environ.get("WAAM_SECTOR_OFFSET")  # ① (deg; unset/0 = off)
if so is not None and float(so):
    sys.path.insert(0, str(ICPBL))
    sys.path.insert(0, str(ROOT / "work_1207"))
    import sector_offset
    sector_offset.install(float(so))

sa = os.environ.get("WAAM_SECTOR_AUTO")  # ① automatic: comma list of offsets tried as extra candidates
if sa:
    sys.path.insert(0, str(ICPBL))
    sys.path.insert(0, str(ROOT / "work_1207"))
    import sector_offset
    sector_offset.install_auto(sa.split(","))

if os.environ.get("WAAM_LS_MOVES"):  # ③④ (unset = off)
    sys.path.insert(0, str(ICPBL))
    sys.path.insert(0, str(ROOT / "v102"))
    sys.path.insert(0, str(ROOT / "work_1207"))
    import ls4
    ls4.install()
if os.environ.get("WAAM_LS_BASEFIX"):
    sys.path.insert(0, str(ICPBL))
    sys.path.insert(0, str(ROOT / "v102"))
    sys.path.insert(0, str(ROOT / "work_1207"))
    import ls4
    ls4.install_basefix()

cyl = os.environ.get("WAAM_CYL")  # 04 원통 나눠 맡기 "start:block" (unset = off); --overlap 실행 전용
if cyl:
    sys.path.insert(0, str(ICPBL))
    sys.path.insert(0, str(ROOT / "v102"))
    sys.path.insert(0, str(ROOT / "work_1207"))
    import cyl_assign
    cyl_assign.install(cyl)

bn = os.environ.get("WAAM_BN")  # 병목 우선 배차 + α·tail "alpha:beta[:tie]" (unset = off); --overlap 실행 전용
if bn:
    sys.path.insert(0, str(ICPBL))
    sys.path.insert(0, str(ROOT / "v102"))
    sys.path.insert(0, str(ROOT / "work_1207"))
    import bneck
    bneck.install(bn)

prn = os.environ.get("WAAM_PRUNE")  # ③ 경로 후보 가지치기 "이름,이름" (unset = off); path_dash 보다 먼저 설치
if prn:
    sys.path.insert(0, str(ICPBL))
    sys.path.insert(0, str(ROOT / "work_1207"))
    import prune
    prune.install(prn)

pra = os.environ.get("WAAM_PRUNE_AUTO")  # 3순위 실행 중 가지치기 "N층" (unset = off); 일반 레시피 전용, path_dash 보다 먼저
if pra:
    sys.path.insert(0, str(ICPBL)); sys.path.insert(0, str(ROOT / "work_1207"))
    import prune_auto
    prune_auto.install(int(pra))

if os.environ.get("WAAM_PATH_DASH_JOIN") == "1" or os.environ.get("WAAM_PATH_DASH_JOIN_MIN"):  # ② (unset = off); --overlap 전용
    sys.path.insert(0, str(ICPBL))
    sys.path.insert(0, str(ROOT / "v102"))
    sys.path.insert(0, str(ROOT / "work_1207"))
    import dash_join
    dash_join.install()

pdg = os.environ.get("WAAM_PATH_DASH")  # (d) 점선 고리: g / 비드 폭 (unset = off)
if pdg:
    sys.path.insert(0, str(ICPBL))
    sys.path.insert(0, str(ROOT / "work_1207"))
    import toolpath  # noqa: F811
    import path_dash
    path_dash.install(float(pdg))

if os.environ.get("WAAM_PATH_OPEN"):  # (c) 고리 끝 열기 (unset = off)
    sys.path.insert(0, str(ICPBL))
    sys.path.insert(0, str(ROOT / "work_1207"))
    import path_open
    path_open.install()

pe = os.environ.get("WAAM_POST_EST")  # 후처리 시간 보장 (unset = off)
if pe:
    sys.path.insert(0, str(ICPBL))
    sys.path.insert(0, str(ROOT / "v102"))
    sys.path.insert(0, str(ROOT / "work_1207"))
    import post_guard
    post_guard.install(float(pe))

ms = os.environ.get("WAAM_MERGE_SHORT")  # 0.1 mm 미만 D 구간 합치기 (unset = off): 이 프로세스가 쓴 궤적에 끝에서 적용
if ms:
    import atexit

    _a = sys.argv[1:]
    _traj = None
    if _a and _a[0] == "solve":                      # step1_launch solve [--opts...] JOB OUT ...
        _rest, _pos, _k = _a[1:], [], 0
        _takes = {"--sched", "--deadline", "--v9", "--add-variant", "--guard", "--reuse-diff"}
        while _k < len(_rest):
            if _rest[_k] in _takes:
                _k += 2
                continue
            if _rest[_k].startswith("--"):
                _k += 1
                continue
            _pos.append(_rest[_k])
            _k += 1
        if len(_pos) >= 2:
            _traj = Path(_pos[1]) / "trajectory.csv"
    elif len(_a) >= 2 and _a[0] == "exec":
        _scr = Path(_a[1]).name
        if _scr == "solve_trim.py" and len(_a) >= 4:
            _traj = Path(_a[3]) / "trajectory.csv"
        elif _scr == "trim_ends.py" and len(_a) >= 5:
            _traj = Path(_a[4])

    _vc = os.environ.get("WAAM_MERGE_VCHECK")      # "7.2,8.8": 합친 속도가 범위 밖이면 합치지 않음 (unset = off)
    _vr = tuple(float(x) for x in _vc.split(",")) if _vc else None

    def _merge_at_exit(p=_traj, L=float(ms), vr=_vr):
        if p is not None and p.exists():
            sys.path.insert(0, str(ROOT / "work_1207"))
            import merge_short
            if vr is None:
                m, lonely = merge_short.merge_file(p, L)
                print(f"[merge_short] {p}: merged {m} short D intervals (< {L} mm), lonely {lonely}", flush=True)
            else:
                m, lonely = merge_short.merge_file(p, L, vr)
                print(f"[merge_short] {p}: merged {m} short D intervals (< {L} mm), lonely {lonely}, "
                      f"vcheck {vr} skipped {merge_short.VSKIP[0]}", flush=True)

    atexit.register(_merge_at_exit)

sys.path.insert(0, str(ROOT / "scripts"))
sys.argv =[str(ROOT / "scripts" / "step1_launch.py"), *sys.argv[1:]]
runpy.run_path(sys.argv[0], run_name="__main__")
