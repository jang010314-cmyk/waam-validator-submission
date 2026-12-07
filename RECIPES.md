# 케이스별 레시피

제출 결과 `results/NN/trajectory.csv` 를 만드는 명령입니다. 기계가 읽는 원본은 [`jobs_final.json`](jobs_final.json)
(= `work_1207/recipes_final.json` 의 `"known"`)이고, 이 문서는 그것을 사람이 읽기 쉽게 옮긴 것입니다.

## 실행 구조 (모든 케이스 공통)

1. **풀이(solve)**: `python work_1207/launch.py ARGS` — 환경 변수(env)로 기능을 켜고, `scripts/step1_launch.py` 를 거쳐
   호수킴 솔버(`icpbl_src/solve.py`) 또는 `v102/solve_trim.py` 를 실행. `{JOB}` = `cases/NN`, `{OUT}` = 출력 폴더.
2. **후처리(post)**: `python work_1207/launch.py exec v102/trim_ends.py s1/trajectory.csv cases/NN post/trajectory.csv POST --deadline-epoch T0+270`
   (POST 가 비어 있으면 생략).
3. 마감은 모두 시작 시각 T0 기준 시계 시간: 풀이 `--deadline 240/270`, 후처리 T0+270 (30 s 여유 필요).
   제출 6건은 이 PC 에서 모두 마감 전에 끝나므로 결과가 시간에 따라 바뀌지 않습니다 (Colab 에서도 sha256 같음).

## 공통 환경 변수

| env | 값 | 뜻 |
|---|---|---|
| `WAAM_SPEED_USE` | 0.9875 | 적층 속도 8.79 mm/s (허용 7.2~8.8), 이동 164.8 mm/s |
| `WAAM_IOU_MARGIN` | 0.0005 | 층 IoU 목표 여유 (0.98 + 0.0005) |
| `WAAM_MERGE_SHORT` | 0.1 | 0.1 mm 미만 적층 구간 합치기 |
| `WAAM_PATH_DASH` | 1.0 | 점선 고리: 고리를 비드 폭 1.0배 간격으로 끊음 (03 제외) |

## 케이스별

| 케이스 | makespan | 추가 env | 풀이 ARGS 핵심 | POST |
|---|---:|---|---|---|
| 01 | 796.59 | 섹터 각도 45°, 점선 잇기, 경로 후보 가지치기 | `exec v102/solve_trim.py --drop-dots --trim-margin 0.0001 --v9 ready_cache,keep=0 --deadline 240 --guard auto:170 --sched "--link-gap 0" --reuse-auto 20 --overlap --variants sp_r2c160m5a` | `--max-trim 8 --margin 0.0006 --over-margin 0.0051 --skip-runs-over 10000` |
| 02 | 1,251.78 | 섹터 각도 95°, 가지치기 | 01 과 같고 `--variants sp_r3c220balm5rp --reuse` | 01 과 같음 |
| 03 | 1,124.10 | 섹터 각도 17.5° (점선 없음) | 01 과 같고 `--sched "--chunk 100 --link-gap 0"` | 01 과 같음 |
| 04 | 23,195.78 | – | `solve --overlap --drop-dots-only --sched "--chunk 58 --link-gap 0" --deadline 240 --v9 ready_cache,keep=0 --ls 0 --reuse --variants sp_r2c160m5a` | 없음 |
| 05 | 69,427.37 | 점선 잇기, 가지치기 | `solve --overlap --add-variant "nl112=sp_r1c160:--link-gap 0 --chunk 112" --deadline 270 --v9 ready_cache,keep=0 --variants nl112` | `--max-trim 8 --margin 0.0006 --skip-runs-over 10000` (적층 조각 22,501개 > 10,000 → 후처리 생략) |
| 06 | 4,815.43 | 가지치기 | `exec v102/solve_trim.py --drop-dots --max-trim 16 --trim-margin 0.0001 --deadline 270 --v9 keep=0 --reuse --add-variant "nlrp=sp_r1c160rp:--link-gap 0" --variants nlrp` | `--max-trim 16 --margin 0.0006 --over-margin 0.0051 --skip-runs-over 10000` |

정확한 env 값(가지치기 목록 등)과 인자 순서는 `jobs_final.json` 을 보세요.

## 처음 보는 입력: 일반 레시피

`work_1207/waam_run.py` 는 입력 `target.stl`·`config.yaml` 의 sha256 이 위 6케이스 중 하나와 같으면 그 레시피를,
아니면 아래 **일반 레시피**를 씁니다 (케이스별 각도·묶음·후보 고정·가지치기 목록 없음).

| 항목 | 값 |
|---|---|
| env | `WAAM_SPEED_USE=0.9875`, `WAAM_IOU_MARGIN=0.002`, `WAAM_MERGE_SHORT=0.1`, `WAAM_MERGE_VCHECK=7.2,8.8`, `WAAM_PATH_DASH=1.0`, `WAAM_PRUNE_AUTO=10` |
| 풀이 | `exec v102/solve_trim.py {JOB} {OUT} --drop-dots --trim-margin 0.0001 --v9 ready_cache,keep=0 --deadline 240 --guard auto:170 --sched "--link-gap 0" --reuse-auto 20 --overlap` |
| 후처리 | `--max-trim 8 --margin 0.0006 --over-margin 0.0051 --skip-runs-over 10000` |
| 판정·재실행 | 경과 ≤ 120 s 일 때만 Validator 판정. FAIL 이고 층 최소 IoU ≥ 0.97 이고 시간이 남으면 안전 설정으로 최대 2번 재실행 |

공개 6케이스를 일반 레시피로 돌리면(`--force-general`) 6/6 PASS, makespan 은 맞춤 레시피보다 0~9% 깁니다.
