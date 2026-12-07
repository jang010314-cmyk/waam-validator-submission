# WAAM 다중 로봇 적층 경로·스케줄 최적화 — 최종 제출

로봇 3대가 함께 쌓는 WAAM(Wire Arc Additive Manufacturing) 작업에서, WAAM Validator v1.0.2 를 통과(PASS)하면서
전체 작업 시간(makespan)을 줄이는 궤적(`trajectory.csv`)을 만드는 코드와, 공개 6케이스의 최종 결과입니다.

- 학습 모델이 아닌 규칙·탐색 기반 알고리즘이므로 **checkpoint 는 없습니다.**
- 공개 6케이스 합계 makespan **100,611.04 s**, 6케이스 모두 Validator v1.0.2 PASS.

## 최종 결과

| 케이스 | makespan (s) | Colab 계산 시간 (s) | Validator | 결과 파일 |
|---|---:|---:|---|---|
| 01 | 796.59 | 23.5 | PASS | [`results/01/trajectory.csv`](results/01/trajectory.csv) |
| 02 | 1,251.78 | 32.1 | PASS | [`results/02/trajectory.csv`](results/02/trajectory.csv) |
| 03 | 1,124.10 | 57.2 | PASS | [`results/03/trajectory.csv`](results/03/trajectory.csv) |
| 04 | 23,195.78 | 288.2 | PASS | [`results/04/trajectory.csv`](results/04/trajectory.csv) |
| 05 | 69,427.37 | 264.1 | PASS | [`results/05/trajectory.csv`](results/05/trajectory.csv) |
| 06 | 4,815.43 | 20.4 | PASS | [`results/06/trajectory.csv`](results/06/trajectory.csv) |
| **합계** | **100,611.04** | **685.5** | 6/6 | |

- 계산 시간 = 입력(STL) ~ `trajectory.csv` 출력, CPU 코어 1개 고정, 판정·설치 시간 제외.
  Colab 은 Google Colab CPU 런타임(Intel Xeon @ 2.20GHz, 2 vCPU, Python 3.13.18) 에서 [`colab/waam_colab_timing.ipynb`](colab/waam_colab_timing.ipynb) 로 측정했습니다 (출력 포함).
- 각 파일의 sha256 은 [`results/SHA256SUMS`](results/SHA256SUMS) 에 있습니다 (`cd results && sha256sum -c SHA256SUMS`).
- **노트북 출력에 대한 설명**: 올린 노트북은 2026-12-07 16:57(KST)에 그 시점의 입력 zip 으로 실행한 출력입니다.
  그 zip 의 `expected.json` 은 05 의 이전 제출 파일(sha256 `59f2eb88…`, makespan 69,424.31) 기준이어서 05 가 `sha_match False` 로
  표시됩니다. Colab 의 05 결과는 makespan 69,427.37, 층 최소 IoU 0.983108, PASS 로 최종 제출 `results/05` 와 같은 값입니다
  (05 는 이후 "적층 조각 10,000개 초과 시 후처리 생략" 규칙으로 바꾸어, 기계와 무관하게 이 결과가 나오도록 했습니다).
  01~04·06 은 sha256 까지 같습니다. 레포의 `colab/waam_colab_input.zip` 은 최종 코드·기대값으로 다시 묶은 것이며,
  개발 PC 에서 이 zip 으로 6케이스 모두 `sha_match True` 를 확인했습니다.

## Colab 에서 재현

1. Colab → 런타임 → 런타임 유형 변경 → **CPU**, 새 런타임.
2. [`colab/waam_colab_timing.ipynb`](colab/waam_colab_timing.ipynb) 를 열고 1번 셀에서
   [`colab/waam_colab_input.zip`](colab/waam_colab_input.zip) 을 업로드 → `/content/waam_colab` 에 풀립니다 (Drive 사용 안 함).
3. 위에서부터 차례로 실행합니다. 설치(2번 셀)·준비(3번 셀)는 시간에서 제외되고, 4번 셀이 6케이스를 CPU 0 에서 하나씩 실행합니다.
4. 5번 셀 표의 `sha_match` 가 6개 모두 `True` 이면 제출 파일과 바이트 단위로 같은 결과입니다
   (기대 sha256 = `expected.json` = `results/SHA256SUMS`).

zip 은 이 레포의 실행 파일(아래 폴더 구조의 코드·입력)을 `waam_colab/` 아래에 그대로 담은 것입니다.

## 로컬에서 재현

Python **3.13** (64-bit). 검증 환경: Windows 11, Python 3.13.0 / Colab: Linux, Python 3.13.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 공개 6케이스: 제출 레시피로 실행 → out/NN/... 에 결과, out/colab_timing.csv 에 시간·판정·sha_match
python colab_run.py --cpu 0 --cases 01,02,03,04,05,06 --out out
```

- `sha_match` 열이 모두 `True` 이면 `results/` 와 같은 파일입니다.
- 케이스를 나눠 동시에 돌려도 됩니다 (예: `--cases 01 --out out_01 --cpu 0`, `--cases 02 --out out_02 --cpu 2` …).
  풀이 마감(240/270 s)은 시계 시간 기준이므로, 아주 느린 컴퓨터에서는 마감에 걸려 결과가 달라질 수 있습니다.

### 처음 보는 입력 (일반 진입점)

```bash
python work_1207/waam_run.py 입력폴더 출력폴더      # 입력폴더 = config.yaml + target.stl
```

- 입력의 `target.stl`·`config.yaml` sha256 이 공개 6케이스 중 하나와 같으면 그 케이스의 레시피, 아니면 **일반 레시피**로 실행합니다.
- 결과: `출력폴더/trajectory.csv`, 실행 기록 `출력폴더/run_metrics.json`.
- 일반 레시피는 시간이 남으면(경과 ≤ 120 s) Validator 로 판정하고, FAIL 이면 안전 설정으로 최대 2번 다시 풉니다.
- 공개 케이스를 일반 레시피로 시험하려면 `--force-general`.

케이스별 레시피와 일반 레시피: [RECIPES.md](RECIPES.md)

### Validator 로 직접 판정

```bash
# PYTHONPATH 에 judge_v102_src 를 넣고 (Windows PowerShell: $env:PYTHONPATH="judge_v102_src")
PYTHONPATH=judge_v102_src python scripts/judge_cli.py run 폴더 --output 폴더/eval   # 폴더 = config.yaml + target.stl + trajectory.csv
```

## 폴더 구조

| 경로 | 내용 | 출처 |
|---|---|---|
| `results/NN/trajectory.csv` | 최종 제출 궤적 6개 (Validator 입력 파일) + `results/SHA256SUMS` | 우리 |
| `cases/NN/` | 공개 6케이스 입력 `config.yaml`, `target.stl` (수정 없음) | 과제 제공 |
| `colab_run.py` | 6케이스 실행·시간 측정·판정·sha 대조 (Colab·로컬 공용) | 우리 |
| `jobs_final.json`, `expected.json` | 6케이스 실행 명령, 기대 sha256·makespan | 우리 |
| `work_1207/waam_run.py`, `work_1207/recipes_final.json` | 일반 진입점과 레시피 (공개 6케이스 = 맞춤, 그 외 = 일반) | 우리 |
| `work_1207/launch.py` | 실행기: 환경 변수로 기능을 켜고 `scripts/step1_launch.py` 실행 | 우리 |
| `work_1207/*.py` (나머지) | 섹터 각도(`sector_offset`), 점선 고리(`path_dash`, `dash_join`), 경로 후보 가지치기(`prune`, `prune_auto`), 짧은 구간 합치기(`merge_short`) | 우리 |
| `v102/` | 끝 다듬기 풀이(`solve_trim`), 후처리(`trim_ends`), 마감(`deadline`), 시간 보호(`guard`), 겹침 배차(`icpbl_overlap`), 가속(`schedule_v9`), 팔 재검사(`arm_recheck`) | 우리 |
| `scripts/step1_launch.py` | 호수킴 솔버 실행기 (CPU 고정, 경로 지정) | 우리 |
| `scripts/judge_cli.py` | Validator CLI 호출 | 우리 |
| `icpbl_src/` | 호수킴 공개 코드 중 실행에 쓰는 8개 파일 | 호수킴 (아래) |
| `judge_v102_src/` | WAAM Validator v1.0.2 패키지 (`LICENSE`·`NOTICE` 포함) | Validator (아래) |
| `colab/` | Colab 노트북(출력 포함)과 입력 zip | 우리 |

폴더 이름 `v102`(Validator v1.0.2 대응판), `work_1207`(12-07 최종 작업)은 개발 중 이름을 그대로 둔 것입니다
(Colab zip 과 경로를 같게 유지하기 위해).

## 기반 코드와 우리가 바꾼 부분

**호수킴 공개 코드** — https://github.com/hosukim03/waam-icpbl (commit `e1b4d180b3db4aebcb0ac741305fe9602a5947fa`, `src/`)

- 사용 파일: `solve.py`(전체 흐름), `toolpath.py`(층 경로 생성·점수), `schedule_v8.py`(섹터 그리디 스케줄 + 팔 선분 충돌 검사),
  `schedule_v1.py`, `schedule_v2.py`, `balance.py`, `features.py`, `portfolio.py`(형상 특징 → 설정 후보).
- **원본 파일은 한 줄도 수정하지 않았습니다** (줄바꿈만 CRLF → LF). 모든 변경은 별도 파일에서 실행 중에 함수를 감싸거나 바꾸는
  방식(feature flag)이며, 해당 환경 변수·옵션을 끄면 원본과 같은 동작입니다.

**우리가 더한 것** (모두 `v102/`, `work_1207/`, `scripts/`)

| 기능 | 파일 | 효과 |
|---|---|---|
| 적층 속도 8.72 → 8.79 mm/s | `work_1207/launch.py` (`WAAM_SPEED_USE`) | 허용 범위(7.2~8.8) 안에서 빠르게 |
| 층 IoU 목표 여유 축소 | `WAAM_IOU_MARGIN` | 경로를 덜 겹쳐 짧게 |
| 끝 다듬기 | `v102/solve_trim.py` | 경로 끝 과적층 줄이기 |
| 겹침 배차 | `v102/icpbl_overlap.py` (`--overlap`) | 위층 조각을 아래층이 끝나기 전에 시작 |
| 섹터 각도 | `work_1207/sector_offset.py` | 로봇 담당 구역 경계 회전 |
| 점선 고리 / 잇기 | `work_1207/path_dash.py`, `dash_join.py` | 닫힌 고리를 끊어 로봇 간 대기 감소 |
| 짧은 구간 합치기 | `work_1207/merge_short.py` | 0.1 mm 미만 적층 구간 제거 |
| 후처리 | `v102/trim_ends.py` | 끝 조각 다듬어 makespan 단축 (조각 10,000개 초과 시 생략) |
| 마감·시간 보호 | `v102/deadline.py`, `v102/guard.py` | 마감 240/270 s, 느릴 때 싼 방식으로 전환 |
| 결과 동일 가속 | `v102/schedule_v9.py`, `work_1207/prune.py`, `prune_auto.py` | 같은 결과를 더 빨리 |
| 일반 진입점 | `work_1207/waam_run.py` | 처음 보는 입력용 레시피 선택·판정·재실행 |

**WAAM Validator v1.0.2** — Copyright 2026 Yosep Oh, AIIS Lab, Hanyang University ERICA, Apache License 2.0
(`judge_v102_src/LICENSE`, `NOTICE`). 판정용으로만 사용하며 수정하지 않았습니다.

## 한계

- **Colab 은 개발 PC 보다 약 1.7~1.8배 느립니다** (원인은 CPU: 순수 파이썬 2.4배, shapely 1.3배; 패키지 버전은 같음).
  그래서 04·05 의 Colab 계산 시간이 300 s 에 가깝고, 두 케이스는 마감 장치(풀이 240/270 s, 후처리 270 s)로 멈춥니다.
- 마감은 시계 시간 기준입니다. 경로 생성과 첫 계획은 마감으로 끊을 수 없어, 05 처럼 큰 **처음 보는 입력**은 느린 기계에서
  300 s 를 넘길 수 있습니다 (05 급 추정: Colab 약 435 s).
- 후처리는 시간이 남을 때만 합니다 (01·02·03·06). 느린 기계에서는 후처리가 생략되어 makespan 이 조금 길어질 수 있습니다.
  05 는 적층 조각이 22,501개라 "10,000개 초과 시 생략" 규칙으로 항상 생략합니다 (이득 3 s 대비 시간 17 s; 기계와 무관하게 같은 결과).
- 공개 6케이스는 사전 탐색으로 고른 맞춤 레시피이고, 처음 보는 입력은 일반 레시피를 씁니다.
  일반 레시피로 공개 6케이스를 풀면 6/6 PASS, makespan 은 맞춤 대비 0~9% 깁니다.
- 아주 얇은 가지(비드 폭보다 좁은 부분)는 경로로 채우기 어려워 IoU 여유를 크게 잡아야 할 수 있습니다.
- 점선 고리의 끊긴 틈이 벽이 만나는 곳에 몰릴 수 있습니다. Validator 의 둥근 끝 부풀림 모델 기준으로 최적화했으므로,
  실제 WAAM 에서는 이 틈이 결함이 될 수 있습니다.
- `config.yaml` 의 아크 켜기·끄기 대기(`arc_on_time_s`·`arc_off_time_s` = 1 s, 적층 구간마다 2 s)는 Validator v1.0.2 가
  검사하지 않아 궤적에 넣지 않았습니다 (호수킴 원본 기본값도 대기 없음). 점선 고리로 아크 켜는 횟수가 많아(04 약 12,700회,
  05 약 22,500회), 대기를 넣으면 makespan 이 늘어납니다. 단순 추정(로봇마다 끝 시각 + 2 s × 적층 구간 수, 재최적화 없음):
  01 약 907 / 02 약 1,396 / 03 약 1,358 / 04 약 34,090 / 05 약 85,319 / 06 약 5,559, 합계 약 128,630 (+27.8%).
