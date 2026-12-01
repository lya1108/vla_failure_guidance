# VLA Failure Guidance (Failure-Gradient Guidance) — 코드

LIBERO에서 frozen π0.5의 첫 파지 실패를 줄이기 위한 연구 코드다. 연구는 다음 순서로 진행했다.
1. 궤적 조건부 실패 예측기(TC failure predictor)를 학습한다.
2. π0.5의 디노이징 중 그 예측기의 기울기로 행동을 수정한다(test-time guidance).

이 저장소에는 **현재 연구에 쓰는 코드만** 있다. 데이터, 체크포인트, 결과 파일, 영상은 포함하지 않는다.

## 폴더 구조
```
common/              π0.5 실행·기록 공용 도구
  vla_setup.py       π0.5 체크포인트 로딩 (Pi05Steer)
  token_tap.py       π0.5 prefix·suffix 토큰 추출
  conditions.py      매 스텝 상태 기록 (StateLogger: 접촉, 받침, 물체 위치·자세, 그리퍼, 목표 술어)
  jb.py              공동연구자 fasi 저장소 연결 (읽기 전용 import)
failure_guidance/    연구 본체 (데이터·결과 폴더도 이 아래에 둔다)
```

## 구성 요소
| 이름 | 설명 | 코드 |
|---|---|---|
| base failure predictor | π0.5 action expert hidden(디노이징 10단계 × 행동 토큰 50 평균, 1024) → 선형. π0.5 1,000 에피소드의 최종 실패로 학습. 과제별 LOTO 헤드. TC 예측기의 학습 정답을 만드는 데만 쓴다 | `failure_guidance/tc_collect.py`(`build_heads`), `failure_guidance/base_predictor.py` |
| TC failure predictor | [prefix latent(6144) → fold별 PCA, 행동 50×7] → MLP(128-128-1) → 미래 실패 위험 점수 | `failure_guidance/tc_train_v2reg.py`(Net, prep, fit), `failure_guidance/tc_train_cf.py`(LOTO 학습) |
| Failure-Gradient Guidance | π0.5 디노이징 10단계마다 clean estimate에 대한 −∇f를 더함. Full / Position (Masked) / Position + Rotation (Masked) / Position (Renormalized) + Random 대조군. 첫 그리퍼 닫힘 전까지만 적용 | `failure_guidance/action_dim_ablation/run_ablation.py`, `failure_guidance/fullep_eval/run_fullep.py` |

## 파이프라인 (`failure_guidance/`)
| 단계 | 내용 | 코드 |
|---|---|---|
| 1. 기본 에피소드 수집 | 20개 과제 × 초기 상태 50개 = 1,000 에피소드 | `collect_safe.py`(stage2_A), `collect_stage3.py`(stage3_A) |
| 2. base failure predictor | 1,000 에피소드로 과제별 LOTO 선형 헤드 학습 | `tc_collect.py`(`build_heads`), `base_predictor.py` |
| 3. 분기 상태 풀 | 첫 닫힘 직전 정책 호출 300개 | `tc_collect.py`(`build_pool`) |
| 4. hard state 선별용 후보 실행 | π0.5 후보·스크립트 파지 후보 실행 | `tc_collect.py`, `tc_collect_v2.py`, `tc_collect_mix.py`, `tc_scripted.py`, `pilot_bon.py`, `pilot_bon2.py`(첫 파지 판정 `judge2`), `restore_fix.py` |
| 5. prefix latent | 분기 상태별 prefix 토큰 → agg6144 | `tc_extract_prefix.py` |
| 6. 반사실 데이터 | hard state 119개 × 변형 26개 = 3,094 롤아웃 | `tc_cf_full.py` |
| 7. TC 예측기 학습 | LOTO 14 fold × 시드 3. 타깃 = 롤아웃 전체 호출의 base failure predictor 점수 평균 | `tc_train_cf.py` |
| 8. 가이던스 평가 | 66스텝 창 평가, 전체 스텝 평가 (119 상태 × 8 조건) | `action_dim_ablation/`, `fullep_eval/` |

## 분석·Ablation (`failure_guidance/` 아래)
| 디렉터리 | 내용 |
|---|---|
| `exp1_condition/` | Exp 1: 입력 조건 추가 (proprio, 공간 특징, 이력) |
| `exp2_architecture/` | Exp 2: MLP / TCN / GRU / Transformer |
| `target_ablation/` | Exp 3: 학습 타깃 (고정 구간 평균, 닫힘 직후 점수, 첫 파지 라벨) |
| `exp4_state_trajectory_fusion/` | Exp 4: Two-Stream, Gated Fusion, Cross-Attention, Exp1-C 복원 (`train_exp1c.py`) |
| `exp4_state_trajectory_fusion/followup_gated_ps/` | Exp 4 후속: Gated + Proprio + Spatial, 상태 입력에 따른 기울기 분석 |
| `action_dim_ablation/` | 행동 차원별 가이던스, 지름길 탐침 (`shortcut_probe.py`, `shortcut_data/`) |
| `fullep_eval/` | 전체 스텝 평가 실행·판정·통계 |
| `guidance_detail/` | 가이던스 사례 상세 기록 (기울기, 궤적) |
| `analysis_guidance_cases/` | 가이던스 성공/실패 상태 비교 |
| `ours_bias_analysis/` | 조기 닫힘 편향의 원인 분석 (폴더명은 예전 호칭 그대로) |
| `postgrasp_analysis/` | 파지 이후 실패 분석 |
| `failure_taxonomy/` | 기존 1,000 에피소드의 실패 유형 분포 |

## 실행 환경과 외부 의존성 (이 저장소에 없음)
- **환경:** conda `fasi`, `MUJOCO_GL=egl`, GPU 1장.
- **경로 규칙:** 데이터와 결과 폴더(`data/`, `results_*`, 각 실험의 `results/`·`out/`·`ckpt/`)는 `failure_guidance/` 아래에 두는 것을 전제로 한다. 코드는 `FG_ROOT = Path(__file__).resolve().parents[n]`으로 이 위치를 찾는다.
- **환경 변수:**

  | 변수 | 용도 |
  |---|---|
  | `FASI_ROOT` | 공동연구자 `fasi` 저장소 위치. `fasi.vla.pi05_steer`(π0.5 로딩·디노이징), `fasi.envs.libero_env`(LIBERO 래퍼), 스크립트 파지용 Planner(`scripts/exp_libero_loop_v2c.py`)를 읽기 전용으로 import한다. 포함하지 않음 |
  | `PI05_CKPT` | π0.5 체크포인트 `lerobot/pi05_libero_finetuned` |
  | `PALIGEMMA_TOKENIZER` | PaliGemma 토크나이저 |

- **포함하지 않는 것:** 수집 데이터, 학습된 예측기 체크포인트, 결과 파일, 영상.
- **제외한 코드:**
  - 초기 단계의 SAFE 비교 코드: 공식 SAFE 구현을 import한다.
  - 초기 단계의 실패 감지기 코드.
  - `collect_safe.py`가 읽는 에피소드 목록(`xattn_detector/data/holdout_ext/episodes.jsonl`)은 예전 폴더 기준 경로이며, 데이터와 함께 준비해야 한다.

## 실행 순서 (요약)
파이프라인 표의 1 → 8 순서로 실행한다. 각 스크립트 상단 docstring에 입력, 출력, 규칙이 적혀 있고, 대부분 `--smoke`로 소규모 점검을 먼저 할 수 있다.
