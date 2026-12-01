# Failure-Gradient Guidance (코드)

LIBERO에서 frozen π0.5의 첫 파지 실패를 줄이기 위해 다음 순서로 진행한 연구의 코드다.
1. 궤적 조건부 실패 예측기(TC failure predictor)를 학습한다.
2. 디노이징 중 그 예측기의 기울기로 행동을 수정한다(test-time guidance).

이 저장소에는 **코드만** 있다. 데이터, 체크포인트, 결과 파일, 영상은 포함하지 않는다.

## 구성 요소
| 이름 | 설명 | 코드 |
|---|---|---|
| base failure predictor | π0.5 action expert hidden(1024) → 선형. π0.5 1,000 에피소드의 최종 실패로 학습. 과제별 LOTO 헤드. TC 예측기의 학습 정답을 만드는 데만 쓴다 | `safe_repro/run.py`, `safe_repro/tc_collect.py` (`build_heads`, 저장 파일명 `ours_loto_heads.npz`) |
| TC failure predictor | [prefix latent(6144) → fold별 PCA, 행동 50×7] → MLP(128-128-1) → 미래 실패 위험 점수 | `safe_repro/tc_train_v2reg.py`(Net, prep, fit), `safe_repro/tc_train_cf.py`(LOTO 학습) |
| Failure-Gradient Guidance | π0.5 디노이징 10단계마다 clean estimate에 대한 −∇f를 더함. Full / Position (Masked) / Position + Rotation (Masked) / Position (Renormalized) + Random 대조군. 첫 그리퍼 닫힘 전까지만 적용 | `safe_repro/action_dim_ablation/run_ablation.py`, `safe_repro/fullep_eval/run_fullep.py` |

## 파이프라인과 코드
| 단계 | 내용 | 코드 |
|---|---|---|
| 1. π0.5 실행·latent 추출 | π0.5 로딩, prefix·suffix 토큰 훅, 매 스텝 상태 기록 | `reward_guidance/vla_setup.py`, `xattn_detector/token_tap.py`, `xattn_detector/conditions.py` |
| 2. 기본 에피소드 수집 | 20개 과제 × 초기 상태 50개 = 1,000 에피소드 (stage2_A 360 + stage3_A 640) | `safe_repro/collect_safe.py`, `safe_repro/collect_stage3.py` |
| 3. base failure predictor | 학습·평가, SAFE 공식 구현과 비교 | `safe_repro/run.py`, `safe_repro/analyze.py` |
| 4. 분기 상태 풀 | 1,000 에피소드에서 첫 닫힘 직전 호출 300개 | `safe_repro/tc_collect.py` (`build_pool`) |
| 5. 후보 수집 (hard state 선별용) | π0.5 후보·스크립트 파지 후보 실행 | `safe_repro/tc_collect.py`, `tc_collect_v2.py`, `tc_collect_mix.py`, `tc_scripted.py`, `pilot_bon.py`, `pilot_bon2.py`(첫 파지 판정 `judge2`), `restore_fix.py` |
| 6. prefix latent 추출 | 분기 상태별 prefix 토큰 → agg6144 | `safe_repro/tc_extract_prefix.py` |
| 7. 반사실 데이터 | hard state 119개 × 변형 26개 = 3,094 롤아웃 (π0.5 원본, 보간 11, 다른 경로 4, 위치 섭동 8, 그리퍼 시점 ±5) | `safe_repro/tc_cf_full.py` |
| 8. TC 예측기 학습 | LOTO 14 fold × 시드 3. 타깃 = 롤아웃 전체 호출의 base failure predictor 점수 평균 | `safe_repro/tc_train_cf.py` |
| 9. 가이던스 평가 | 66스텝 창 평가, 전체 스텝 평가 (119 상태 × 8 조건) | `safe_repro/tc_guidance.py`, `action_dim_ablation/`, `fullep_eval/` |

## 분석·Ablation 실험
| 디렉터리 | 내용 |
|---|---|
| `safe_repro/exp1_condition/` | Exp 1: 입력 조건 추가 (proprio, 공간 특징, 이력) |
| `safe_repro/exp2_architecture/` | Exp 2: MLP / TCN / GRU / Transformer |
| `safe_repro/target_ablation/` | Exp 3: 학습 타깃 (고정 구간 평균, 닫힘 직후 점수, 첫 파지 라벨) |
| `safe_repro/exp4_state_trajectory_fusion/` | Exp 4: Two-Stream, Gated Fusion, Cross-Attention, Exp1-C 복원 (`train_exp1c.py`) |
| `safe_repro/exp4_state_trajectory_fusion/followup_gated_ps/` | Exp 4 후속: Gated + Proprio + Spatial, 상태 입력에 따른 기울기 분석 |
| `safe_repro/action_dim_ablation/` | 행동 차원별 가이던스, 지름길 탐침 (`shortcut_probe.py`, `shortcut_data/`) |
| `safe_repro/fullep_eval/` | 전체 스텝 평가 실행·판정·통계 |
| `safe_repro/guidance_detail/` | 가이던스 사례 상세 기록 (기울기, 궤적) |
| `safe_repro/analysis_guidance_cases/` | 가이던스 성공/실패 상태 비교 |
| `safe_repro/ours_bias_analysis/` | 조기 닫힘 편향의 원인 분석 |
| `safe_repro/postgrasp_analysis/` | 파지 이후 실패 분석 |
| `safe_repro/failure_taxonomy/` | 기존 1,000 에피소드의 실패 유형 분포 |
| `paper_figures/` | 논문 그림 생성 스크립트 (nf1~nf4) |

## 실행 환경과 외부 의존성 (이 저장소에 없음)
- **환경:** conda `fasi`, `MUJOCO_GL=egl`, GPU 1장.
- **경로:** 코드 안의 경로는 원래 작업 환경 기준 절대 경로다(`/home/nuri/yuna/...`). 다른 환경에서 실행하려면 경로를 바꿔야 한다.
- **외부 코드 (공동연구자 저장소 `fasi`, 읽기 전용으로 import, 포함하지 않음):**
  - `fasi.vla.pi05_steer` (π0.5 로딩, 디노이징)
  - `fasi.envs.libero_env` (LIBERO 환경 래퍼)
  - 스크립트 파지용 `Planner` (`scripts/exp_libero_loop_v2c.py`)
  - 연결 코드: `safe_detector/jb.py`
- **SAFE 공식 구현:** `vla-safe/SAFE`, `run.py`가 `_ext/safe_official`에서 import한다. Python 3.12 호환 1줄 패치가 `safe_repro/safe_official_py312.patch`에 있다. 이 비교는 공식 코드로 학습한 예비 설정이며, SAFE 재현을 주장하지 않는다.
- **체크포인트·데이터 (포함하지 않음):**
  - π0.5 체크포인트 `lerobot/pi05_libero_finetuned`
  - 수집 데이터(`data/`, `results_*`)
  - 학습된 예측기 체크포인트

## 실행 순서 (요약)
수집 → 2 → 3 → 4~5 → 6 → 7 → 8 → 9 순서로 실행한다. 각 스크립트 상단 docstring에 입력, 출력, 규칙이 적혀 있다. 대부분 `--smoke` 옵션으로 소규모 점검을 먼저 할 수 있다.
