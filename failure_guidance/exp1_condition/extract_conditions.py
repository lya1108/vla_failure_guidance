"""Exp 1 condition 추출 (학습 없음). 기존 코드·데이터 수정 없음. 출력 exp1_condition/conditions.npz, extract_check.csv.
대상: results_cf_full 의 119 상태. 분기 시점 t0 = 10*k (상태 풀 k).
(1) Proprio 15 = π0.5 입력 state8 [eef pos 3, eef axis-angle 3, gripper qpos 2] + 팔 관절 각도 7 (rad).
    저장 행동(각 청크 앞 10스텝)을 개루프 재생해 t0 에서 읽는다(물리 결정적, 렌더 무관).
    검증: 재생 eef·opening·wrist 가 기반 데이터의 저장값(t0 직전 스텝 기록)과 일치하는지.
(2) Temporal(과거 정보만, t0 이전): eef 변위(t0 기준 10/20/30 스텝 전, 9) + 그리퍼 opening(t0-1, -11, -21, 3)
    + 직전에 실행한 행동 10스텝(70) = 82.  기록이 모자라면 가장 이른 값으로 채우고 마스크 기록.
(3) 점수 이력용 latent: 호출 k-3..k 의 suf_mean(4 x 1024) -> 학습 때 fold 헤드로 점수화(현재 호출 k 포함, 모자라면 앞쪽 반복).
    Test-time: 매 정책 호출에서 π0.5 forward 가 이미 suf_mean 을 내므로 추가 VLA 호출 없음, 선형 헤드만 추가.
privileged(물체 위치·접촉)는 읽지 않는다."""
import json, sys
import numpy as np, pandas as pd
from pathlib import Path
FG_ROOT = Path(__file__).resolve().parents[1]  # 저장소의 failure_guidance/ (데이터·결과 폴더도 여기 아래에 둔다)
SR = FG_ROOT; sys.path.insert(0, str(SR))
import tc_collect as TC  # noqa (jb 경로 설정)
from fasi.envs.libero_env import LiberoTask
OUT = SR / "exp1_condition"
st = json.load(open(SR / "results_cf_full/full/states.json")); P = pd.read_csv(SR / "results_tc/state_pool.csv")
PR, TMP, TMASK, LH, LHM, chk = [], [], [], [], [], []
task = None; cur = None
for o in st:
    r = P.iloc[o]; suite, tid = r.task.split("/")[0], int(r.task.split("/t")[1]); init, k = int(r.init), int(r.k); t0 = 10 * k
    z = np.load(SR / "data" / r.src / f"{suite}_t{tid}_i{init}.npz"); A = z["actions"]
    if cur != (suite, tid):
        if task is not None: task.close()
        task = LiberoTask(suite, tid); cur = (suite, tid)
    task.reset(init)
    for kk in range(k):
        for j in range(10): task.step(A[kk, j])
    e = task.e; q = e.sim.data.qpos[e.robots[0]._ref_joint_pos_indexes].copy()
    s8 = task.state8(); PR.append(np.concatenate([s8, q]).astype(np.float32))
    i = t0 - 1  # 저장 기록 index: step i+1 직후
    chk.append(dict(order=o, task=r.task, init=init, t0=t0, eef_dev=float(np.abs(task.eef() - z["eef"][i]).max()), opening_dev=float(abs(task.opening() - z["opening"][i])),
                    wrist_dev_deg=float(abs(np.degrees(q[6]) - z["wrist"][i]))))
    eef, op = z["eef"], z["opening"]; idx = lambda j: max(j, 0); m = []
    disp = [];
    for back in (10, 20, 30):
        j = i - back; m.append(j >= 0); disp.append(eef[i] - eef[idx(j)])
    ops = [op[idx(i - b)] for b in (0, 10, 20)]; m += [i - b >= 0 for b in (0, 10, 20)]
    last = A[k - 1, :10].reshape(-1) if k >= 1 else np.zeros(70, np.float32); m.append(k >= 1)
    TMP.append(np.concatenate([np.concatenate(disp), ops, last]).astype(np.float32)); TMASK.append(m)
    sm = z["suf_mean"]; ks = [max(k - b, 0) for b in (3, 2, 1, 0)]; LH.append(sm[ks].astype(np.float32)); LHM.append([k - b >= 0 for b in (3, 2, 1, 0)])
    print(f"o{o:03d} {r.task} i{init} t0={t0} eef_dev {chk[-1]['eef_dev']:.1e} opening_dev {chk[-1]['opening_dev']:.1e} wrist_dev {chk[-1]['wrist_dev_deg']:.1e}", flush=True)
if task is not None: task.close()
np.savez(OUT / "conditions.npz", orders=np.array(st), PR=np.array(PR), TMP=np.array(TMP), TMASK=np.array(TMASK), LH=np.array(LH), LHM=np.array(LHM),
         PR_names=np.array(["eef_x", "eef_y", "eef_z", "aa_x", "aa_y", "aa_z", "grip_q1", "grip_q2"] + [f"joint{j+1}" for j in range(7)]))
C = pd.DataFrame(chk); C.to_csv(OUT / "extract_check.csv", index=False)
print(f"\n상태 {len(C)} | eef 최대차 {C.eef_dev.max():.2e} | opening 최대차 {C.opening_dev.max():.2e} | wrist 최대차(deg) {C.wrist_dev_deg.max():.2e}")
print("과거 기록 부족(패딩) 비율:", np.round(1 - np.array(TMASK).mean(0), 3).tolist(), "| 점수 이력 패딩 비율:", np.round(1 - np.array(LHM).mean(0), 3).tolist())
