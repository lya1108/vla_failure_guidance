"""첫 파지 성공 후 과제 실패 원인 분석 (저장 데이터만, 롤아웃 없음). 대상: action_dim_ablation out/pilot(28 상태 x 28 조건) + out/full91(91 x 8)의 첫 파지 성공 롤아웃.
롤아웃 종료 규칙(기존과 같음): 과제 성공 즉시 / 첫 연속 닫힘 후 66 스텝 / 닫힘 없이 120 스텝 / 과제 max_steps.
닫힘 이후 구간 분류(매 스텝 기록 기반):
  holding = 목표 물체 접촉(touch) & 그리퍼 닫힘(opening<0.04가 아니라 물체를 쥔 폭 >0.005)  /  lift = 물체 높이 − 닫힘 순간 높이
  유형: 과제 성공 / 끝까지 쥐고 들어 올린 채 시간 종료 / 쥐었다가 놓침(접촉 상실 + 물체 높이 하강) / 들어 올리지 못함(접촉 유지·높이 변화 <2cm) / 기타.
목표 위치(바구니·선반 등)까지 거리는 저장되지 않아 계산 불가."""
import numpy as np, pandas as pd
from pathlib import Path
FG_ROOT = Path(__file__).resolve().parents[1]  # 저장소의 failure_guidance/ (데이터·결과 폴더도 여기 아래에 둔다)
B = (FG_ROOT / "action_dim_ablation/out"); OUT = (FG_ROOT / "postgrasp_analysis")
POOL = pd.read_csv(str(FG_ROOT / "results_tc/state_pool.csv")).set_index("order")
MAXS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
def fa(g):
    for t in range(len(g)):
        if g[t] > 0 and (g[t - 1] if t > 0 else -1.0) <= 0 and len(g) - t >= 5 and all(x > 0 for x in g[t:t + 5]): return t
    return None
rows = []
for tag in ("pilot", "full91"):
    S = pd.read_csv(B / tag / "summary.csv"); S = S[S.grasp]
    for o, x in S.groupby("order"):
        z = np.load(B / tag / f"o{o:03d}.npz", allow_pickle=True); t0 = int(z["t0"]); suite = POOL.loc[o, "task"].split("/")[0]
        for _, r in x.iterrows():
            c = r.cond; e, ob, op, tch, nth, g = z[f"{c}|eef"], z[f"{c}|obj"], z[f"{c}|opening"], z[f"{c}|touch"], z[f"{c}|nother"], z[f"{c}|gcmd"]
            a = fa(list(g)); n = len(g); i0 = a + 1
            post = slice(i0, len(e)); h = ob[post, 2] - ob[i0, 2]; held = tch[post] & (op[post] > 0.005)
            end_reason = "과제 성공" if r.success else ("닫힘 후 66스텝 종료" if a is not None and n - a >= 66 else ("max_steps" if t0 + n >= MAXS[suite] else "기타"))
            last20 = slice(max(i0, len(e) - 20), len(e))
            held_end = bool(tch[last20].mean() > 0.5); lift_max = float(h.max()) if len(h) else 0.0; lift_end = float(h[-1]) if len(h) else 0.0
            lost = (not held_end) and held.any()
            if r.success: typ = "과제 성공"
            elif held_end and lift_end > 0.02: typ = "들어 올린 채 시간 종료"
            elif held_end: typ = "쥐었지만 못 들어 올림"
            elif lost and lift_max > 0.02: typ = "들었다가 놓침"
            elif lost: typ = "들기 전 놓침"
            else: typ = "기타"
            rows.append(dict(set=tag, order=o, task=r.task, cond=c, success=bool(r.success), type=typ, end_reason=end_reason, anchor=a, n_steps=n, t0=t0, post_steps=len(e) - i0,
                             lift_max_cm=lift_max * 100, lift_end_cm=lift_end * 100, held_frac=float(held.mean()) if len(held) else 0.0, held_end=held_end,
                             max_other=int(nth[post].max()) if len(nth[post]) else 0, eef_travel_post_cm=float(np.linalg.norm(np.diff(e[post], axis=0), axis=1).sum() * 100)))
D = pd.DataFrame(rows); D.to_csv(OUT / "grasp_rollouts.csv", index=False)
print(f"첫 파지 성공 롤아웃 {len(D)} (상태 {D.order.nunique()}), 과제 성공 {D.success.sum()}")
print("\n[종료 사유]"); print(pd.crosstab(D.type, D.end_reason).to_string())
print("\n[실패 유형 x 과제군]"); D["suite"] = D.task.str.split("/").str[0]; print(pd.crosstab(D.type, D.suite).to_string())
print("\n[유형별 중앙값]"); print(D.groupby("type")[["post_steps", "lift_max_cm", "lift_end_cm", "held_frac", "max_other", "eef_travel_post_cm"]].median().round(2).to_string())
print("\n[과제별 유형]"); print(pd.crosstab(D.task, D.type).to_string())
key = ["A_full", "A_pos", "A_pos+rot", "B_pos", "RB_pos", "rand32"]
print("\n[주요 조건별 유형 (첫 파지 성공 롤아웃 중)]"); print(pd.crosstab(D[D.cond.isin(key)].cond, D[D.cond.isin(key)].type).to_string())
