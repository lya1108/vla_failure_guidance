"""fullep_eval/out/<tag> 분석: 최종 과제 성공(최대 스텝까지), 첫 파지(기존 창·규칙), 기존 66스텝 창 성공, 재파지 성공,
파지 이후 사건 시퀀스(최초 실패 원인 + 이후 사건), 같은 상태 조건별 비교(경로·파지 위치/자세·닫힘 시점·물체 안정성·이동/배치), 통계.
사건 정의(목표 물체 = 목표 조건 첫 번째 물체, 매 스텝 기록 기반):
  held = 목표 물체 접촉 & 지지 안 됨 & 그리퍼 폭>0.005 / lift = 물체 높이 − 분기 시점 높이 / 영역 거리 = 목표 물체–목표 영역 수평 거리
  첫 파지 실패 / 이동 중 낙하(2cm 이상 든 뒤 접촉 상실, 영역에서 10cm 밖) / 잘못된 배치(영역 10cm 안에서 놓았는데 목표 조건 거짓)
  불안정 파지(쥔 구간에서 2cm 이상 못 들고 접촉 상실, 또는 쥔 구간 접촉 끊김 3회 이상) / 후속 물체 실패(목표 조건 일부만 참) / 시간 초과(끝까지 쥐거나 이동 중)
규칙에 안 맞으면 '불확실' -> 영상 확인 대상."""
import sys, numpy as np, pandas as pd, json
from pathlib import Path
FG_ROOT = Path(__file__).resolve().parents[1]  # 저장소의 failure_guidance/ (데이터·결과 폴더도 여기 아래에 둔다)
from scipy.stats import binomtest
from scipy.spatial.transform import Rotation as Rot
tag = sys.argv[1] if len(sys.argv) > 1 else "full"; O = Path(f"{FG_ROOT}/fullep_eval/out/{tag}"); A = O / "analysis"; A.mkdir(exist_ok=True); rng = np.random.default_rng(0)
PILOT = {0, 96, 114, 144, 167, 168, 269, 16, 29, 98, 102, 125, 153, 170, 177, 183, 188, 233, 235, 251, 258, 36, 45, 256, 90, 145, 180, 285}
CONDS = ["base", "A_full", "A_pos", "RA_pos", "A_pos+rot", "RA_pos+rot", "B_pos", "RB_pos"]; PAIRS = [("A_pos", "RA_pos"), ("A_pos+rot", "RA_pos+rot"), ("B_pos", "RB_pos")]
S = pd.read_csv(O / "summary.csv")
# 기존 종료 규칙 보정: 120 스텝 안에 첫 연속 닫힘이 없으면(anchor>=116) 기존 실행은 120 스텝에서 끝나 '닫힘없음' 이었다.
late = S.anchor.isna() | (S.anchor >= 116)
S.loc[late & S.anchor.notna(), "result"] = "닫힘없음"; S.loc[late & S.anchor.notna(), "grasp"] = False
S.loc[late, "success_old_window"] = S.loc[late, "success"] & (S.loc[late, "n_steps"] <= 120)
print("기존 규칙 보정(120 스텝 이후 첫 닫힘 -> 닫힘없음):", int((late & S.anchor.notna()).sum()), "롤아웃")
def fa(g):
    for t in range(len(g)):
        if g[t] > 0 and (g[t - 1] if t > 0 else -1.0) <= 0 and len(g) - t >= 5 and all(x > 0 for x in g[t:t + 5]): return t
    return None
def runs(b):
    b = np.asarray(b, bool); idx = np.flatnonzero(np.diff(np.r_[0, b.astype(int), 0])); return list(zip(idx[::2], idx[1::2]))
rows = []
for o, x in S.groupby("order"):
    z = np.load(O / f"o{o:03d}.npz", allow_pickle=True); goal = [str(g).split() for g in z["goal"]]; allobj = list(z["allobj"]); regions = list(z["regions"]); gobjs = list(z["gobjs"])
    tgt = goal[0][1]; ti = allobj.index(tgt) if tgt in allobj else 0; gi_ = gobjs.index(tgt); reg = goal[0][2] if len(goal[0]) > 2 else None; ri = regions.index(reg) if reg in regions else None
    for _, r in x.iterrows():
        c = r.cond; e, eq, op, g = z[f"{c}|eef"], z[f"{c}|eefq"], z[f"{c}|opening"], z[f"{c}|gcmd"]; P = z[f"{c}|allobj"]; Q = z[f"{c}|allobjq"]
        tch, sup, pred = z[f"{c}|gtouch"][:, gi_], z[f"{c}|gsupport"][:, gi_], z[f"{c}|pred"]; R_ = z[f"{c}|regions"]
        ob = P[:, ti]; lift = ob[:, 2] - ob[0, 2]; held = tch & ~sup & (op > 0.005); dreg = np.linalg.norm(ob[:, :2] - R_[:, ri, :2], axis=1) if ri is not None else np.full(len(ob), np.nan)
        a = fa(list(g)); d = dict(order=o, task=r.task, set="파일럿28" if o in PILOT else "신규91", cond=c, first=r.result, first_grasp=bool(r.grasp), success=bool(r.success), success_old=bool(r.success_old_window),
                                  regrasp_success=bool(r.success and not r.grasp), n_steps=int(r.n_steps), budget=int(r.max_steps - r.t0), anchor=a)
        if a is not None and a + 1 < len(e):
            rel = e[a + 1] - ob[a + 1]; Rm = Rot.from_quat(eq[a + 1]).as_matrix(); d.update(close_xy=float(np.linalg.norm(rel[:2])), close_dz=float(rel[2]), close_tilt=float(np.degrees(np.arccos(abs(Rm[2, 2])))))
        d["path_pre_close_cm"] = float(np.linalg.norm(np.diff(e[: (a + 1 if a is not None else len(e))], axis=0), axis=1).sum() * 100)
        hs = runs(held); d["n_hold_segments"] = len(hs); d["max_lift_cm"] = float(lift.max() * 100)
        if hs:
            s0, s1 = hs[0]; seg = slice(s0, s1); qt = Q[seg, ti]; ang = [np.degrees(2 * np.arccos(min(1, abs(np.dot(qt[0], q_))))) for q_ in qt]
            d.update(hold1_len=s1 - s0, hold1_lift_cm=float(lift[seg].max() * 100), hold1_obj_rot_deg=float(max(ang)), hold1_release_dreg_cm=float(dreg[s1 - 1] * 100) if ri is not None else np.nan,
                     hold1_start=int(s0), hold1_flicker=int(sum(1 for (a_, b_) in runs(tch[s0:]) if b_ - a_ < 5)))
        ftrue = [int(np.argmax(pred[:, k])) if pred[:, k].any() else None for k in range(pred.shape[1])]; d["first_goal_true_step"] = min([f for f in ftrue if f is not None], default=None)
        d["n_goal_true_end"] = int(pred[-1].sum()); d["n_goal"] = pred.shape[1]
        ev = []
        if not r.grasp: ev.append("첫 파지 실패")
        for k, (s0, s1) in enumerate(hs):
            lifted = lift[s0:s1].max() > 0.02; near = (dreg[s1 - 1] < 0.10) if ri is not None else False; end = s1 >= len(held)
            if end: ev.append("시간 초과(쥔 채)" if not r.success else "성공"); continue
            if not lifted: ev.append("불안정 파지(못 들고 놓침)")
            elif near and not pred[min(s1 + 10, len(pred) - 1)].all(): ev.append("잘못된 배치" if pred.shape[1] == 1 or not pred[min(s1 + 10, len(pred) - 1)].any() else "배치(일부 목표)")
            elif not near: ev.append("이동 중 낙하")
        if not r.success and pred.shape[1] > 1 and pred[-1].any(): ev.append("후속 물체 실패")
        if not r.success and not hs and r.grasp: ev.append("불확실(쥔 기록 없음)")
        if not r.success and (not ev or ev == ["첫 파지 실패"]) and r.grasp: ev.append("불확실")
        if not r.success and hs and not any(k_.startswith(("시간", "불안정", "잘못", "이동", "후속", "배치")) for k_ in ev): ev.append("불확실")
        d["events"] = " > ".join(ev); d["first_cause"] = next((k_ for k_ in ev if k_ != "성공"), "") if not r.success else ""
        rows.append(d)
D = pd.DataFrame(rows); D["first_attempt"] = D.success & D.first_grasp; D["recovered"] = D.success & ~D.first_grasp; D.to_csv(A / "rollouts.csv", index=False)
def stats(df, name):
    n = df.order.nunique(); print(f"\n===== {name} ({n} 상태) =====")
    T = df.groupby("cond").agg(첫파지=("first_grasp", "sum"), 과제_새조건=("success", "sum"), 첫시도성공=("first_attempt", "sum"), 복구성공=("recovered", "sum"), 과제_기존66창=("success_old", "sum"), 재파지성공=("regrasp_success", "sum"),
                               닫힘시점=("anchor", "median"), 수평오차cm=("close_xy", lambda v: v.median() * 100), 수직오차cm=("close_dz", lambda v: v.median() * 100), 기울기=("close_tilt", "median")).reindex(CONDS)
    print(T.round(2).to_string()); out = []
    for gname, rname in PAIRS + [(c, "base") for c in CONDS[1:]] + [(c, "A_full") for c in ["A_pos", "A_pos+rot", "B_pos"]]:
        if gname not in set(df.cond) or rname not in set(df.cond): continue
        a = df[df.cond == gname].set_index("order"); b = df[df.cond == rname].set_index("order").reindex(a.index)
        for met in ("first_attempt", "success", "first_grasp"):
            x_, y_ = a[met].astype(int).values, b[met].astype(int).values; dd = x_ - y_; n10, n01 = int(((x_ == 1) & (y_ == 0)).sum()), int(((x_ == 0) & (y_ == 1)).sum())
            bs = rng.choice(dd, (5000, len(dd))).mean(1); out.append(dict(비교=f"{gname} vs {rname}", 지표=met, 차이=dd.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), 앞만=n10, 뒤만=n01,
                                                                          p=binomtest(n10, n10 + n01).pvalue if n10 + n01 else 1.0, 주=(gname, rname) in PAIRS))
    Ot = pd.DataFrame(out)
    if Ot.empty: return Ot
    for met in ("first_attempt", "success", "first_grasp"):
        sub = Ot[Ot.주 & (Ot.지표 == met)].sort_values("p"); mx = 0
        for i, (ix, rr) in enumerate(sub.iterrows()): mx = max(mx, min(1, (len(sub) - i) * rr.p)); Ot.loc[ix, "Holm3"] = mx
    print(Ot.round(3).to_string(index=False)); return Ot
O1 = stats(D, "전체 119"); O2 = stats(D[D.set == "신규91"], "신규 91"); O3 = stats(D[D.set == "파일럿28"], "파일럿 28")
for k, v in (("119", O1), ("91", O2), ("28", O3)): v.to_csv(A / f"pairs_{k}.csv", index=False)
print("\n[기존 66스텝 창 → 새 조건: 과제 성공 전환]"); print(D.groupby("cond").apply(lambda v: pd.Series(dict(기존실패_새성공=int((~v.success_old & v.success).sum()), 기존성공_새실패=int((v.success_old & ~v.success).sum()))), include_groups=False).reindex(CONDS).to_string())
print("\n[과제 실패의 최초 원인 (조건별)]"); print(pd.crosstab(D[~D.success].cond, D[~D.success].first_cause).reindex(CONDS).to_string())
print("\n[첫 파지 성공했지만 과제 실패: 사건 시퀀스 상위]"); print(D[D.first_grasp & ~D.success].events.value_counts().head(15).to_string())
print("\n[과제별 최종 성공 수]"); print(D.pivot_table(index="task", columns="cond", values="success", aggfunc="sum").reindex(columns=CONDS).assign(n=D.groupby("task").order.nunique()).to_string())
F = D[D.cond == "A_full"].set_index("order"); Bp = D[D.cond == "B_pos"].set_index("order")
diff = F.index[F.success != Bp.success]; print(f"\n[A_full vs B_pos 최종 결과가 다른 상태 {len(diff)}개: 조건별 비교]")
cols = ["first", "success", "anchor", "close_xy", "close_dz", "close_tilt", "path_pre_close_cm", "hold1_lift_cm", "hold1_obj_rot_deg", "n_hold_segments", "first_goal_true_step", "events"]
C = pd.concat({"A_full": F.loc[diff, cols], "B_pos": Bp.loc[diff, cols]}, axis=1); C.to_csv(A / "full_vs_bpos_diff_states.csv"); print(C.round(3).to_string())
print("\n불확실 분류 롤아웃:", int(D.events.str.contains("불확실").sum()))

B0 = D[D.cond == "base"].set_index("order")
print("\n[기본 π0.5 가 끝내 실패한 상태에서의 성공 / 기본이 성공했는데 실패(해)]")
for c in CONDS[1:]:
    x = D[D.cond == c].set_index("order").reindex(B0.index); un = ~B0.success
    print(f"  {c:11s} 기본 실패 {int(un.sum())}개 중 성공 {int((un & x.success).sum())} (첫 시도 {int((un & x.first_attempt).sum())}) | 기본 성공 {int(B0.success.sum())}개 중 실패 {int((B0.success & ~x.success).sum())}")
print("\n[과제 완료까지 걸린 스텝(성공 롤아웃, 분기 후) 중앙값]"); print(D[D.success].groupby("cond").n_steps.median().reindex(CONDS).to_string())
