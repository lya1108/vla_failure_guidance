"""action_dim_ablation/out/pilot 분석. 결과 analysis/*.csv. 닫힘 = first_anchor(연속 5스텝 닫힘 명령 시작), 기하는 그 직후 상태.
행동 변화 = 같은 관측·노이즈의 (적용 − 기본) 청크, 정규화 단위(guidance 공간), 실행되는 앞 10스텝 평균 |Δ|."""
import numpy as np, pandas as pd, json
from pathlib import Path
FG_ROOT = Path(__file__).resolve().parents[1]  # 저장소의 failure_guidance/ (데이터·결과 폴더도 여기 아래에 둔다)
from scipy.spatial.transform import Rotation as Rot
from scipy.stats import binomtest
B = (FG_ROOT / "action_dim_ablation"); O = B / "out/pilot"; A = B / "analysis"; A.mkdir(exist_ok=True)
SC = np.load(str(FG_ROOT / "guidance_detail/out/unnorm_scale.npy")); S = pd.read_csv(O / "summary.csv")
SUCC = [0, 96, 114, 144, 167, 168, 269]
def fa(g):
    for t in range(len(g)):
        if g[t] > 0 and (g[t - 1] if t > 0 else -1.0) <= 0 and len(g) - t >= 5 and all(x > 0 for x in g[t:t + 5]): return t
    return None
OLD = pd.read_csv(str(FG_ROOT / "guidance_detail/out/summary.csv")).set_index("order")
rows = []
for o in S.order.unique():
    z = np.load(O / f"o{o:03d}.npz", allow_pickle=True); conds = sorted({k.split("|")[0] for k in z.files if "|" in k})
    for c in conds:
        g = z[f"{c}|gcmd"]; t = fa(list(g)); e, ob, q = z[f"{c}|eef"], z[f"{c}|obj"], z[f"{c}|eefq"]; rec = dict(order=o, cond=c)
        if t is not None and t + 1 < len(e):
            rel = e[t + 1] - ob[t + 1]; R = Rot.from_quat(q[t + 1]).as_matrix(); rec.update(close_xy=float(np.linalg.norm(rel[:2])), close_dz=float(rel[2]), tilt=float(np.degrees(np.arccos(abs(R[2, 2])))), yaw=float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))))
        gi = np.nonzero(z[f"{c}|guided"])[0]
        if len(gi):
            d = np.stack([(z[f"{c}|used"][k] - z[f"{c}|base"][k]) / SC for k in gi])
            rec.update(dpos=float(np.abs(d[:, :10, :3]).mean()), drot=float(np.abs(d[:, :10, 3:6]).mean()), dgrip=float(np.abs(d[:, :10, 6]).mean()), grip_signed=float(d[:, :10, 6].mean()),
                       used_grip10=float(np.stack([z[f"{c}|used"][k] for k in gi])[:, :10, 6].mean()))
        rows.append(rec)
G = pd.DataFrame(rows); D = S.merge(G, on=["order", "cond"]); D["lab"] = D.result.str.replace(r"\(.*\)", "", regex=True)
D["grp"] = np.where(D.order.isin(SUCC), "기존 성공7", np.where(D.order.isin([90, 145, 180, 285]), "random만4", "같은과제실패17"))
D.to_csv(A / "pilot_rows.csv", index=False)
# 재현
for c, oc in (("base", "base"), ("rand32", "rand32"), ("A_full", "g32")):
    x = D[D.cond == c].set_index("order"); print(f"재현 {c}: 첫 파지 라벨 일치 {int((x.result == OLD.loc[x.index, f'{oc}_result']).sum())}/{len(x)}")
order = ["base", "rand32", "A_full", "RA_full"] + [f"{k}_{m}" for m in ["pos", "rot", "grip", "pos+rot", "pos+grip", "rot+grip"] for k in ("A", "RA")] + [f"{k}_{m}" for m in ["pos", "rot", "grip", "pos+rot", "pos+grip", "rot+grip"] for k in ("B", "RB")]
T = D.groupby("cond").agg(첫파지=("grasp", "sum"), 과제=("success", "sum"), 빈손=("lab", lambda v: (v == "빈손").sum()), 접촉만=("lab", lambda v: (v == "접촉만").sum()), 닫힘없음=("lab", lambda v: (v == "닫힘없음").sum()),
                          닫는중이탈=("lab", lambda v: (v == "닫는중이탈").sum()), anchor=("anchor", "median"), close_xy_cm=("close_xy", lambda v: v.median() * 100), close_dz_cm=("close_dz", lambda v: v.median() * 100),
                          tilt=("tilt", "median"), dpos=("dpos", "median"), drot=("drot", "median"), dgrip=("dgrip", "median"), grip_signed=("grip_signed", "median"), score_drop=("score_drop", "median")).reindex(order)
T.to_csv(A / "by_condition.csv"); print("\n[조건별 집계: 28 상태]"); print(T.round(2).to_string())
print("\n[집단별 첫 파지 성공 수]"); print(D.pivot_table(index="cond", columns="grp", values="grasp", aggfunc="sum").reindex(order).to_string())
F = D[D.cond == "A_full"].set_index("order").grasp
tr = []
for c in order:
    if c in ("A_full",): continue
    x = D[D.cond == c].set_index("order").grasp.reindex(F.index); gain = sorted(F.index[(~F) & x]); loss = sorted(F.index[F & ~x]); tr.append(dict(cond=c, Full실패_이조건성공=gain, Full성공_이조건실패=loss))
TR = pd.DataFrame(tr); TR.to_csv(A / "transitions_vs_full.csv", index=False); print("\n[A_full 대비 첫 파지 전환]"); print(TR.to_string(index=False))
print("\n[같은 차원·같은 크기 guidance vs 무작위 (상태 짝, 첫 파지): guidance만 성공 / 무작위만 성공 / McNemar p]")
for m in ["full", "pos", "rot", "grip", "pos+rot", "pos+grip", "rot+grip"]:
    for k, rk in (("A", "RA"), ("B", "RB")):
        if k == "B" and m == "full": continue
        gx = D[D.cond == f"{k}_{m}"].set_index("order").grasp; rx = D[D.cond == f"{rk}_{m}"].set_index("order").grasp.reindex(gx.index); b, c_ = int((gx & ~rx).sum()), int((~gx & rx).sum())
        print(f"  {k}_{m:9s} {b} / {c_} | p={binomtest(b, b + c_).pvalue if b + c_ else 1:.3f} | 닫힘 수평오차 중앙 {D[D.cond == f'{k}_{m}'].close_xy.median()*100:.1f} vs {D[D.cond == f'{rk}_{m}'].close_xy.median()*100:.1f} cm")
P = D[D.order.isin(SUCC)].pivot_table(index="order", columns="cond", values="result", aggfunc="first")
print("\n[기존 성공 7 상태: A 조건 결과]"); print(P[[c for c in order if c.startswith(("A_", "base", "rand"))]].to_string())
print("\n[기존 성공 7 상태: B 조건 결과]"); print(P[[c for c in order if c.startswith("B_")]].to_string())
