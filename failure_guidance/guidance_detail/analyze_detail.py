"""guidance_detail/out 분석 + 성공 사례 그림. 결과 analysis/*.csv, figs/*.png.
좌표: eef 쿼터니언 robosuite obs (x,y,z,w), 물체 MuJoCo body_xquat (w,x,y,z). 상대 위치 = eef − 물체(월드).
닫힘 = 실행 그리퍼 명령 > 0 이 처음인 스텝. 자세: 그리퍼 접근축(eef z) 의 수직 대비 기울기, 손 yaw(eef x 축의 수평 방향), 물체 기울기.
행동 변화 = 같은 관측·같은 초기 노이즈의 (적용 청크 − 기본 청크). 정규화 단위 = 환경 단위 / unnorm 스케일((q99−q01)/2), guidance 기울기·업데이트가 계산되는 공간."""
import numpy as np, pandas as pd, matplotlib, json
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from scipy.spatial.transform import Rotation as Rot
from pathlib import Path
FG_ROOT = Path(__file__).resolve().parents[1]  # 저장소의 failure_guidance/ (데이터·결과 폴더도 여기 아래에 둔다)
B = (FG_ROOT / "guidance_detail"); O = B / "out"; A = B / "analysis"; F = B / "figs"; A.mkdir(exist_ok=True); F.mkdir(exist_ok=True)
fm.fontManager.addfont("/usr/share/fonts/truetype/nanum/NanumSquareR.ttf"); plt.rcParams.update({"font.family": "NanumSquare", "axes.unicode_minus": False, "font.size": 10})
SC = np.load(O / "unnorm_scale.npy"); SUM = pd.read_csv(O / "summary.csv"); SUCC = [0, 96, 114, 144, 167, 168, 269]; RAND_ONLY = [90, 145, 180, 285, 29]
COL = {"base": "#2a78d6", "g32": "#eb6834", "rand32": "#1baf7a", "script": "#6250d6"}; CN = {"base": "기본 π0.5", "g32": "guidance λ=32", "rand32": "무작위 λ=32", "script": "스크립트(성공 행동 재생)"}
def first_close(g): i = np.nonzero(np.asarray(g) > 0)[0]; return int(i[0]) + 1 if len(i) else None  # traj index after that step
def eef_axes(q): R = Rot.from_quat(q).as_matrix(); return R
rows, act_rows, grad_rows = [], [], []
for _, s in SUM.iterrows():
    o = int(s.order); z = np.load(O / f"o{o:03d}.npz", allow_pickle=True); t0 = int(z["t0"])
    grp = "성공(과제)" if o in SUCC else ("random만" if o in RAND_ONLY and o != 29 else "같은 과제 실패")
    se, so = z["script_eef"], z["script_obj"]; tcs = first_close(z["script_actions"][:, 6])
    for c in ("base", "g32", "rand32"):
        e, ob, q, oq, op = z[f"{c}_eef"], z[f"{c}_obj"], z[f"{c}_eefq"], z[f"{c}_objq"], z[f"{c}_opening"]; tc = first_close(z[f"{c}_gcmd"]); d = np.linalg.norm(e - ob, axis=1)
        n = min(len(e), len(se), 40); traj_gap = float(np.mean(np.linalg.norm(e[1:n] - se[1:n], axis=1)))
        rec = dict(order=o, task=s.task, init=s.init, group=grp, cond=c, result=s[f"{c}_result"], grasp=bool(s[f"{c}_grasp"]), success=bool(s[f"{c}_success_end"]), reproduced=(s[f"{c}_result"] == s[f"{c}_old_result"]),
                   t_close=tc, dist_min_pre=float(d[:tc].min()) if tc else float(d.min()), traj_gap_to_script_40=traj_gap)
        if tc and tc < len(e):
            rel = e[tc] - ob[tc]; R = eef_axes(q[tc]); ax_ = R[:, 2]; xh = R[:, 0]
            rec.update(close_xy=float(np.linalg.norm(rel[:2])), close_dz=float(rel[2]), close_dist=float(np.linalg.norm(rel)), tilt_deg=float(np.degrees(np.arccos(abs(ax_[2])))),
                       yaw_deg=float(np.degrees(np.arctan2(xh[1], xh[0]))), obj_tilt_deg=float(np.degrees(2 * np.arccos(min(1, abs(oq[tc][0]))))),
                       close_gap_to_script_xy=float(np.linalg.norm((e[tc] - ob[tc])[:2] - (se[tcs] - so[tcs])[:2])) if tcs and tcs < len(se) else np.nan)
        rows.append(rec)
        if c != "base":
            gi = np.nonzero(z[f"{c}_guided"])[0]
            for ci, k in enumerate(gi):
                dlt = z[f"{c}_used"][k] - z[f"{c}_base"][k]; dn = dlt / SC
                act_rows.append(dict(order=o, group=grp, cond=c, call=ci, t=int(z[f"{c}_call_t"][k]),
                                     env_pos_first10=float(np.abs(dlt[:10, :3]).mean()), env_rot_first10=float(np.abs(dlt[:10, 3:6]).mean()), env_grip_first10=float(np.abs(dlt[:10, 6]).mean()),
                                     norm_pos_first10=float(np.abs(dn[:10, :3]).mean()), norm_rot_first10=float(np.abs(dn[:10, 3:6]).mean()), norm_grip_first10=float(np.abs(dn[:10, 6]).mean()),
                                     norm_first10=float(np.linalg.norm(dn[:10])), norm_last40=float(np.linalg.norm(dn[10:])), env_disp10=dlt[:10, :3].sum(0).tolist()))
                if f"{c}_steps_grad" in z:
                    gn = z[f"{c}_steps_grad"][ci]; up = z[f"{c}_steps_upd"][ci]; ge = gn / SC  # 정규화 공간 기울기 / 환경 단위 기울기
                    for nm, arr in (("grad_norm", np.abs(gn).sum(0)), ("grad_env", np.abs(ge).sum(0)), ("update", np.abs(up).sum(0))):
                        tot = arr.sum() + 1e-12
                        grad_rows.append(dict(order=o, group=grp, cond=c, call=ci, kind=nm, pos=arr[:, :3].sum() / tot, rot=arr[:, 3:6].sum() / tot, grip=arr[:, 6].sum() / tot, first10=arr[:10].sum() / tot, last40=arr[10:].sum() / tot))
R_ = pd.DataFrame(rows); AC = pd.DataFrame(act_rows); GR = pd.DataFrame(grad_rows)
R_.to_csv(A / "per_state_cond.csv", index=False); AC.to_csv(A / "action_changes.csv", index=False); GR.to_csv(A / "grad_update_shares.csv", index=False)
print("재현 (기존 첫 파지 라벨과 같음):", R_.groupby("cond").reproduced.agg(["sum", "count"]).to_dict("index"))
print("재실행 결과 집계:"); print(R_.groupby(["group", "cond"])[["grasp", "success"]].sum().to_string())
m = R_.pivot_table(index=["group"], columns="cond", values=["close_xy", "close_dz", "dist_min_pre", "tilt_deg", "traj_gap_to_script_40", "close_gap_to_script_xy"], aggfunc="median"); print("\n닫힘 순간 기하 (중앙값, m·deg):"); print(m.round(3).to_string())
G1 = R_[R_.cond == "g32"].copy(); G1["outcome"] = np.where(G1.success, "과제 성공", np.where(G1.grasp, "파지만 성공", "파지 실패"))
print("\nguidance 조건 결과별 닫힘 기하 (중앙값):"); print(G1.groupby("outcome")[["close_xy", "close_dz", "tilt_deg", "dist_min_pre", "traj_gap_to_script_40", "close_gap_to_script_xy", "t_close"]].median().round(3).to_string())
bb = R_[R_.cond == "base"].set_index("order"); gg = R_[R_.cond == "g32"].set_index("order"); rr = R_[R_.cond == "rand32"].set_index("order")
chg = pd.DataFrame({"group": gg.group, "g_grasp": gg.grasp, "d_close_xy": gg.close_xy - bb.close_xy, "d_close_dz": gg.close_dz - bb.close_dz, "d_tilt": gg.tilt_deg - bb.tilt_deg, "d_tclose": gg.t_close - bb.t_close,
                    "d_gap_script": gg.traj_gap_to_script_40 - bb.traj_gap_to_script_40, "r_d_close_xy": rr.close_xy - bb.close_xy, "r_d_gap_script": rr.traj_gap_to_script_40 - bb.traj_gap_to_script_40})
print("\n기본 대비 변화 (guidance, 중앙값) — 파지 성공 여부별:"); print(chg.groupby("g_grasp")[["d_close_xy", "d_close_dz", "d_tilt", "d_tclose", "d_gap_script", "r_d_close_xy", "r_d_gap_script"]].median().round(3).to_string())
print("\n행동 변화 (적용-기본, 앞 10스텝 평균 |Δ|): 환경 단위 / 정규화 단위"); print(AC.groupby(["cond"])[["env_pos_first10", "env_rot_first10", "env_grip_first10", "norm_pos_first10", "norm_rot_first10", "norm_grip_first10", "norm_first10", "norm_last40"]].median().round(4).to_string())
print("\n기울기·업데이트 비중 (중앙값):"); print(GR.groupby(["cond", "kind"])[["pos", "rot", "grip", "first10", "last40"]].median().round(3).to_string())
chg.to_csv(A / "change_vs_base.csv")
# ---------- 성공 사례 그림 ----------
for o in SUCC:
    z = np.load(O / f"o{o:03d}.npz", allow_pickle=True); s = SUM[SUM.order == o].iloc[0]; fig = plt.figure(figsize=(18, 10))
    ax = fig.add_subplot(2, 3, 1, projection="3d")
    for c in ("base", "g32", "rand32", "script"):
        e = z[f"{c}_eef"]; ax.plot(e[:, 0], e[:, 1], e[:, 2], color=COL[c], label=CN[c], lw=1.6)
        tc = first_close(z[f"{c}_gcmd"] if c != "script" else z["script_actions"][:, 6])
        if tc and tc < len(e): ax.scatter(*e[tc], color=COL[c], s=60, marker="X", edgecolors="k")
    ob = z["base_obj"][0]; ax.scatter(*ob, color="k", s=90, marker="o", label="목표 물체(분기 시점)"); ax.set_title("손 3D 궤적 (X = 그리퍼 닫는 위치)", fontsize=11); ax.legend(fontsize=8, loc="upper left")
    ax = fig.add_subplot(2, 3, 2)
    for c in ("base", "g32", "rand32", "script"):
        e, obb = z[f"{c}_eef"], z[f"{c}_obj"]; d = np.linalg.norm(e - obb, axis=1); ax.plot(d * 100, color=COL[c], label=CN[c])
        tc = first_close(z[f"{c}_gcmd"] if c != "script" else z["script_actions"][:, 6])
        if tc and tc < len(d): ax.axvline(tc, color=COL[c], ls="--", lw=1)
    ax.set_xlabel("분기 후 스텝"); ax.set_ylabel("그리퍼–물체 거리 (cm)"); ax.set_title("그리퍼–물체 거리 (점선 = 닫는 시점)", fontsize=11); ax.legend(fontsize=8)
    ax = fig.add_subplot(2, 3, 3)
    for c in ("base", "g32", "rand32"): ax.plot(z[f"{c}_opening"] * 100, color=COL[c], label=CN[c])
    ax.set_xlabel("분기 후 스텝"); ax.set_ylabel("그리퍼 열림 폭 (cm)"); ax.set_title("그리퍼 열림 폭", fontsize=11); ax.legend(fontsize=8)
    for j, c in enumerate(("g32", "rand32")):
        ax = fig.add_subplot(2, 3, 4 + j); gi = np.nonzero(z[f"{c}_guided"])[0]
        if len(gi):
            dn = np.stack([(z[f"{c}_used"][k] - z[f"{c}_base"][k]) / SC for k in gi]).mean(0)
            im = ax.imshow(dn.T, aspect="auto", cmap="RdBu_r", vmin=-np.abs(dn).max(), vmax=np.abs(dn).max()); ax.set_yticks(range(7), ["x", "y", "z", "rx", "ry", "rz", "grip"]); ax.axvline(9.5, color="k", lw=1)
            fig.colorbar(im, ax=ax, fraction=0.04); ax.set_title(f"{CN[c]}: 행동 변화 (적용-기본, 정규화, 유도 호출 {len(gi)}개 평균)\n세로선 왼쪽 = 실제 실행되는 앞 10스텝", fontsize=10); ax.set_xlabel("청크 스텝")
    ax = fig.add_subplot(2, 3, 6)
    if "g32_steps_grad" in z:
        gn = np.abs(z["g32_steps_grad"][0]).sum(0).sum(1); up = np.abs(z["g32_steps_upd"][0]).sum(0).sum(1); da = np.abs((z["g32_used"][0] - z["g32_base"][0]) / SC).sum(1)
        for arr, lab, cl in ((gn, "기울기 크기 합 (정규화)", "#eb6834"), (up, "denoise 업데이트 합", "#2a78d6"), (da, "최종 행동 변화 |Δ|", "#1baf7a")): ax.plot(arr / arr.sum(), label=lab, color=cl)
        ax.axvline(9.5, color="k", lw=1); ax.set_xlabel("청크 스텝"); ax.set_ylabel("비중"); ax.legend(fontsize=8); ax.set_title("첫 유도 호출: 스텝별 기울기·업데이트·최종 변화 분포", fontsize=10)
    fig.suptitle(f"o{o:03d} {s.task} i{s.init} | 기본 {s.base_result} · guidance {s.g32_result}{' · 과제 성공' if s.g32_success_end else ''} · 무작위 {s.rand32_result} (재실행 기록)", fontsize=13, x=0.01, ha="left")
    fig.savefig(F / f"o{o:03d}.png", dpi=110, bbox_inches="tight"); plt.close(fig)
print("figs saved")
