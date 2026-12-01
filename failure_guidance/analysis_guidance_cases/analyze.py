"""λ=32 guidance 성공/실패 사례 비교 (학습·롤아웃 없음, 저장 데이터만). 출력 analysis_guidance_cases/*.csv.
출처: guidance 기록 results_tc_guidance_mix/cf_mean_119/results.jsonl (호출별 행동 변화 '크기'만 있음, 행동·궤적 없음)
      기본 π0.5 경로 = 원래 에피소드 data/stage*_A (guidance 기본 조건과 같은 시드·재생; eef·물체·행동)
      스크립트 성공 행동·파지 위치 = results_cf_full (ref npz A_s, A_p / results.jsonl close_rel = 닫는 순간 eef−물체, 월드 좌표)
      첫 guidance 호출의 수정 방향(대리) = 저장 fold 모델(results_cf_train model_mean_all_mse)의 ∇(예측 점수) 를 기본 청크(분기 시점, 환경 단위)에서 계산.
        실제 guidance 는 denoise 중간 추정에 매 단계 기울기를 더하므로 이 값은 근사(첫 호출·최종 청크 기준).
물체 위치는 분석용(시뮬레이터 정보), 예측기 입력 아님."""
import json, numpy as np, pandas as pd, torch, sys
from pathlib import Path
FG_ROOT = Path(__file__).resolve().parents[1]  # 저장소의 failure_guidance/ (데이터·결과 폴더도 여기 아래에 둔다)
SR = FG_ROOT; sys.path.insert(0, str(SR))
import tc_train_v2reg as RG
OUT = SR / "analysis_guidance_cases"
G = pd.DataFrame([json.loads(l) for l in open(SR / "results_tc_guidance_mix/cf_mean_119/results.jsonl")])
POOL = pd.read_csv(SR / "results_tc/state_pool.csv").set_index("order")
CF = pd.DataFrame([json.loads(l) for l in open(SR / "results_cf_full/full/results.jsonl")])
CN = np.load(SR / "exp1_condition/conditions.npz"); PR = {int(o): v for o, v in zip(CN["orders"], CN["PR"])}
models = {}
def model(tn):
    if tn not in models:
        ck = torch.load(SR / f"results_cf_train/model_mean_all_mse_{tn.replace('/', '_')}.pt", map_location="cuda"); net = RG.Net(ck["d"]).cuda(); net.load_state_dict(ck["state"]); net.eval()
        models[tn] = (net, {k: v.float().cuda() for k, v in ck["prm"].items()}, ck["ym"], ck["ys"])
    return models[tn]
rows = []
for o in sorted(G.order.unique()):
    p = POOL.loc[o]; suite, tid = p.task.split("/")[0], int(p.task.split("/t")[1]); k = int(p.k); t0 = 10 * k
    z = np.load(SR / "data" / p.src / f"{suite}_t{tid}_i{int(p.init)}.npz"); names = [str(x) for x in z["object_names"]]; tgt = str(z["goal_objects"][0]); oi = names.index(tgt) if tgt in names else 0
    eef, obj = z["eef"], z["obj_pos"][:, oi]; i0 = t0 - 1; rel0 = obj[i0] - eef[i0]
    A = z["actions"]; chunk = A[k].astype(np.float32)  # 기본 π0.5 첫 호출 청크(분기 시점)
    g = G[G.order == o].set_index("cond"); base, g32, r32 = g.loc["base"], g.loc["g32"], g.loc["rand32"]
    cf = CF[CF.order == o].set_index("alpha"); ref = np.load(SR / f"results_cf_full/full/o{o:03d}_ref.npz"); As, Ap = np.clip(ref["A_s"], -1, 1), ref["A_p"]
    As50 = As[:50] if len(As) >= 50 else np.concatenate([As, np.repeat(As[-1:], 50 - len(As), 0)])
    # 기본 경로의 첫 닫힘(행동 그리퍼 > 0) 시점의 상대 위치 (원래 에피소드)
    gcmd = np.concatenate([A[kk, :10, 6] for kk in range(len(A))]); after = np.nonzero(gcmd[t0:] > 0)[0]; tcb = t0 + int(after[0]) if len(after) else None
    relc = (eef[tcb - 1] - obj[tcb - 1]) if tcb is not None and tcb - 1 < len(eef) else np.full(3, np.nan)
    # 기울기 (대리)
    net, m, ym, ys = model(p.task); p6 = torch.tensor(np.load(SR / f"results_tc_prefix/full/o{o:03d}.npz")["agg6144"], device="cuda"); zp = ((p6 - m["pm"]) / m["ps"]) @ m["V"].T
    a = torch.tensor(chunk[None], device="cuda", requires_grad=True); x = torch.cat([zp[None], a.reshape(1, -1)], 1); s = net((x - m["xm"]) / m["xs"]) * ys + ym; s.sum().backward()
    gr = -a.grad[0].cpu().numpy()  # guidance 가 미는 방향 (예측 점수 감소)
    w = np.random.default_rng(o).standard_normal(350).reshape(50, 7)  # rand 조건의 고정 방향
    ds = As50 - chunk  # 원본 청크 -> 스크립트 행동
    cos = lambda u, v: float((u.ravel() @ v.ravel()) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))
    sh = np.abs(gr); tot = sh.sum() + 1e-12
    rows.append(dict(order=o, task=p.task, init=int(p.init), t0=t0, base_result=base.result, base_tclose=base.t_close, g32_result=g32.result, g32_grasp=bool(g32.grasp), g32_success=bool(g32.success_end), g32_tclose=g32.t_close,
                     r32_grasp=bool(r32.grasp), r32_success=bool(r32.success_end), g32_nguided=int(g32.n_guided), g32_dpos10=float(g32.mean_dpos10), r32_dpos10=float(r32.mean_dpos10),
                     g32_dpos10_first=float(g32.calls[0]["dpos10"]) if g32.calls else np.nan, r32_dpos10_first=float(r32.calls[0]["dpos10"]) if r32.calls else np.nan,
                     dist0=float(np.linalg.norm(rel0)), rel0_x=rel0[0], rel0_y=rel0[1], rel0_z=rel0[2], aa_norm=float(np.linalg.norm(PR[o][3:6])), wrist_deg=float(np.degrees(PR[o][14])),
                     base_close_off_xy=float(np.linalg.norm(relc[:2])), base_close_off_z=float(relc[2]), cf_orig_close_xy=float(np.linalg.norm(np.array(cf.loc["pi_orig"].close_rel)[:2])) if cf.loc["pi_orig"].close_rel else np.nan,
                     script_close_xy=float(np.linalg.norm(np.array(cf.loc["1.0"].close_rel)[:2])) if cf.loc["1.0"].close_rel else np.nan, script_grasp=bool(cf.loc["1.0"].grasp),
                     interp_first_alpha_success=min([float(a_) for a_ in cf.index if a_.replace(".", "", 1).isdigit() and cf.loc[a_].grasp], default=np.nan),
                     dist_script_orig_pos10=float(np.linalg.norm(As[:10, :3] - np.clip(Ap[:10, :3], -1, 1))), tc_s=int(cf.loc["1.0"].tc_s), tc_p=int(cf.loc["1.0"].tc_p),
                     share_xyz=float(sh[:, :3].sum() / tot), share_rot=float(sh[:, 3:6].sum() / tot), share_grip=float(sh[:, 6].sum() / tot),
                     share_t0_9=float(sh[:10].sum() / tot), share_t10_19=float(sh[10:20].sum() / tot), share_t20_49=float(sh[20:].sum() / tot),
                     grad_grip_first10_mean=float(gr[:10, 6].mean()), grad_xyz_first10=gr[:10, :3].sum(0).tolist(),
                     cos_grad_script=cos(gr, ds), cos_grad_script_pos10=cos(gr[:10, :3], ds[:10, :3]), cos_rand_script=cos(w, ds), cos_rand_script_pos10=cos(w[:10, :3], ds[:10, :3]), cos_grad_rand=cos(gr, w),
                     need_xy_dir=(-relc[:2] / (np.linalg.norm(relc[:2]) + 1e-9)).tolist(), grad_xy_dir_first10=(gr[:10, :2].sum(0) / (np.linalg.norm(gr[:10, :2].sum(0)) + 1e-9)).tolist()))
D = pd.DataFrame(rows)
D["cos_grad_needxy"] = [float(np.dot(a_, b_)) for a_, b_ in zip(D.need_xy_dir, D.grad_xy_dir_first10)]
D["group"] = np.where(D.g32_success, "G1 첫파지+과제 성공", np.where(D.g32_grasp, "G2 첫파지 성공·과제 실패", "G3 첫파지 실패"))
D.to_json(OUT / "per_state.json", orient="records", force_ascii=False, indent=1); D.drop(columns=["grad_xyz_first10", "need_xy_dir", "grad_xy_dir_first10"]).to_csv(OUT / "per_state.csv", index=False)
cols = ["dist0", "base_close_off_xy", "base_close_off_z", "script_close_xy", "dist_script_orig_pos10", "interp_first_alpha_success", "aa_norm", "wrist_deg", "g32_dpos10_first", "r32_dpos10_first",
        "share_xyz", "share_rot", "share_grip", "share_t0_9", "share_t10_19", "share_t20_49", "grad_grip_first10_mean", "cos_grad_script", "cos_grad_script_pos10", "cos_rand_script_pos10", "cos_grad_needxy"]
print("집단 크기:", D.group.value_counts().to_dict())
print("\n[집단별 중앙값]"); print(D.groupby("group")[cols].median().T.round(3).to_string())
print("\n[기본 실패 유형 x 집단]"); print(pd.crosstab(D.base_result, D.group).to_string())
for tn in ["libero_goal/t2", "libero_object/t2", "libero_spatial/t6"]:
    x = D[D.task == tn]; print(f"\n[같은 과제 {tn}: 상태 {len(x)}]"); print(x.groupby("group")[cols].median().T.round(3).to_string())
print("\n[무작위 대조 비교: 첫 파지]"); D["gr_vs_rand"] = np.select([D.g32_grasp & D.r32_grasp, D.g32_grasp & ~D.r32_grasp, ~D.g32_grasp & D.r32_grasp], ["둘 다", "guidance만", "random만"], "둘 다 실패")
print(D.gr_vs_rand.value_counts().to_dict()); print(D.groupby("gr_vs_rand")[["cos_grad_script_pos10", "cos_rand_script_pos10", "cos_grad_needxy", "g32_dpos10_first", "r32_dpos10_first", "dist0", "base_close_off_xy"]].median().round(3).to_string())
print("\n[성공 7 사례]"); print(D[D.g32_success][["order", "task", "init", "base_result", "base_tclose", "g32_tclose", "r32_grasp", "dist0", "base_close_off_xy", "base_close_off_z", "script_close_xy", "interp_first_alpha_success", "g32_dpos10_first", "share_xyz", "share_grip", "share_t0_9", "grad_grip_first10_mean", "cos_grad_script_pos10", "cos_grad_needxy"]].round(3).to_string(index=False))
