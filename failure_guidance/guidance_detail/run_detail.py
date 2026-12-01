"""λ=32 guidance 상세 기록 재실행 (기존 모델·방식 그대로, 기록만 추가). 기존 코드·결과 수정 없음. 출력 guidance_detail/out/.
tc_guidance_mix.py(--model cf --cfname mean_all_mse) 와 같은 절차: 저장 행동 재생으로 분기 시점 진입 -> 매 정책 호출(첫 닫힘 전)마다
  기본 denoise(같은 관측·같은 초기 노이즈) -> 예측기(fold 모델) -> 같은 노이즈로 guidance denoise(λ=32) 또는 무작위 고정 방향(λ=32). 첫 닫힘 이후 기본.
Pi05Steer.denoise 의 계산을 그대로 옮긴 기록용 사본(ldenoise)으로 denoise 단계별 x1·기울기·업데이트를 저장(첫 호출에서 원본과 동일함을 검증).
기록: 호출별 기본/적용 청크(50x7, 환경 단위), 단계별 기울기(정규화 공간=실제 guidance 기준, 환경 단위 환산), 업데이트, 실행한 앞 10스텝,
  매 스텝 eef 위치·쿼터니언·그리퍼 qpos·opening, 목표 물체 위치·쿼터니언, 접촉(목표·기타), 예측 점수, 첫 파지 판정·과제 성공. 영상(정면|손목, 3 조건).
추가: 같은 상태에서 스크립트 성공 행동(results_cf_full ref A_s, [-1,1] 클립 = 2차 데이터 α=1.0 과 같은 실행)을 개루프로 재생해 eef 궤적 기록(정책 없음).
재실행 결과가 기존 기록과 다르면 표시만 하고 반복 선택하지 않는다."""
import json, sys, time, argparse
import numpy as np, pandas as pd, torch, imageio.v2 as imageio
from pathlib import Path
FG_ROOT = Path(__file__).resolve().parents[1]  # 저장소의 failure_guidance/ (데이터·결과 폴더도 여기 아래에 둔다)
from PIL import Image, ImageDraw, ImageFont
SR = FG_ROOT; sys.path.insert(0, str(SR))
import tc_collect as TC
from tc_collect import HERE, P2, LiberoTask, StateLogger, TokenTap, make_vla
import tc_train_v2reg as RG
from fasi.vla.pi05_steer import D_ACT
OUT = SR / "guidance_detail/out"; OUT.mkdir(parents=True, exist_ok=True); FONT = "/usr/share/fonts/truetype/nanum/NanumSquareRoundB.ttf"
SUCC = [0, 96, 114, 144, 167, 168, 269]; FAIL_SAME = [16, 29, 98, 102, 125, 153, 170, 177, 183, 188, 233, 235, 251, 258, 36, 45, 256]; RAND_ONLY = [29, 90, 145, 180, 285]
LAM = 32.0

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--orders", default=""); args = ap.parse_args()
    orders = [int(x) for x in args.orders.split(",")] if args.orders else list(dict.fromkeys(SUCC + FAIL_SAME + RAND_ONLY))
    S = TC.build_pool(); OLD = {(r["order"], r["cond"]): r for r in map(json.loads, open(SR / "results_tc_guidance_mix/cf_mean_119/results.jsonl"))}
    vla = make_vla(batch=1); tap = TokenTap(vla.policy, pool=2); scale = ((vla.aq99 - vla.aq01) / 2.0)[:D_ACT].cpu().numpy(); models = {}; verified = [False]
    np.save(OUT / "unnorm_scale.npy", scale)
    def model(tn):
        if tn not in models:
            ck = torch.load(SR / f"results_cf_train/model_mean_all_mse_{tn.replace('/', '_')}.pt"); net = RG.Net(ck["d"]).cuda(); net.load_state_dict(ck["state"]); net.eval()
            models[tn] = (net, {k: v.float().cuda() for k, v in ck["prm"].items()}, ck["ym"], ck["ys"])
        return models[tn]
    def predictor(tn, p6):
        net, m, ym, ys = model(tn); zp = ((torch.tensor(p6, device="cuda") - m["pm"]) / m["ps"]) @ m["V"].T
        return lambda a_env: net((torch.cat([zp.expand(a_env.shape[0], -1), a_env[:, :50].reshape(a_env.shape[0], -1)], 1) - m["xm"]) / m["xs"]) * ys + ym
    @torch.no_grad()
    def ldenoise(bb, noise, terms):
        mm = vla.policy.model; K = vla.K; ppm, kv = vla._prefix(bb, 1); x = noise.to("cuda", torch.float32); dt = -1.0 / K; steps = []
        for step in range(K):
            t = 1.0 + step * dt; tt = torch.tensor(t, dtype=torch.float32, device="cuda").expand(1)
            v = mm.denoise_step(prefix_pad_masks=ppm, past_key_values=kv, x_t=x, timestep=tt).float(); x = x + dt * v; x1 = (x - max(t + dt, 1e-3) * v).detach()
            for fn, lam in terms:
                if lam <= 0.0: continue
                with torch.enable_grad():
                    xh = x1.clone().requires_grad_(True); r = fn(vla.unnorm(xh[:, :50, :D_ACT]), None); (gr,) = torch.autograd.grad(r.sum(), xh)
                upd = (lam / K) * gr / gr.flatten(1).norm(dim=1).clamp_min(1e-8)[:, None, None]; x = x + upd
                steps.append(dict(x1_env=vla.unnorm(x1[0, :50, :D_ACT]).cpu().numpy(), grad_norm=gr[0, :50, :D_ACT].cpu().numpy(), grad_full_norm=float(gr.norm()), upd_norm=upd[0, :50, :D_ACT].cpu().numpy(), reward=float(r)))
        return vla.unnorm(x[:, :, :D_ACT]).cpu().numpy(), steps
    task = None; cur = None; summary = []
    for o in orders:
        r = S.iloc[o]; suite, tid = r.task.split("/")[0], int(r.task.split("/t")[1]); init, kt = int(r.init), int(r.k); t0 = 10 * kt; tn = r.task
        z = np.load(SR / "data" / r.src / f"{suite}_t{tid}_i{init}.npz"); st = z["actions"]; names = [str(x) for x in z["object_names"]]; obj = str(z["goal_objects"][0])
        if cur != (suite, tid):
            if task is not None: task.close()
            task = LiberoTask(suite, tid); cur = (suite, tid)
        def state_rec():
            pr = task.contact_pairs(); robot = lambda b: ("robot" in b) or ("gripper" in b)
            other = sorted({b if robot(a) else a for a, b in pr if robot(a) != robot(b) and not (b if robot(a) else a).startswith(obj)})
            o_ = task.obs; return dict(eef=np.array(o_["robot0_eef_pos"]), eef_q=np.array(o_["robot0_eef_quat"]), grip_q=np.array(o_["robot0_gripper_qpos"]), opening=float(task.opening()),
                                       obj=np.array(task.pos(obj)), obj_q=np.array(task.quat(obj)), touch=bool(task.gripper_touching(obj)), n_other=len(other))
        frame = lambda: np.concatenate([task.obs["agentview_image"][::-1, ::-1], task.obs["robot0_eye_in_hand_image"][::-1, ::-1]], 1)
        def prefix():
            task.reset(init)
            for kk in range(kt):
                for j in range(10): task.step(st[kk, j])
        res_all = {}
        for cond in ("base", "g32", "rand32"):
            prefix(); t = t0; log = StateLogger(task); gl = []; ok = False; closed = False; calls = []; traj = [state_rec()]; frames = [frame()]
            w = torch.tensor(np.random.default_rng(o).standard_normal(350), dtype=torch.float32, device="cuda")
            while t < task.max_steps:
                ag = task.obs["agentview_image"][::-1, ::-1].copy(); wr = task.obs["robot0_eye_in_hand_image"][::-1, ::-1].copy(); bb = vla.batch_for(ag, wr, task.state8(), task.language)
                seed = 1000 * tid + 17 * init + t; noise = torch.randn((1, vla.C, vla.A), generator=torch.Generator().manual_seed(seed)); tap.reset()
                base, _ = ldenoise(bb, noise, []); g = tap.pop(want_steps=("all",)); pi, pl = g["pre_img"].float().cpu().numpy(), g["pre_lang"].float().cpu().numpy()
                sc = predictor(tn, np.concatenate([pi[:64].mean(0), pi[64:].mean(0), pl.mean(0)]).astype(np.float32)); guided = (cond != "base") and not closed; steps = []
                if guided:
                    fn = (lambda x, c: -sc(x)) if cond == "g32" else (lambda x, c: (x[:, :50].reshape(x.shape[0], -1) * w).sum(1))
                    a, steps = ldenoise(bb, noise, [(fn, LAM)]); tap.reset()
                else: a = base
                if not verified[0] and guided:  # 기록용 사본 == 원본 검증
                    ref_b = vla.denoise(bb, noise, [], None); tap.reset(); ref_g = vla.denoise(bb, noise, [(fn, LAM)], None, t_r=50); tap.reset()
                    print(f"  [검증] 기본 최대차 {np.abs(ref_b - base).max():.2e}, 적용 최대차 {np.abs(ref_g - a).max():.2e}", flush=True); verified[0] = True
                with torch.no_grad(): s0, s1 = (float(sc(torch.tensor(v, dtype=torch.float32, device="cuda"))[0]) for v in (base, a))
                calls.append(dict(t=t, guided=guided, base=base[0].astype(np.float32), used=a[0].astype(np.float32), score_base=s0, score_used=s1, steps=steps))
                for j in range(10):
                    task.step(a[0][j]); gl.append(float(a[0][j][6])); t += 1; log.record(t); traj.append(state_rec()); frames.append(frame())
                    if task.success(): ok = True; break
                if ok: break
                fa = P2.first_anchor(gl); closed = fa is not None
                if fa is not None and t - (t0 + fa) >= 66: break
                if fa is None and t - t0 >= P2.W_CLOSE: break
            p = log.pack(); Tt = p["obj_touch"]; Hh = Tt & ~p["obj_support"]; res, tc = P2.judge2(np.array(gl), Tt, Hh)
            if ok and res != "정상파지" and Hh.any(): res = "정상파지(성공종료)"
            old = OLD.get((o, cond)); oc = old["calls"] if old else []
            sdiff = max([abs(c["score_base"] - x["score_base"]) + abs(c["score_used"] - x["score_used"]) for c, x in zip(calls, oc)], default=np.nan)
            res_all[cond] = dict(result=res, grasp=res.startswith("정상파지"), success_end=ok, t_close=None if tc is None else t0 + tc, calls=calls, traj=traj, frames=frames, gl=gl,
                                 old_result=old["result"] if old else None, old_tclose=old["t_close"] if old else None, score_diff_vs_old=sdiff, ncalls_old=len(oc))
            print(f"[o{o}] {cond:6s} {res} (기존 {res_all[cond]['old_result']}) t_close {res_all[cond]['t_close']} (기존 {res_all[cond]['old_tclose']}) | 점수 기존 대비 최대차 {sdiff:.2e} | 과제 {'성공' if ok else '실패'}", flush=True)
        # 스크립트 성공 행동 개루프 재생 (정책 없음)
        ref = np.load(SR / f"results_cf_full/full/o{o:03d}_ref.npz"); As = np.clip(ref["A_s"], -1, 1); prefix(); straj = [state_rec()]
        for a_ in As: task.step(a_); straj.append(state_rec())
        sv = {}
        for cond, v in res_all.items():
            sv[f"{cond}_eef"] = np.array([x["eef"] for x in v["traj"]]); sv[f"{cond}_eefq"] = np.array([x["eef_q"] for x in v["traj"]]); sv[f"{cond}_obj"] = np.array([x["obj"] for x in v["traj"]])
            sv[f"{cond}_objq"] = np.array([x["obj_q"] for x in v["traj"]]); sv[f"{cond}_opening"] = np.array([x["opening"] for x in v["traj"]]); sv[f"{cond}_touch"] = np.array([x["touch"] for x in v["traj"]])
            sv[f"{cond}_nother"] = np.array([x["n_other"] for x in v["traj"]]); sv[f"{cond}_gripq"] = np.array([x["grip_q"] for x in v["traj"]]); sv[f"{cond}_gcmd"] = np.array(v["gl"])
            sv[f"{cond}_call_t"] = np.array([c["t"] for c in v["calls"]]); sv[f"{cond}_guided"] = np.array([c["guided"] for c in v["calls"]]); sv[f"{cond}_base"] = np.stack([c["base"] for c in v["calls"]]); sv[f"{cond}_used"] = np.stack([c["used"] for c in v["calls"]])
            sv[f"{cond}_score"] = np.array([[c["score_base"], c["score_used"]] for c in v["calls"]])
            gs = [c for c in v["calls"] if c["steps"]]
            if gs:
                sv[f"{cond}_steps_grad"] = np.stack([np.stack([s["grad_norm"] for s in c["steps"]]) for c in gs]); sv[f"{cond}_steps_upd"] = np.stack([np.stack([s["upd_norm"] for s in c["steps"]]) for c in gs])
                sv[f"{cond}_steps_x1"] = np.stack([np.stack([s["x1_env"] for s in c["steps"]]) for c in gs]); sv[f"{cond}_steps_reward"] = np.array([[s["reward"] for s in c["steps"]] for c in gs])
        sv["script_eef"] = np.array([x["eef"] for x in straj]); sv["script_eefq"] = np.array([x["eef_q"] for x in straj]); sv["script_obj"] = np.array([x["obj"] for x in straj]); sv["script_actions"] = As; sv["t0"] = t0
        np.savez_compressed(OUT / f"o{o:03d}.npz", **sv)
        n = max(len(v["frames"]) for v in res_all.values()); f1, f2 = ImageFont.truetype(FONT, 20), ImageFont.truetype(FONT, 16)
        wv = imageio.get_writer(OUT / f"o{o:03d}_{suite}_t{tid}_i{init}.mp4", fps=10, codec="libx264", quality=8, macro_block_size=1)
        CNm = {"base": "기본 π0.5", "g32": "guidance λ=32", "rand32": "무작위 방향 λ=32"}
        for i in range(n):
            tiles = []
            for cond, v in res_all.items():
                img = v["frames"][min(i, len(v["frames"]) - 1)]; im = Image.fromarray(img); cv = Image.new("RGB", (im.width, im.height + 56), (27, 36, 51)); cv.paste(im, (0, 56)); d = ImageDraw.Draw(cv)
                d.text((8, 4), f"{CNm[cond]} · 첫 파지: {v['result']}" + (" · 과제 성공" if v["success_end"] else ""), font=f1, fill=(120, 200, 140) if v["grasp"] else (240, 150, 90))
                dd = np.linalg.norm(v["traj"][min(i, len(v["traj"]) - 1)]["eef"] - v["traj"][min(i, len(v["traj"]) - 1)]["obj"]); d.text((8, 32), f"스텝 +{min(i, len(v['frames']) - 1)} · 그리퍼–물체 {dd*100:.1f} cm", font=f2, fill=(220, 225, 235))
                tiles.append(np.asarray(cv))
            head = Image.new("RGB", (sum(x.shape[1] for x in tiles), 34), (245, 246, 248)); ImageDraw.Draw(head).text((8, 6), f"o{o:03d} {tn} i{init} · 분기 t={t0} · 재실행(기록용)", font=f1, fill=(27, 36, 51))
            wv.append_data(np.concatenate([np.asarray(head), np.concatenate(tiles, 1)], 0))
        wv.close()
        summary.append(dict(order=o, task=tn, init=init, **{f"{c}_{k}": v[k] for c, v in res_all.items() for k in ("result", "grasp", "success_end", "t_close", "old_result", "old_tclose", "score_diff_vs_old", "ncalls_old")}))
        pd.DataFrame(summary).to_csv(OUT / "summary.csv", index=False)
    if task is not None: task.close()

if __name__ == "__main__":
    main()
