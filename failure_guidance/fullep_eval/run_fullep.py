"""[fullep_eval] 종료 조건만 바꾼 최종 과제 평가: 과제 성공 또는 과제 최대 스텝(에피소드 시작 기준, 남은 스텝 = max_steps − t0)까지 실행.
첫 닫힘 후 66스텝·닫힘 없이 120스텝 종료 규칙 제거. guidance(첫 닫힘 전까지)·모델·LOTO·λ·시드는 run_ablation 과 동일.
매 스텝: eef·자세·그리퍼·명령·실행 행동, 과제 물체 전부 위치·자세, 목표 물체 접촉·지지, 기타 접촉 수, 목표 조건(predicate) 참/거짓, 목표 영역 위치.
--- 원본(run_ablation) 설명 ---
Action dimension-wise guidance ablation (λ=32, 기존 2차 Predictor·LOTO 모델 그대로, 학습 없음). 기존 코드·결과 수정 없음. 출력 action_dim_ablation/out/.
기반: guidance_detail/run_detail.py 의 기록용 denoise(원본과 동일 검증됨). 변경은 denoise 단계별 업데이트 계산뿐(정규화 공간, 50x7 행동 차원).
  A: upd = (λ/K)·(g/‖g‖)⊙M            (선택 차원은 기존 업데이트 크기 유지)  -- 주 비교
  B: upd = (λ/K)·(g⊙M)/‖g⊙M‖          (같은 강도를 선택 차원에 집중)        -- 보조
  RA(마스크): 방향 u=(w⊙M)/‖w⊙M‖(정규화 공간, w=상태별 고정 난수, 기존 rand 와 같은 시드), 크기 = 같은 단계의 A guidance 업데이트 노름 (λ/K)·‖g⊙M‖/‖g‖
  RB(마스크): 방향 u, 크기 λ/K
  rand32: 기존 무작위 조건 그대로(reward = 행동·w, 정규화 공간 기울기 = w x 차원 스케일) — 재현 확인용
g 는 매 단계 Predictor 기울기(guidance 와 동일 계산). 무작위 조건도 크기 맞춤을 위해 g 를 계산하지만 적용하지 않는다.
종료: 첫 연속 닫힘(first_anchor) 이후 기본 정책 — 기존과 같음. 영상: 기존 성공 7 상태(주요 조건) + Full 실패·ablation 첫 파지 성공 상태."""
import json, sys, time, argparse
import numpy as np, pandas as pd, torch, imageio.v2 as imageio
from pathlib import Path
FG_ROOT = Path(__file__).resolve().parents[1]  # 저장소의 failure_guidance/ (데이터·결과 폴더도 여기 아래에 둔다)
from PIL import Image, ImageDraw, ImageFont
SR = FG_ROOT; sys.path.insert(0, str(SR))
import tc_collect as TC
from tc_collect import P2, LiberoTask, StateLogger, TokenTap, make_vla
import tc_train_v2reg as RG
from fasi.vla.pi05_steer import D_ACT
OUT = SR / "fullep_eval/out"; OUT.mkdir(parents=True, exist_ok=True); FONT = "/usr/share/fonts/truetype/nanum/NanumSquareRoundB.ttf"
SUCC = [0, 96, 114, 144, 167, 168, 269]; STATES = [0, 96, 114, 144, 167, 168, 269, 16, 29, 98, 102, 125, 153, 170, 177, 183, 188, 233, 235, 251, 258, 36, 45, 256, 90, 145, 180, 285]
LAM = 32.0; DIMS = {"full": [0, 1, 2, 3, 4, 5, 6], "pos": [0, 1, 2], "rot": [3, 4, 5], "grip": [6], "pos+rot": [0, 1, 2, 3, 4, 5], "pos+grip": [0, 1, 2, 6], "rot+grip": [3, 4, 5, 6]}
MASKS6 = ["pos", "rot", "grip", "pos+rot", "pos+grip", "rot+grip"]
CONDS = ["base", "A_full", "A_pos", "RA_pos", "A_pos+rot", "RA_pos+rot", "B_pos", "RB_pos"]
VID_MAIN = ["base", "A_full", "rand32", "A_pos", "A_rot", "A_grip", "A_pos+rot", "A_pos+grip", "A_rot+grip"]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--orders", default=""); ap.add_argument("--conds", default=""); ap.add_argument("--tag", default="pilot"); args = ap.parse_args()
    orders = [int(x) for x in args.orders.split(",")] if args.orders else STATES; conds = args.conds.split(",") if args.conds else CONDS
    sub = OUT / args.tag; sub.mkdir(exist_ok=True)
    S = TC.build_pool(); vla = make_vla(batch=1); tap = TokenTap(vla.policy, pool=2); models = {}
    def model(tn):
        if tn not in models:
            ck = torch.load(SR / f"results_cf_train/model_mean_all_mse_{tn.replace('/', '_')}.pt"); net = RG.Net(ck["d"]).cuda(); net.load_state_dict(ck["state"]); net.eval()
            models[tn] = (net, {k: v.float().cuda() for k, v in ck["prm"].items()}, ck["ym"], ck["ys"])
        return models[tn]
    def predictor(tn, p6):
        net, m, ym, ys = model(tn); zp = ((torch.tensor(p6, device="cuda") - m["pm"]) / m["ps"]) @ m["V"].T
        return lambda a_env: net((torch.cat([zp.expand(a_env.shape[0], -1), a_env[:, :50].reshape(a_env.shape[0], -1)], 1) - m["xm"]) / m["xs"]) * ys + ym
    def maskT(dims):
        M = torch.zeros((1, vla.C, vla.A), device="cuda"); M[:, :50, dims] = 1.0; return M
    @torch.no_grad()
    def ldenoise(bb, noise, cond, sc, w):
        """cond 에 따른 단계별 업데이트. 반환: 환경 단위 청크, 단계 기록"""
        mm = vla.policy.model; K = vla.K; ppm, kv = vla._prefix(bb, 1); x = noise.to("cuda", torch.float32); dt = -1.0 / K; steps = []
        kind, mk = (cond.split("_", 1) + [None])[:2] if "_" in cond else (cond, None)
        M = maskT(DIMS[mk]) if mk else None
        if kind in ("RA", "RB"):
            u = torch.zeros((1, vla.C, vla.A), device="cuda"); u[0, :50, :D_ACT] = torch.tensor(w.reshape(50, 7), device="cuda"); u = u * M; u = u / u.norm()
        for step in range(K):
            t = 1.0 + step * dt; tt = torch.tensor(t, dtype=torch.float32, device="cuda").expand(1)
            v = mm.denoise_step(prefix_pad_masks=ppm, past_key_values=kv, x_t=x, timestep=tt).float(); x = x + dt * v; x1 = (x - max(t + dt, 1e-3) * v).detach()
            if kind == "base": continue
            with torch.enable_grad():
                xh = x1.clone().requires_grad_(True); r = -sc(vla.unnorm(xh[:, :50, :D_ACT])); (g,) = torch.autograd.grad(r.sum(), xh)
            gn = g.flatten(1).norm(dim=1).clamp_min(1e-8)[:, None, None]
            if kind == "A": upd = ((LAM / K) * g / gn) * M  # 기존 식과 같은 연산 순서 (M=1 이면 기존과 비트 단위 동일)
            elif kind == "B": gm = g * M; upd = (LAM / K) * gm / gm.flatten(1).norm(dim=1).clamp_min(1e-8)[:, None, None]
            elif kind == "RA": upd = ((LAM / K) * (g * M) / gn).norm() * u  # 크기 = 같은 단계 A 업데이트 노름
            elif kind == "RB": upd = (LAM / K) * u
            elif kind == "rand32":
                wt = torch.tensor(w, dtype=torch.float32, device="cuda")
                with torch.enable_grad():
                    xh2 = x1.clone().requires_grad_(True); r2 = (vla.unnorm(xh2[:, :50, :D_ACT]).reshape(1, -1) * wt).sum(1); (g2,) = torch.autograd.grad(r2.sum(), xh2)
                upd = (LAM / K) * g2 / g2.flatten(1).norm(dim=1).clamp_min(1e-8)[:, None, None]
            x = x + upd
            steps.append(dict(grad=g[0, :50, :D_ACT].cpu().numpy(), upd=upd[0, :50, :D_ACT].cpu().numpy(), reward=float(r)))
        return vla.unnorm(x[:, :, :D_ACT]).cpu().numpy(), steps
    task = None; cur = None; rows = []
    for o in orders:
        r = S.iloc[o]; suite, tid = r.task.split("/")[0], int(r.task.split("/t")[1]); init, kt = int(r.init), int(r.k); t0 = 10 * kt; tn = r.task
        z = np.load(SR / "data" / r.src / f"{suite}_t{tid}_i{init}.npz"); st = z["actions"]; obj = str(z["goal_objects"][0])
        if cur != (suite, tid):
            if task is not None: task.close()
            task = LiberoTask(suite, tid); cur = (suite, tid)
        w = np.random.default_rng(o).standard_normal(350).astype(np.float32)
        goal = task.goal(); gobjs = sorted({p[1] for p in goal}); regions = sorted({p[2] for p in goal if len(p) > 2}); allobj = [str(x) for x in z["object_names"]]
        def srec():
            pr = task.contact_pairs(); robot = lambda b: ("robot" in b) or ("gripper" in b)
            other = sorted({b if robot(a) else a for a, b in pr if robot(a) != robot(b) and not any((b if robot(a) else a).startswith(g_) for g_ in gobjs)}); o_ = task.obs
            return (np.array(o_["robot0_eef_pos"]), np.array(o_["robot0_eef_quat"]), float(task.opening()), np.array(task.pos(obj)), np.array(task.quat(obj)), bool(task.gripper_touching(obj)), len(other),
                    np.array(o_["robot0_gripper_qpos"]), np.array([task.pos(n) for n in allobj]), np.array([task.quat(n) for n in allobj]), np.array([task.gripper_touching(n) for n in gobjs]),
                    np.array([task.supported(n) for n in gobjs]), np.array([task.predicate(p) for p in goal]), np.array([task.pos(rg) for rg in regions]) if regions else np.zeros((0, 3)))
        frame = lambda: np.asarray(Image.fromarray(task.obs["agentview_image"][::-1, ::-1]).resize((128, 128)))
        sv, res, frames = {}, {}, {}
        for cond in conds:
            task.reset(init)
            for kk in range(kt):
                for j in range(10): task.step(st[kk, j])
            t = t0; log = StateLogger(task); gl = []; ok = False; closed = False; calls = []; tr = [srec()]; fr = [frame()]
            while t < task.max_steps:
                ag = task.obs["agentview_image"][::-1, ::-1].copy(); wr = task.obs["robot0_eye_in_hand_image"][::-1, ::-1].copy(); bb = vla.batch_for(ag, wr, task.state8(), task.language)
                noise = torch.randn((1, vla.C, vla.A), generator=torch.Generator().manual_seed(1000 * tid + 17 * init + t)); tap.reset()
                base, _ = ldenoise(bb, noise, "base", None, w); g = tap.pop(want_steps=("all",)); pi, pl = g["pre_img"].float().cpu().numpy(), g["pre_lang"].float().cpu().numpy()
                sc = predictor(tn, np.concatenate([pi[:64].mean(0), pi[64:].mean(0), pl.mean(0)]).astype(np.float32)); guided = cond != "base" and not closed; steps = []
                if guided: a, steps = ldenoise(bb, noise, cond, sc, w); tap.reset()
                else: a = base
                with torch.no_grad(): s0, s1 = (float(sc(torch.tensor(v_, dtype=torch.float32, device="cuda"))[0]) for v_ in (base, a))
                calls.append(dict(t=t, guided=guided, base=base[0].astype(np.float32), used=a[0].astype(np.float32), s0=s0, s1=s1, steps=steps))
                for j in range(10):
                    task.step(a[0][j]); gl.append(float(a[0][j][6])); t += 1; log.record(t); tr.append(srec()); fr.append(frame())
                    if task.success(): ok = True; break
                if ok: break
                fa = P2.first_anchor(gl); closed = fa is not None  # 종료는 과제 성공 또는 max_steps 뿐
            p = log.pack(); Tt = p["obj_touch"]; Hh = Tt & ~p["obj_support"]; G_ = np.array(gl)
            fa0 = P2.first_anchor(gl); Lold = (int(np.ceil((fa0 + 66) / 10.0)) * 10 if fa0 is not None else 120)  # 기존 종료 규칙의 창 길이
            ok_old = ok and len(gl) <= Lold; n_ = min(len(gl), Lold)
            rs, tc = P2.judge2(G_[:n_], Tt[:n_], Hh[:n_])  # 첫 파지: 기존과 같은 창·같은 규칙
            if ok_old and rs != "정상파지" and Hh[:n_].any(): rs = "정상파지(성공종료)"
            rs_full, _ = P2.judge2(G_, Tt, Hh)  # 참고: 전체 길이로 판정(덧씌우기 없음)
            res[cond] = dict(result=rs, grasp=rs.startswith("정상파지"), success=ok, success_old_window=ok_old, old_window_len=Lold, success_step=len(gl) if ok else None,
                             result_fullwin=rs_full, t_close=None if tc is None else t0 + tc)
            fa = P2.first_anchor(gl)
            sv.update({f"{cond}|eef": np.array([x[0] for x in tr]), f"{cond}|eefq": np.array([x[1] for x in tr]), f"{cond}|opening": np.array([x[2] for x in tr]), f"{cond}|obj": np.array([x[3] for x in tr]),
                       f"{cond}|objq": np.array([x[4] for x in tr]), f"{cond}|touch": np.array([x[5] for x in tr]), f"{cond}|nother": np.array([x[6] for x in tr]), f"{cond}|gcmd": np.array(gl), f"{cond}|gripq": np.array([x[7] for x in tr]), f"{cond}|allobj": np.array([x[8] for x in tr]),
                       f"{cond}|allobjq": np.array([x[9] for x in tr]), f"{cond}|gtouch": np.array([x[10] for x in tr]), f"{cond}|gsupport": np.array([x[11] for x in tr]), f"{cond}|pred": np.array([x[12] for x in tr]),
                       f"{cond}|regions": np.array([x[13] for x in tr]), f"{cond}|act": np.concatenate([c["used"][:10] for c in calls])[:len(gl)],
                       f"{cond}|call_t": np.array([c["t"] for c in calls]), f"{cond}|guided": np.array([c["guided"] for c in calls]), f"{cond}|base": np.stack([c["base"] for c in calls]),
                       f"{cond}|used": np.stack([c["used"] for c in calls]), f"{cond}|score": np.array([[c["s0"], c["s1"]] for c in calls])})
            gs = [c for c in calls if c["steps"]]
            if gs: sv[f"{cond}|grad"] = np.stack([np.stack([s_["grad"] for s_ in c["steps"]]) for c in gs]); sv[f"{cond}|upd"] = np.stack([np.stack([s_["upd"] for s_ in c["steps"]]) for c in gs])
            frames[cond] = fr
            gi = [c for c in calls if c["guided"]]
            rows.append(dict(order=o, task=tn, init=init, cond=cond, **res[cond], anchor=fa, t0=t0, n_steps=len(gl), end_t=t0 + len(gl), max_steps=task.max_steps, n_guided=len(gi), score_drop=float(np.mean([c["s0"] - c["s1"] for c in gi])) if gi else 0.0))
            print(f"[o{o}] {cond:12s} 첫파지 {rs:10s} 과제(전체) {'성공' if ok else '실패'} (기존창 {'성공' if ok_old else '실패'}) anchor {fa} 길이 {len(gl)} | 유도 {len(gi)} | 예측 하락 {rows[-1]['score_drop']:+.2f} ", flush=True)
        np.savez_compressed(sub / f"o{o:03d}.npz", t0=t0, max_steps=task.max_steps, goal=np.array([" ".join(p) for p in goal]), gobjs=np.array(gobjs), regions=np.array(regions), allobj=np.array(allobj), **sv); pd.DataFrame(rows).to_csv(sub / "summary.csv", index=False)
        post_fail = any(v["grasp"] and not v["success"] for v in res.values()); fb = ("A_full" in res and "B_pos" in res and res["A_full"]["success"] != res["B_pos"]["success"])
        any_succ = any(v["success"] for v in res.values()); vc = list(res) if (post_fail or fb or any_succ) else []
        if vc:
            f1 = ImageFont.truetype(FONT, 11); n = max(len(frames[c]) for c in vc); cols = min(4, len(vc)); rws = (len(vc) + cols - 1) // cols
            wv = imageio.get_writer(sub / f"o{o:03d}_{suite}_t{tid}_i{init}.mp4", fps=10, codec="libx264", quality=7, macro_block_size=1)
            for i in range(n):
                tiles = []
                for c in vc:
                    im = Image.fromarray(frames[c][min(i, len(frames[c]) - 1)]); cv = Image.new("RGB", (128, 128 + 40), (27, 36, 51)); cv.paste(im, (0, 40)); d = ImageDraw.Draw(cv)
                    d.text((4, 2), c, font=f1, fill=(240, 240, 245)); d.text((4, 20), res[c]["result"] + (" · 과제 성공" if res[c]["success"] else ""), font=f1, fill=(120, 200, 140) if res[c]["grasp"] else (240, 150, 90)); tiles.append(np.asarray(cv))
                tiles += [np.zeros_like(tiles[0])] * (rws * cols - len(tiles)); grid = np.concatenate([np.concatenate(tiles[r_ * cols:(r_ + 1) * cols], 1) for r_ in range(rws)], 0)
                head = Image.new("RGB", (grid.shape[1], 26), (245, 246, 248)); ImageDraw.Draw(head).text((6, 4), f"o{o:03d} {tn} i{init} · 스텝 +{i}", font=f1, fill=(27, 36, 51)); wv.append_data(np.concatenate([np.asarray(head), grid], 0))
            wv.close()
    if task is not None: task.close()

if __name__ == "__main__":
    main()
