"""Target ablation: 입력·MLP·학습 설정·LOTO(14 fold)·시드(0,1,2) 고정, 학습 타깃만 변경. 기존 코드·결과 수정 없음. 출력 target_ablation/out/.
기반: tc_train_cf.py(2차 Predictor, target 'mean', data 'all', loss 'mse')와 같은 load/prep/fit(tc_train_v2reg).
회귀 타깃(fold T 마다 H_{-T} 로 저장 latent 에서 재계산, MSE):
  base  = 롤아웃 모든 호출 평균                      A20/A40/A60 = 분기 후 rel<=20/40/60 인 호출 평균 (rel = 분기 기준 호출 스텝)
  A60x  = A60, 단 60스텝 전에 과제 성공으로 끝난 롤아웃은 학습에서 제외(민감도)
  B     = 첫 닫힘(t_close) 뒤 첫 호출(rel > t_close) 점수. 닫힘 없음: rel>=60 인 첫 호출, 없으면 마지막 호출
  Bx    = B, 단 닫힘 없음 롤아웃은 학습에서 제외(보조)
분류 타깃(BCE, 클래스 가중, 순위 손실 없음; 출력 logit, 평가 시 위험 점수 = −logit):
  C0 = 기존 첫 파지 성공(어떤 물체든)   C1 = C0 & 닫힘 순간 목표 물체 수평 오차<=5cm   C2 = <=8cm   (C1·C2 는 근사 라벨)
epoch: 학습 과제 3개 내부 검증에서 자기 손실(MSE 또는 가중 BCE) 최소. 평가 과제 미사용.
추가 기록: 원본->섭동 방향 유한차분 방향미분(ε=0.01), 평가 과제 상태의 기본 π0.5 청크에 대한 지름길·방향 탐침 예측."""
import json, time, argparse, sys
import numpy as np, pandas as pd, torch, torch.nn as nn
from pathlib import Path
FG_ROOT = Path(__file__).resolve().parents[1]  # 저장소의 failure_guidance/ (데이터·결과 폴더도 여기 아래에 둔다)
SR = FG_ROOT; sys.path.insert(0, str(SR))
import tc_train_v2reg as RG
OUT = SR / "target_ablation/out"; OUT.mkdir(parents=True, exist_ok=True); dev = "cuda"; D_ = SR / "results_cf_full/full"
TARGETS = ["base", "A20", "A40", "A60", "A60x", "B", "Bx", "C0", "C1", "C2"]

def load():
    R = pd.DataFrame([json.loads(l) for l in (D_ / "results.jsonl").read_text().splitlines()]); rows, T, LAT, REL = [], [], [], []
    for _, r in R.iterrows():
        z = np.load(D_ / f"o{r.order:03d}_{r.alpha}.npz"); seq = z["seq"]; seq = seq[:50] if len(seq) >= 50 else np.concatenate([seq, np.repeat(seq[-1:], 50 - len(seq), 0)])
        ct = np.array(r.call_t); rel = ct - (ct[0] - 10)
        rows.append(dict(order=r.order, task=r.task, key=r.alpha, family=r.family, y=int(r.grasp), success=bool(r.success_end), t_close=r.t_close,
                         close_xy=float(np.linalg.norm(np.array(r.close_rel)[:2])) if r.close_rel else np.nan))
        T.append(seq.reshape(-1)); LAT.append(z["lat"]); REL.append(rel)
    D = pd.DataFrame(rows); P6 = np.stack([np.load(SR / f"results_tc_prefix/full/o{o:03d}.npz")["agg6144"] for o in D.order]).astype(np.float32)
    return D, dict(P6=P6, T=np.array(T, np.float32)), LAT, REL

def targets_for(h, D, LAT, REL):
    out = {k: np.full(len(D), np.nan, np.float32) for k in ("base", "A20", "A40", "A60", "B")}; flags = dict(a60_short=np.zeros(len(D), bool), b_noclose=np.zeros(len(D), bool), b_no60=np.zeros(len(D), bool))
    for i, (L, rel) in enumerate(zip(LAT, REL)):
        if not len(L): continue
        s = RG.hs(h, L); out["base"][i] = s.mean()
        for W in (20, 40, 60): m = rel <= W; out[f"A{W}"][i] = s[m].mean() if m.any() else np.nan
        flags["a60_short"][i] = rel[-1] < 60
        tc = D.t_close.iloc[i]
        if tc is not None and tc == tc:
            m = rel > tc; out["B"][i] = s[m][0] if m.any() else s[-1]
        else:
            flags["b_noclose"][i] = True; m = rel >= 60
            if m.any(): out["B"][i] = s[m][0]
            else: out["B"][i] = s[-1]; flags["b_no60"][i] = True
    return out, flags

def fit_bce(X, y, tr, seed, va=None, epochs=RG.EPOCHS):
    torch.manual_seed(seed); ok = tr & np.isfinite(y); Xt = torch.tensor(X, device=dev); Y = torch.tensor(np.nan_to_num(y), dtype=torch.float32, device=dev); itr = torch.tensor(np.nonzero(ok)[0], device=dev)
    npos = max(float(y[ok].sum()), 1.0); nneg = max(float(ok.sum() - y[ok].sum()), 1.0); w = torch.where(Y > 0.5, 1.0 / npos, 1.0 / nneg)
    net = RG.Net(X.shape[1]).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2); hist = []
    lossf = lambda p, idx: (nn.functional.binary_cross_entropy_with_logits(p[idx], Y[idx], reduction="none") * w[idx]).sum() / w[idx].sum()
    for ep in range(1, epochs + 1):
        net.train(); p = net(Xt); loss = lossf(p, itr); opt.zero_grad(); loss.backward(); opt.step()
        if va is not None and ep % RG.EV == 0:
            net.eval()
            with torch.no_grad(): pv = net(Xt)
            iv = torch.tensor(np.nonzero(va & np.isfinite(y))[0], device=dev); hist.append((ep, np.nan, float(lossf(pv, iv))))
    net.eval()
    with torch.no_grad(): logit = net(Xt).cpu().numpy()
    return -logit, hist, net, (0.0, -1.0)   # 위험 점수 = −logit (pred = net*ys+ym 와 같은 형태: ys=−1, ym=0)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--targets", default=",".join(TARGETS)); args = ap.parse_args()
    D, F, LAT, REL = load(); sidx = D.order.values; tasks = sorted(D.task.unique()); H = np.load(SR / "results_tc/ours_loto_heads.npz", allow_pickle=True)["heads"].item()
    POOL = pd.read_csv(SR / "results_tc/state_pool.csv").set_index("order")
    # 지름길·방향 탐침용 기본 π0.5 청크와 목표 방향 (상태별)
    PROBE = {}
    for o in np.unique(sidx):
        p = POOL.loc[o]; s_, tid = p.task.split("/")[0], int(p.task.split("/t")[1]); k = int(p.k); z = np.load(SR / "data" / p.src / f"{s_}_t{tid}_i{int(p.init)}.npz")
        names = [str(x) for x in z["object_names"]]; tg = str(z["goal_objects"][0]); oi = names.index(tg) if tg in names else 0; rel = z["obj_pos"][10 * k - 1, oi] - z["eef"][10 * k - 1]
        ch = z["actions"][k].astype(np.float32); hd = rel[:2] / (np.linalg.norm(rel[:2]) + 1e-9); V, nm = [ch], ["base"]
        for s0 in (0, 5, 10, 20, 30, None):
            c = ch.copy(); c[:, 6] = -1.0
            if s0 is not None: c[s0:, 6] = 1.0
            V.append(c); nm.append(f"close_at_{s0}" if s0 is not None else "never_close")
        for nmv, d in (("toward", hd), ("away", -hd)):
            for eps in (0.1, 0.25): c = ch.copy(); c[:, :2] += eps * d; V.append(c); nm.append(f"pos_{nmv}_{eps}")
        PROBE[o] = (np.stack(V).reshape(len(V), -1), nm)
    folds = tasks[:1] if args.smoke else tasks; seeds = [0] if args.smoke else [0, 1, 2]; tl = args.targets.split(",")
    rows, probes, meta, flg = [], [], [], []; t0 = time.time()
    for Tk in folds:
        h = H[Tk]; te = (D.task == Tk).values; trall = ~te; tg, flags = targets_for(h, D, LAT, REL)
        if Tk == folds[0] or True: flg.append(dict(fold=Tk, a60_short=int(flags["a60_short"].sum()), b_noclose=int(flags["b_noclose"].sum()), b_no60=int(flags["b_no60"].sum())))
        Y = {"base": tg["base"], "A20": tg["A20"], "A40": tg["A40"], "A60": tg["A60"], "A60x": np.where(flags["a60_short"], np.nan, tg["A60"]), "B": tg["B"], "Bx": np.where(flags["b_noclose"], np.nan, tg["B"]),
             "C0": D.y.values.astype(float), "C1": (D.y.values.astype(bool) & (D.close_xy.values <= 0.05)).astype(float), "C2": (D.y.values.astype(bool) & (D.close_xy.values <= 0.08)).astype(float)}
        trt = [t for t in tasks if t != Tk]
        for tn in tl:
            y = Y[tn]; cls = tn.startswith("C")
            for seed in seeds:
                rng = np.random.default_rng(1000 * seed + tasks.index(Tk)); inner = set(rng.choice(trt, min(3, len(trt) - 1), replace=False)); va = trall & D.task.isin(inner).values; itr = trall & ~va
                Xi, _ = RG.prep(F, ("P6", "T"), sidx, itr)
                if cls: _, hist, _, _ = fit_bce(Xi, y, itr, seed, va)
                else: _, hist, _, _ = RG.fit(Xi, y, sidx, itr, 0.0, seed, va)
                ep = min(hist, key=lambda r: r[2])[0]
                X, prm = RG.prep(F, ("P6", "T"), sidx, trall)
                p, _, net, (ym, ys) = fit_bce(X, y, trall, seed, epochs=ep) if cls else RG.fit(X, y, sidx, trall, 0.0, seed, epochs=ep)
                tr_ok = trall & np.isfinite(y); sd_pred = float(np.std(p[tr_ok])); sd_y = float(np.std(y[tr_ok]))
                xm, xs = prm["xm"], prm["xs"]; dd = {}
                for i in np.nonzero(te & (D.family == "perturb").values)[0]:
                    o = sidx[i]; j = np.nonzero((sidx == o) & (D.key == "pi_orig").values)[0][0]; dv = F["T"][i] - F["T"][j]; dv = dv / (np.linalg.norm(dv) + 1e-9)
                    Xb = np.concatenate([X[j][None]] * 2); Xb[1, -350:] += 0.01 * dv / xs[-350:]
                    with torch.no_grad(): v = net(torch.tensor(Xb, device=dev)).cpu().numpy() * ys
                    dd[i] = float(v[1] - v[0])
                for i in np.nonzero(te)[0]:
                    rows.append(dict(target=tn, fold=Tk, seed=seed, order=int(sidx[i]), key=D.key[i], family=D.family[i], pred=float(p[i]), y_own=float(y[i]) if np.isfinite(y[i]) else np.nan,
                                     y_grasp=int(D.y[i]), close_xy=float(D.close_xy[i]), dirderiv=dd.get(i, np.nan), a60_short=bool(flags["a60_short"][i]), b_noclose=bool(flags["b_noclose"][i])))
                # 탐침: 평가 과제 상태의 기본 청크
                zp_states = sorted(set(sidx[te]))
                for o in zp_states:
                    Vf, nm = PROBE[o]; j = np.nonzero((sidx == o) & (D.key == "pi_orig").values)[0][0]
                    Xp = np.repeat(X[j][None], len(Vf), 0); Xp[:, -350:] = (Vf - xm[-350:]) / xs[-350:]
                    with torch.no_grad(): v = net(torch.tensor(Xp.astype(np.float32), device=dev)).cpu().numpy() * ys + ym
                    probes.append(dict(target=tn, fold=Tk, seed=seed, order=int(o), sd_pred_train=sd_pred, sd_y_train=sd_y, **{n_: float(v_ - v[0]) for n_, v_ in zip(nm[1:], v[1:])}))
                meta.append(dict(target=tn, fold=Tk, seed=seed, epoch=int(ep), n_train=int(tr_ok.sum()), sd_y_train=sd_y, sd_pred_train=sd_pred))
        print(f"[{Tk}] {time.time() - t0:.0f}s", flush=True)
    tag = "smoke" if args.smoke else "main"
    pd.DataFrame(rows).to_csv(OUT / f"predictions_{tag}.csv", index=False); pd.DataFrame(probes).to_csv(OUT / f"probes_{tag}.csv", index=False)
    pd.DataFrame(meta).to_csv(OUT / f"meta_{tag}.csv", index=False); pd.DataFrame(flg).to_csv(OUT / f"flags_{tag}.csv", index=False); print("done", time.time() - t0)

if __name__ == "__main__":
    main()
