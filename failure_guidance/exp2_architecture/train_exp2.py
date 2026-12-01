"""Exp 2 — 네트워크 구조 ablation. 입력·전처리·타깃·LOTO·epoch 선택·최적화는 exp1 base(=기존 2차 모델) 와 동일. 기존 코드·결과 수정 없음. 출력 exp2_architecture/results/.
모델: mlp(기존), tcn(2-A), gru(2-B), tf(2-C), tf_nope(2-C', 위치 임베딩 제거). models.py.
추가 기록: (1) 손실 곡선: 내부 학습 손실·내부 검증 MSE(20 epoch 마다), 최종 학습 손실  (2) 시간 순서 섞기(평가 때만, 시드별 고정 순열로 50 스텝 재배열한 입력의 예측)
(3) 원본 행동 주변 기울기: ||∇_T 예측||(환경 단위), 실제 섭동 방향과의 코사인, −기울기 방향으로 실제 섭동과 같은 크기만큼 움직였을 때의 예측 변화.
GRU 기울기 계산은 cuDNN 비활성(eval 모드 backward 제약), 결과 동일."""
import json, time, argparse
import numpy as np, pandas as pd, torch
from pathlib import Path
FG_ROOT = Path(__file__).resolve().parents[1]  # 저장소의 failure_guidance/ (데이터·결과 폴더도 여기 아래에 둔다)
from models import MLP, TCN, GRUNet, TFNet
SR = FG_ROOT; OUT = SR / "exp2_architecture/results"; OUT.mkdir(parents=True, exist_ok=True); dev = "cuda"
EPOCHS, EV, NPC = 300, 20, 128
MODELS = {"mlp": lambda k: MLP(k), "tcn": lambda k: TCN(k), "gru": lambda k: GRUNet(k), "tf": lambda k: TFNet(k), "tf_nope": lambda k: TFNet(k, pe=False)}
def hs(h, x): return ((x - h["mu"]) / h["sd"]).astype(np.float32) @ h["W"].astype(np.float32) + np.float32(h["b"])
def gradctx(name): return torch.backends.cudnn.flags(enabled=(name != "gru"))

def load():
    D_ = SR / "results_cf_full/full"; R = pd.DataFrame([json.loads(l) for l in (D_ / "results.jsonl").read_text().splitlines()]); rows, T, LAT = [], [], []
    for _, r in R.iterrows():
        z = np.load(D_ / f"o{r.order:03d}_{r.alpha}.npz"); seq = z["seq"]; seq = seq[:50] if len(seq) >= 50 else np.concatenate([seq, np.repeat(seq[-1:], 50 - len(seq), 0)])
        rows.append(dict(order=r.order, task=r.task, key=r.alpha, family=r.family, y=int(r.grasp))); T.append(seq.reshape(-1)); LAT.append(z["lat"])
    return pd.DataFrame(rows), np.array(T, np.float32), LAT

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--models", default=",".join(MODELS)); args = ap.parse_args()
    D, T, LAT = load(); sidx = D.order.values; tasks = sorted(D.task.unique()); H = np.load(SR / "results_tc/ours_loto_heads.npz", allow_pickle=True)["heads"].item()
    orders = sorted(set(sidx)); si = np.array([orders.index(o) for o in sidx]); P6s = np.stack([np.load(SR / f"results_tc_prefix/full/o{o:03d}.npz")["agg6144"] for o in orders]).astype(np.float32)
    folds = tasks[:1] if args.smoke else tasks; seeds = [0] if args.smoke else [0, 1, 2]; names = args.models.split(",")
    rows, meta, curves, grads = [], [], [], []; t0 = time.time()
    def prep(fit_rows, Tin=None):
        u = np.array(sorted({orders.index(o) for o in set(sidx[fit_rows].tolist())})); pm, ps = P6s[u].mean(0), P6s[u].std(0) + 1e-6
        _, _, Vt = np.linalg.svd((P6s[u] - pm) / ps, full_matrices=False); Z = ((P6s - pm) / ps) @ Vt[:min(NPC, len(u) - 1)].T
        X = np.concatenate([Z[si], T], 1).astype(np.float32); xm, xs = X[fit_rows].mean(0), X[fit_rows].std(0) + 1e-6; return (X - xm) / xs, xm, xs, Z.shape[1]
    def fit(name, X, k, y, tr, seed, va=None, epochs=EPOCHS):
        torch.manual_seed(seed); ok = tr & np.isfinite(y); ym, ys = y[ok].mean(), y[ok].std() + 1e-6; Xt = torch.tensor(X, device=dev)
        Y = torch.tensor(np.nan_to_num((y - ym) / ys), dtype=torch.float32, device=dev); itr = torch.tensor(np.nonzero(ok)[0], device=dev)
        net = MODELS[name](k).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2); hist, tl = [], []
        for ep in range(1, epochs + 1):
            net.train(); p = net(Xt); loss = ((p[itr] - Y[itr]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
            if ep % EV == 0:
                tl.append((ep, float(loss.detach())))
                if va is not None:
                    net.eval()
                    with torch.no_grad(): pv = net(Xt).cpu().numpy() * ys + ym
                    m = va & np.isfinite(y); hist.append((ep, float(np.mean((pv[m] - y[m]) ** 2))))
        net.eval()
        with torch.no_grad(): pred = net(Xt).cpu().numpy() * ys + ym
        return pred, hist, tl, net, ys, ym
    for Tk in folds:
        te = (D.task == Tk).values; tr = ~te; y = np.array([hs(H[Tk], L).mean() if len(L) else np.nan for L in LAT]); trt = [t for t in tasks if t != Tk]
        for seed in seeds:
            rng = np.random.default_rng(1000 * seed + tasks.index(Tk)); inner = set(rng.choice(trt, min(3, len(trt) - 1), replace=False)); va = tr & D.task.isin(inner).values; itr = tr & ~va
            Xi, _, _, ki = prep(itr); X, xm, xs, k = prep(tr); tperm = np.random.default_rng(555 + seed).permutation(50)
            Tsh = T.reshape(-1, 50, 7)[:, tperm].reshape(-1, 350); Xsh = (np.concatenate([X[:, :k] * xs[:k] + xm[:k], Tsh], 1) - xm) / xs
            for name in names:
                _, hist, tli, _, _, _ = fit(name, Xi, ki, y, itr, seed, va); ep = min(hist, key=lambda r: r[1])[0]
                p, _, tlf, net, ys, ym = fit(name, X, k, y, tr, seed, epochs=ep)
                curves.append(dict(model=name, fold=Tk, seed=seed, epoch=int(ep), inner_train=tli, inner_val=hist, final_train=tlf))
                with torch.no_grad(): psh = net(torch.tensor(Xsh.astype(np.float32), device=dev)).cpu().numpy() * ys + ym
                tc = slice(k, k + 350); fd, ag = {}, {}
                for o in sorted(set(sidx[te])):
                    j = np.nonzero((sidx == o) & (D.key == "pi_orig").values)[0][0]
                    xj = torch.tensor(X[j][None], device=dev, requires_grad=True)
                    with gradctx(name): net(xj).sum().backward()
                    g = xj.grad[0, tc].cpu().numpy() / xs[tc] * ys  # d pred / d T(환경 단위)
                    pr = np.nonzero((sidx == o) & (D.family == "perturb").values)[0]; cos, nrm, dpred_grad = [], [], []
                    for i in pr:
                        dv = T[i] - T[j]; r = np.linalg.norm(dv); u = dv / (r + 1e-9)
                        Xb = np.stack([X[j], X[j]]); Xb[1, tc] += 0.01 * u / xs[tc]
                        with torch.no_grad(): v = net(torch.tensor(Xb, device=dev)).cpu().numpy() * ys
                        fd[i] = float(v[1] - v[0]); ag[i] = float(g @ u); cos.append(float(g @ u / (np.linalg.norm(g) + 1e-12))); nrm.append(r)
                    for r in sorted(set(np.round(nrm, 6))):  # −기울기 방향으로 실제 섭동과 같은 L2 크기만큼 이동
                        xs_ = np.stack([X[j], X[j]]); xs_[1, tc] += (-g / (np.linalg.norm(g) + 1e-12)) * r / xs[tc]
                        with torch.no_grad(): v = net(torch.tensor(xs_, device=dev)).cpu().numpy() * ys
                        dpred_grad.append((float(r), float(v[1] - v[0])))
                    grads.append(dict(model=name, fold=Tk, seed=seed, order=int(o), grad_norm=float(np.linalg.norm(g)), cos=cos, dpred_along_neg_grad=dpred_grad,
                                      true_d=[float(y[i] - y[j]) for i in pr], pred_d=[float(p[i] - p[j]) for i in pr], pert_norm=[float(v_) for v_ in nrm]))
                for i in np.nonzero(te)[0]:
                    rows.append(dict(config=name, fold=Tk, seed=seed, order=int(sidx[i]), key=D.key[i], family=D.family[i], pred=float(p[i]), pred_tshuf=float(psh[i]), y_score=float(y[i]), y=int(D.y[i]), dd_fd=fd.get(i, np.nan), dd_ag=ag.get(i, np.nan)))
                rec = dict(config=name, fold=Tk, seed=seed, epoch=int(ep), d=int(X.shape[1]), h=0, params=int(sum(q.numel() for q in net.parameters())))
                if seed == 0 and Tk == folds[0]:
                    xb = torch.tensor(X[:1], device=dev, requires_grad=True); ts = []
                    for _ in range(600):
                        torch.cuda.synchronize(); a = time.perf_counter()
                        with gradctx(name): net(xb).sum().backward()
                        torch.cuda.synchronize(); ts.append(time.perf_counter() - a); xb.grad = None
                    rec["latency_ms"] = float(np.median(ts[100:]) * 1e3)
                meta.append(rec)
        print(f"[{Tk}] {time.time() - t0:.0f}s", flush=True)
    tag = "smoke" if args.smoke else "main"
    pd.DataFrame(rows).to_csv(OUT / f"predictions_{tag}.csv", index=False); pd.DataFrame(meta).to_csv(OUT / f"meta_{tag}.csv", index=False)
    json.dump(curves, open(OUT / f"curves_{tag}.json", "w")); json.dump(grads, open(OUT / f"grads_{tag}.json", "w")); print("done", time.time() - t0)

if __name__ == "__main__":
    main()
