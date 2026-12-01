"""Exp 1 — Condition ablation (MLP·타깃·LOTO·후보 집합 유지). 기존 코드·결과 수정 없음. 출력 exp1_condition/results/.
기존 2차 guidance 모델(tc_train_cf: target 'mean', data 'all', loss 'mse')과 같은 절차:
  데이터 results_cf_full 3,094 롤아웃(119 상태 x 26), LOTO 14 fold, 시드 0·1·2, 타깃 = 롤아웃 모든 호출 base failure predictor 점수 평균(fold 헤드 H_{-T}),
  Net Linear(d,h)-ReLU-Drop0.2-Linear(h,h)-ReLU-Drop0.2-Linear(h,1) (h=128, 넓힌 대조만 변경), AdamW 1e-3 wd 1e-2, 전체 배치, 최대 300 epoch,
  epoch = 학습 과제 3개 내부 검증 MSE 최소(20 단위). 내부 검증 단계의 모든 전처리(PCA·표준화)는 내부 학습 상태로만, 최종은 fold 학습 상태로만 적합.
입력 블록(상태 수준 블록은 같은 상태 26 롤아웃에 공통): P6(prefix agg6144 -> PCA min(128,n-1)), PR(proprio 15), SP(이미지 토큰 PCA8 -> 카메라별 4x4 격자 평균 = 256),
  TMP(과거 이력 82), SC(base failure predictor 점수 이력 4: 호출 k-3..k, fold 헤드), T(실행 행동 50x7, 항상 마지막). 전체를 학습 샘플 평균·SD 로 표준화.
대조: *_sh = 추가 블록만 상태 간 무작위 재배치(시드별, 차원·분포 유지, 정보 제거) / wide* = Baseline 입력에 은닉 폭을 키워 파라미터 수를 C 또는 D1 과 맞춤.
기록: 예측, 유한차분 방향미분(원본 -> 각 섭동 방향 ε=0.01) 과 autograd 방향미분, 선택 epoch, 파라미터 수, 추론 시간(batch 1 forward+backward)."""
import json, time, argparse
import numpy as np, pandas as pd, torch, torch.nn as nn
from pathlib import Path
FG_ROOT = Path(__file__).resolve().parents[1]  # 저장소의 failure_guidance/ (데이터·결과 폴더도 여기 아래에 둔다)
SR = FG_ROOT; OUT = SR / "exp1_condition/results"; OUT.mkdir(parents=True, exist_ok=True); dev = "cuda"
EPOCHS, EV, NPC, KSP = 300, 20, 128, 8
CFGS = {"base": [], "A": ["PR"], "B": ["SP"], "C": ["PR", "SP"], "D0": ["PR", "SP", "TMP"], "D1": ["PR", "SP", "TMP", "SC"],
        "A_sh": ["PR"], "B_sh": ["SP"], "C_sh": ["PR", "SP"], "D0_sh": ["PR", "SP", "TMP"], "D1_sh": ["PR", "SP", "TMP", "SC"], "wideC": [], "wideD1": []}

class Net(nn.Module):
    def __init__(self, d, h=128): super().__init__(); self.f = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(0.2), nn.Linear(h, h), nn.ReLU(), nn.Dropout(0.2), nn.Linear(h, 1))
    def forward(self, x): return self.f(x)[:, 0]
nparam = lambda d, h: d * h + h + h * h + h + h + 1
def width_for(d, target):
    h = 128
    while nparam(d, h + 1) <= target: h += 1
    return h if abs(nparam(d, h) - target) <= abs(nparam(d, h + 1) - target) else h + 1
def hs(h, x): return ((x - h["mu"]) / h["sd"]).astype(np.float32) @ h["W"].astype(np.float32) + np.float32(h["b"])

def load():
    D_ = SR / "results_cf_full/full"; R = pd.DataFrame([json.loads(l) for l in (D_ / "results.jsonl").read_text().splitlines()]); rows, T, LAT = [], [], []
    for _, r in R.iterrows():
        z = np.load(D_ / f"o{r.order:03d}_{r.alpha}.npz"); seq = z["seq"]; seq = seq[:50] if len(seq) >= 50 else np.concatenate([seq, np.repeat(seq[-1:], 50 - len(seq), 0)])
        rows.append(dict(order=r.order, task=r.task, key=r.alpha, family=r.family, y=int(r.grasp))); T.append(seq.reshape(-1)); LAT.append(z["lat"])
    return pd.DataFrame(rows), np.array(T, np.float32), LAT

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--configs", default=",".join(CFGS)); args = ap.parse_args()
    D, T, LAT = load(); sidx = D.order.values; tasks = sorted(D.task.unique()); H = np.load(SR / "results_tc/ours_loto_heads.npz", allow_pickle=True)["heads"].item()
    CN = np.load(SR / "exp1_condition/conditions.npz"); orders = list(CN["orders"]); si = np.array([orders.index(o) for o in sidx])  # 롤아웃 -> 상태 index
    PX = {o: np.load(SR / f"results_tc_prefix/full/o{o:03d}.npz") for o in orders}
    P6s = np.stack([PX[o]["agg6144"] for o in orders]).astype(np.float32); TOK = np.stack([PX[o]["pre_img"] for o in orders]).astype(np.float32)  # (S,128,2048)
    PRs, TMPs, LHs = CN["PR"], CN["TMP"], CN["LH"]
    print(f"롤아웃 {len(D)}, 상태 {len(orders)}, 과제 {len(tasks)} (fold 수)", flush=True)
    folds = tasks[:1] if args.smoke else tasks; seeds = [0] if args.smoke else [0, 1, 2]; cfgs = args.configs.split(",")
    rows, meta = [], []; t0 = time.time()

    def build(blocks, fit_states, perm, Tk):
        """상태 수준 블록 계산 (fit_states 로만 적합). perm: 추가 블록용 상태 재배치(None=원래)."""
        u = np.array(sorted(fit_states)); out = {}
        pm, ps = P6s[u].mean(0), P6s[u].std(0) + 1e-6; _, _, Vt = np.linalg.svd((P6s[u] - pm) / ps, full_matrices=False); out["P6"] = ((P6s - pm) / ps) @ Vt[:min(NPC, len(u) - 1)].T
        g = (lambda a: a[perm]) if perm is not None else (lambda a: a)
        for b in blocks:
            if b == "PR": out[b] = g(PRs)
            elif b == "TMP": out[b] = g(TMPs)
            elif b == "SC": hh = H[Tk]; out[b] = g(np.stack([hs(hh, LHs[s]) for s in range(len(orders))]))
            elif b == "SP":
                tk = g(TOK); X = tk[u].reshape(-1, tk.shape[-1]); mi, sd_ = X.mean(0), X.std(0) + 1e-6
                _, _, V = torch.linalg.svd(torch.tensor((X - mi) / sd_, device=dev), full_matrices=False); V = V[:KSP].cpu().numpy()
                Z = (((tk - mi) / sd_) @ V.T).reshape(len(orders), 2, 8, 8, KSP); Z = Z.reshape(len(orders), 2, 4, 2, 4, 2, KSP).mean((3, 5)); out[b] = Z.reshape(len(orders), -1)
        return out
    def prep(blocks, fit_rows, perm, Tk):
        sb = build(blocks, {orders.index(o) for o in set(sidx[fit_rows].tolist())}, perm, Tk)
        X = np.concatenate([sb["P6"][si]] + [sb[b][si] for b in blocks] + [T], 1).astype(np.float32)
        xm, xs = X[fit_rows].mean(0), X[fit_rows].std(0) + 1e-6; return (X - xm) / xs, xs
    def fit(X, y, tr, seed, va=None, epochs=EPOCHS, h=128):
        torch.manual_seed(seed); ok = tr & np.isfinite(y); ym, ys = y[ok].mean(), y[ok].std() + 1e-6; Xt = torch.tensor(X, device=dev)
        Y = torch.tensor(np.nan_to_num((y - ym) / ys), dtype=torch.float32, device=dev); itr = torch.tensor(np.nonzero(ok)[0], device=dev)
        net = Net(X.shape[1], h).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2); hist = []
        for ep in range(1, epochs + 1):
            net.train(); p = net(Xt); loss = ((p[itr] - Y[itr]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
            if va is not None and ep % EV == 0:
                net.eval()
                with torch.no_grad(): pv = net(Xt).cpu().numpy() * ys + ym
                m = va & np.isfinite(y); hist.append((ep, float(np.mean((pv[m] - y[m]) ** 2))))
        net.eval()
        with torch.no_grad(): pred = net(Xt).cpu().numpy() * ys + ym
        return pred, hist, net, ys

    for Tk in folds:
        te = (D.task == Tk).values; tr = ~te; y = np.array([hs(H[Tk], L).mean() if len(L) else np.nan for L in LAT]); trt = [t for t in tasks if t != Tk]
        for seed in seeds:
            rng = np.random.default_rng(1000 * seed + tasks.index(Tk)); inner = set(rng.choice(trt, min(3, len(trt) - 1), replace=False)); va = tr & D.task.isin(inner).values; itr = tr & ~va
            perm = np.random.default_rng(777 + seed).permutation(len(orders))
            for cfg in cfgs:
                blocks = CFGS[cfg]; pm_ = perm if cfg.endswith("_sh") else None; h = 128
                if cfg.startswith("wide"):
                    ref = "C" if cfg == "wideC" else "D1"; Xr, _ = prep(CFGS[ref], tr, None, Tk); Xb0, _ = prep([], tr, None, Tk); h = width_for(Xb0.shape[1], nparam(Xr.shape[1], 128))
                Xi, _ = prep(blocks, itr, pm_, Tk); _, hist, _, _ = fit(Xi, y, itr, seed, va, h=h); ep = min(hist, key=lambda r: r[1])[0]
                X, xs = prep(blocks, tr, pm_, Tk); p, _, net, ys = fit(X, y, tr, seed, epochs=ep, h=h)
                tc = slice(X.shape[1] - 350, X.shape[1]); fd, ag = {}, {}
                for i in np.nonzero(te & (D.family == "perturb").values)[0]:
                    o = sidx[i]; j = np.nonzero((sidx == o) & (D.key == "pi_orig").values)[0][0]; dv = T[i] - T[j]; dv = dv / (np.linalg.norm(dv) + 1e-9)
                    Xb = np.stack([X[j], X[j]]); Xb[1, tc] += 0.01 * dv / xs[tc]
                    with torch.no_grad(): v = net(torch.tensor(Xb, device=dev)).cpu().numpy() * ys
                    fd[i] = float(v[1] - v[0]); xj = torch.tensor(X[j][None], device=dev, requires_grad=True); net(xj).sum().backward()
                    ag[i] = float((xj.grad[0, tc].cpu().numpy() / xs[tc] * ys) @ dv)
                for i in np.nonzero(te)[0]:
                    rows.append(dict(config=cfg, fold=Tk, seed=seed, order=int(sidx[i]), key=D.key[i], family=D.family[i], pred=float(p[i]), y_score=float(y[i]), y=int(D.y[i]), dd_fd=fd.get(i, np.nan), dd_ag=ag.get(i, np.nan)))
                rec = dict(config=cfg, fold=Tk, seed=seed, epoch=int(ep), d=int(X.shape[1]), h=int(h), params=int(sum(q.numel() for q in net.parameters())))
                if seed == 0 and Tk == folds[0]:
                    xb = torch.tensor(X[:1], device=dev, requires_grad=True); ts = []
                    for _ in range(1100):
                        torch.cuda.synchronize(); a = time.perf_counter(); net(xb).sum().backward(); torch.cuda.synchronize(); ts.append(time.perf_counter() - a); xb.grad = None
                    rec["latency_ms"] = float(np.median(ts[100:]) * 1e3)
                meta.append(rec)
        print(f"[{Tk}] {time.time() - t0:.0f}s", flush=True)
    tag = "smoke" if args.smoke else "main"
    pd.DataFrame(rows).to_csv(OUT / f"predictions_{tag}.csv", index=False); pd.DataFrame(meta).to_csv(OUT / f"meta_{tag}.csv", index=False); print("done", time.time() - t0)

if __name__ == "__main__":
    main()
