"""[Exp1-C exploratory control for Exp 4] Exp1 config C (= P6 + proprio PR(15) + spatial SP(256) + T, concat MLP h=128) retrained with the Exp 4 pipeline
because exp1_condition saved no checkpoints; predictions are checked against exp1_condition/results/predictions_main.csv (config C) for an exact match.
Outputs use tag 'exp1c'. Original Exp 4 docstring follows.
Exp 4 — state–trajectory interaction architecture ablation. Training + per-fold evaluation records. Existing code/results/checkpoints are read only.
Pipeline (load, target, prep, fit, epoch selection) follows exp2_architecture/train_exp2.py and exp1_condition/train_exp1.py ('SP' block) exactly:
  target y = mean over all policy calls of fold head H_{-T}; LOTO over 14 tasks; seeds 0,1,2; inner validation = 3 training tasks (rng 1000*seed+fold idx),
  epoch = argmin inner-val MSE (every 20, <= 300); final fit on all training tasks; AdamW lr 1e-3 wd 1e-2, full batch, MSE on standardized target.
Records per (config, fold, seed): predictions on the held-out task, FD (eps=0.01) and autograd directional derivatives at the pi0.5 original toward each perturb,
gradient norm and predicted change along -grad, shortcut/direction probes on the stored base pi0.5 chunk (as target_ablation), evaluation-time state shuffle / zero
(out-of-distribution sensitivity), cross-attention statistics (C models), per-step readout r_t (C models, internal contributions), curves, latency, checkpoints."""
import json, time, argparse, sys
import numpy as np, pandas as pd, torch
from pathlib import Path
FG_ROOT = Path(__file__).resolve().parents[1]  # 저장소의 failure_guidance/ (데이터·결과 폴더도 여기 아래에 둔다)
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from models import build, NSP
SR = FG_ROOT; dev = "cuda"; EPOCHS, EV, NPC, KSP = 300, 20, 128, 8
CONFIGS = ["mlp_prop_spatial"]
def hs(h, x): return ((x - h["mu"]) / h["sd"]).astype(np.float32) @ h["W"].astype(np.float32) + np.float32(h["b"])

def load():
    D_ = SR / "results_cf_full/full"; R = pd.DataFrame([json.loads(l) for l in (D_ / "results.jsonl").read_text().splitlines()]); rows, T, LAT = [], [], []
    for _, r in R.iterrows():
        z = np.load(D_ / f"o{r.order:03d}_{r.alpha}.npz"); seq = z["seq"]; seq = seq[:50] if len(seq) >= 50 else np.concatenate([seq, np.repeat(seq[-1:], 50 - len(seq), 0)])
        rows.append(dict(order=r.order, task=r.task, key=r.alpha, family=r.family, y=int(r.grasp), close_xy=float(np.linalg.norm(np.array(r.close_rel)[:2])) if r.close_rel else np.nan))
        T.append(seq.reshape(-1)); LAT.append(z["lat"])
    return pd.DataFrame(rows), np.array(T, np.float32), LAT

def probes_for(orders):
    """base pi0.5 chunk of each state (stored actions[k]) and its variants: close start 0/5/10/20/30/never, xy shift toward/away from target 0.1/0.25 (target_ablation)."""
    POOL = pd.read_csv(SR / "results_tc/state_pool.csv").set_index("order"); PROBE = {}
    for o in orders:
        p = POOL.loc[o]; s_, tid = p.task.split("/")[0], int(p.task.split("/t")[1]); k = int(p.k); z = np.load(SR / "data" / p.src / f"{s_}_t{tid}_i{int(p.init)}.npz")
        names = [str(x) for x in z["object_names"]]; tg = str(z["goal_objects"][0]); oi = names.index(tg) if tg in names else 0; rel = z["obj_pos"][10 * k - 1, oi] - z["eef"][10 * k - 1]
        ch = z["actions"][k].astype(np.float32); hd = rel[:2] / (np.linalg.norm(rel[:2]) + 1e-9); V, nm = [ch], ["base"]
        for s0 in (0, 5, 10, 20, 30, None):
            c = ch.copy(); c[:, 6] = -1.0
            if s0 is not None: c[s0:, 6] = 1.0
            V.append(c); nm.append(f"close_at_{s0}" if s0 is not None else "never_close")
        for nmv, d in (("toward", hd), ("away", -hd)):
            for eps in (0.1, 0.25): c = ch.copy(); c[:, :2] += eps * d; V.append(c); nm.append(f"pos_{nmv}_{eps}")
        PROBE[o] = (np.stack(V).reshape(len(V), -1).astype(np.float32), nm)
    return PROBE

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--configs", default=",".join(CONFIGS)); args = ap.parse_args()
    tag = "exp1c_smoke" if args.smoke else "exp1c"; OUT = HERE / "results"; CK = HERE / "ckpt" / tag; OUT.mkdir(exist_ok=True); CK.mkdir(parents=True, exist_ok=True)
    D, T, LAT = load(); sidx = D.order.values; tasks = sorted(D.task.unique()); H = np.load(SR / "results_tc/ours_loto_heads.npz", allow_pickle=True)["heads"].item()
    CN = np.load(SR / "exp1_condition/conditions.npz"); orders = list(CN["orders"]); assert orders == sorted(set(sidx.tolist())); si = np.array([orders.index(o) for o in sidx])
    PX = {o: np.load(SR / f"results_tc_prefix/full/o{o:03d}.npz") for o in orders}
    P6s = np.stack([PX[o]["agg6144"] for o in orders]).astype(np.float32); TOK = np.stack([PX[o]["pre_img"] for o in orders]).astype(np.float32)
    PRs = CN["PR"].astype(np.float32); state_task = {o: D.task[sidx == o].iloc[0] for o in orders}; PROBE = probes_for(orders)
    folds = tasks[:1] if args.smoke else tasks; seeds = [0] if args.smoke else [0, 1, 2]; cfgs = args.configs.split(",")
    # fixed state permutation for the shuffle sensitivity: each state -> a state of a different task (deterministic)
    rngp = np.random.default_rng(4242); SHUF = {}
    for o in orders:
        cand = [q for q in orders if state_task[q] != state_task[o]]; SHUF[o] = int(rngp.choice(cand))
    rows, meta, curves, grads, probes, attn = [], [], [], [], [], []; t0 = time.time()

    def state_blocks(fit_rows, use_sp):
        u = np.array(sorted({orders.index(o) for o in set(sidx[fit_rows].tolist())})); out = {}
        pm, ps = P6s[u].mean(0), P6s[u].std(0) + 1e-6; _, _, Vt = np.linalg.svd((P6s[u] - pm) / ps, full_matrices=False); out["P6"] = ((P6s - pm) / ps) @ Vt[:min(NPC, len(u) - 1)].T
        prm = dict(pm=pm, ps=ps, V=Vt[:min(NPC, len(u) - 1)])
        if use_sp:  # identical to exp1_condition/train_exp1.py build('SP')
            X = TOK[u].reshape(-1, TOK.shape[-1]); mi, sd_ = X.mean(0), X.std(0) + 1e-6
            _, _, V = torch.linalg.svd(torch.tensor((X - mi) / sd_, device=dev), full_matrices=False); V = V[:KSP].cpu().numpy()
            Z = (((TOK - mi) / sd_) @ V.T).reshape(len(orders), 2, 8, 8, KSP); Z = Z.reshape(len(orders), 2, 4, 2, 4, 2, KSP).mean((3, 5)); out["SP"] = Z.reshape(len(orders), -1); prm.update(sp_mi=mi, sp_sd=sd_, sp_V=V)
        return out, prm
    def prep(fit_rows, use_sp):
        sb, prm = state_blocks(fit_rows, use_sp); X = np.concatenate([sb["P6"][si], PRs[si]] + ([sb["SP"][si]] if use_sp else []) + [T], 1).astype(np.float32)  # Exp1 order [P6, PR, SP, T]
        xm, xs = X[fit_rows].mean(0), X[fit_rows].std(0) + 1e-6; prm.update(xm=xm, xs=xs); return (X - xm) / xs, sb["P6"].shape[1], prm
    def fit(name, X, k, y, tr, seed, va=None, epochs=EPOCHS):
        torch.manual_seed(seed); ok = tr & np.isfinite(y); ym, ys = y[ok].mean(), y[ok].std() + 1e-6; Xt = torch.tensor(X, device=dev)
        Y = torch.tensor(np.nan_to_num((y - ym) / ys), dtype=torch.float32, device=dev); itr = torch.tensor(np.nonzero(ok)[0], device=dev)
        net = build(name, k).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2); hist, tl = [], []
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
    def predict(net, Xa, ys, ym):
        with torch.no_grad(): return net(torch.tensor(Xa.astype(np.float32), device=dev)).cpu().numpy() * ys + ym

    for Tk in folds:
        te = (D.task == Tk).values; tr = ~te; y = np.array([hs(H[Tk], L).mean() if len(L) else np.nan for L in LAT]); trt = [t for t in tasks if t != Tk]
        test_states = sorted(set(sidx[te].tolist()))
        for seed in seeds:
            rng = np.random.default_rng(1000 * seed + tasks.index(Tk)); inner = set(rng.choice(trt, min(3, len(trt) - 1), replace=False)); va = tr & D.task.isin(inner).values; itr = tr & ~va
            for name in cfgs:
                use_sp = name in NSP; Xi, ki, _ = prep(itr, use_sp); _, hist, tli, _, _, _ = fit(name, Xi, ki, y, itr, seed, va); ep = min(hist, key=lambda r: r[1])[0]
                X, k, prm = prep(tr, use_sp); xs, xm = prm["xs"], prm["xm"]; p, _, tlf, net, ys, ym = fit(name, X, k, y, tr, seed, epochs=ep)
                ns = k + 15 + (256 if use_sp else 0); tc = slice(ns, ns + 350); sd_pred = float(np.std(p[tr & np.isfinite(y)]))
                curves.append(dict(config=name, fold=Tk, seed=seed, epoch=int(ep), inner_train=tli, inner_val=hist, final_train=tlf))
                # state-perturbed inputs (evaluation only; out of distribution)
                Xsh = X.copy(); Xz = X.copy(); Xz[:, :ns] = 0.0
                for i in np.nonzero(te)[0]: Xsh[i, :ns] = X[np.nonzero(sidx == SHUF[int(sidx[i])])[0][0], :ns]
                psh, pz = predict(net, Xsh, ys, ym), predict(net, Xz, ys, ym)
                fd, ag, fdsh, fdz = {}, {}, {}, {}
                for o in test_states:
                    j = np.nonzero((sidx == o) & (D.key == "pi_orig").values)[0][0]
                    xj = torch.tensor(X[j][None], device=dev, requires_grad=True); net(xj).sum().backward(); g = xj.grad[0, tc].cpu().numpy() / xs[tc] * ys
                    pr = np.nonzero((sidx == o) & (D.family == "perturb").values)[0]; nrm, dneg = [], []
                    for i in pr:
                        dv = T[i] - T[j]; r_ = np.linalg.norm(dv); u = dv / (r_ + 1e-9)
                        for XX, store in ((X, fd), (Xsh, fdsh), (Xz, fdz)):
                            Xb = np.stack([XX[j], XX[j]]); Xb[1, tc] += 0.01 * u / xs[tc]; v = predict(net, Xb, ys, 0.0); store[i] = float(v[1] - v[0])
                        ag[i] = float(g @ u); nrm.append(float(r_))
                        Xb = np.stack([X[j], X[j]]); Xb[1, tc] += (-g / (np.linalg.norm(g) + 1e-12)) * r_ / xs[tc]; v = predict(net, Xb, ys, 0.0); dneg.append(float(v[1] - v[0]))
                    grads.append(dict(config=name, fold=Tk, seed=seed, order=int(o), grad_norm=float(np.linalg.norm(g)), pert_norm=nrm, dpred_along_neg_grad=dneg,
                                      true_d=[float(y[i] - y[j]) for i in pr], pred_d=[float(p[i] - p[j]) for i in pr]))
                    Vf, nm = PROBE[o]; Xp = np.repeat(X[j][None], len(Vf), 0); Xp[:, tc] = (Vf - xm[tc]) / xs[tc]; v = predict(net, Xp, ys, ym)
                    probes.append(dict(config=name, fold=Tk, seed=seed, order=int(o), sd_pred_train=sd_pred, **{n_: float(v_ - v[0]) for n_, v_ in zip(nm[1:], v[1:])}))
                    if name.startswith("xattn"):  # cross-attention statistics and per-step readout on the pi0.5 original and the close_at_0 probe
                        net.keep_attn(True); _ = net(torch.tensor(np.stack([X[j], Xp[nm.index("close_at_0")]]).astype(np.float32), device=dev)); rr = net.r.cpu().numpy()
                        for bi, b in enumerate(net.blocks):
                            w = b.attn.cpu().numpy()[0]; Mn = w.shape[-1]; ent = float(np.mean(-(w * np.log(w + 1e-12)).sum(-1)) / np.log(Mn))
                            attn.append(dict(config=name, fold=Tk, seed=seed, order=int(o), block=bi, n_mem=int(Mn), entropy_norm=ent, step_var=float(w.var(0).mean()),
                                             slot_share=float(w[:, :8].sum(-1).mean()), weights_mean=w.mean(0).tolist()))
                        net.keep_attn(False); probes[-1].update(r_orig=rr[0].tolist(), r_close0=rr[1].tolist())
                for i in np.nonzero(te)[0]:
                    rows.append(dict(config=name, fold=Tk, seed=seed, order=int(sidx[i]), key=D.key[i], family=D.family[i], pred=float(p[i]), pred_shuf=float(psh[i]), pred_zero=float(pz[i]),
                                     y_score=float(y[i]), y=int(D.y[i]), close_xy=float(D.close_xy[i]), dd_fd=fd.get(i, np.nan), dd_ag=ag.get(i, np.nan), dd_fd_shuf=fdsh.get(i, np.nan), dd_fd_zero=fdz.get(i, np.nan)))
                rec = dict(config=name, fold=Tk, seed=seed, epoch=int(ep), k=int(k), d=int(X.shape[1]), params=int(sum(q.numel() for q in net.parameters())), sd_pred_train=sd_pred,
                           final_train_loss=float(tlf[-1][1]) if tlf else np.nan)
                if seed == seeds[0] and Tk == folds[0]:
                    xb = torch.tensor(X[:1], device=dev, requires_grad=True); ts = []
                    for _ in range(600):
                        torch.cuda.synchronize(); a = time.perf_counter(); net(xb).sum().backward(); torch.cuda.synchronize(); ts.append(time.perf_counter() - a); xb.grad = None
                    rec["latency_ms"] = float(np.median(ts[100:]) * 1e3)
                meta.append(rec)
                torch.save(dict(state=net.state_dict(), config=name, k=int(k), d=int(X.shape[1]), ym=float(ym), ys=float(ys), prm={kk: torch.tensor(np.asarray(vv)) for kk, vv in prm.items()}),
                           CK / f"{name}_{Tk.replace('/', '_')}_s{seed}.pt")
        print(f"[{Tk}] {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(OUT / f"predictions_{tag}.csv", index=False); pd.DataFrame(meta).to_csv(OUT / f"meta_{tag}.csv", index=False)
    for nm_, obj in (("curves", curves), ("grads", grads), ("probes", probes), ("attn", attn)): json.dump(obj, open(OUT / f"{nm_}_{tag}.json", "w"))
    print("done", time.time() - t0)

if __name__ == "__main__":
    main()
