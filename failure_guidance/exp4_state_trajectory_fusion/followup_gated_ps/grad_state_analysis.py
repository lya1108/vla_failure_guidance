"""PLAN.md section 5: does the model use the state? Gradient vectors at the pi0.5 original under state-input changes (evaluation only, OOD inputs).
Configs and checkpoints: base, gated (../ckpt/main), mlp_prop_spatial (../ckpt/exp1c), gated_ps, gated_ps_sh, gated_pm (ckpt/<tag>).
Inputs are rebuilt from the stored preprocessing parameters; rebuilt predictions are asserted equal to the stored predictions.
Per (config, fold, seed, test state): g = d pred / d a (env units, 350) and its position part (x,y,z of 50 steps) under
  orig | full_shuf (state columns of the Exp4 fixed other-task state) | full_zero (standardized 0 = training mean) | add_shuf / add_zero (PR+SP columns only)
  and the between-state reference (state columns of every other state, same action). Recorded: cos (full, pos), norm ratio, pred change, gdir (autograd) agreement."""
import json, sys, time
import numpy as np, pandas as pd, torch
from pathlib import Path
FG_ROOT = Path(__file__).resolve().parents[2]  # 저장소의 failure_guidance/ (데이터·결과 폴더도 여기 아래에 둔다)
HERE = Path(__file__).resolve().parent; E4 = HERE.parent; sys.path.insert(0, str(E4)); SR = FG_ROOT; dev = "cuda"
from models import ConcatMLP, GatedFusion
tag = sys.argv[1] if len(sys.argv) > 1 else "main"; smoke = tag == "smoke"
CFG = {"base": (E4 / "ckpt/main", E4 / "results/predictions_main.csv", False), "gated": (E4 / "ckpt/main", E4 / "results/predictions_main.csv", False),
       "mlp_prop_spatial": (E4 / "ckpt/exp1c", E4 / "results/predictions_exp1c.csv", True),
       "gated_ps": (HERE / f"ckpt/{tag}", HERE / f"results/predictions_{tag}.csv", True), "gated_ps_sh": (HERE / f"ckpt/{tag}", HERE / f"results/predictions_{tag}.csv", True),
       "gated_pm": (HERE / f"ckpt/{tag}", HERE / f"results/predictions_{tag}.csv", False)}
def hs_(h, x): return ((x - h["mu"]) / h["sd"]).astype(np.float32) @ h["W"].astype(np.float32) + np.float32(h["b"])
D_ = SR / "results_cf_full/full"; R = pd.DataFrame([json.loads(l) for l in (D_ / "results.jsonl").read_text().splitlines()]); rows, T, LAT = [], [], []
for _, r in R.iterrows():
    z = np.load(D_ / f"o{r.order:03d}_{r.alpha}.npz"); seq = z["seq"]; seq = seq[:50] if len(seq) >= 50 else np.concatenate([seq, np.repeat(seq[-1:], 50 - len(seq), 0)])
    rows.append(dict(order=r.order, task=r.task, key=r.alpha, family=r.family)); T.append(seq.reshape(-1)); LAT.append(z["lat"])
D = pd.DataFrame(rows); T = np.array(T, np.float32); sidx = D.order.values; tasks = sorted(D.task.unique()); H = np.load(SR / "results_tc/ours_loto_heads.npz", allow_pickle=True)["heads"].item()
CN = np.load(SR / "exp1_condition/conditions.npz"); orders = list(CN["orders"]); si = np.array([orders.index(o) for o in sidx]); PRs = CN["PR"].astype(np.float32)
P6s = np.stack([np.load(SR / f"results_tc_prefix/full/o{o:03d}.npz")["agg6144"] for o in orders]).astype(np.float32)
TOK = np.stack([np.load(SR / f"results_tc_prefix/full/o{o:03d}.npz")["pre_img"] for o in orders]).astype(np.float32)
state_task = {o: D.task[sidx == o].iloc[0] for o in orders}; rngp = np.random.default_rng(4242); SHUF = {}
for o in orders: SHUF[o] = int(rngp.choice([q for q in orders if state_task[q] != state_task[o]]))  # identical to train_exp4.py
POS = np.zeros((50, 7), bool); POS[:, :3] = True; POS = POS.reshape(-1)
def cos(a, b): return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
out, chk = [], []; t0 = time.time()
folds = tasks[:1] if smoke else tasks; seeds = [0] if smoke else [0, 1, 2]
for name, (ckd, predf, ps_) in CFG.items():
    PRED = pd.read_csv(predf); PRED = PRED[PRED.config == name].set_index(["fold", "seed", "order", "key"]).pred
    for Tk in folds:
        te = (D.task == Tk).values; y = np.array([hs_(H[Tk], L).mean() if len(L) else np.nan for L in LAT]); test_states = sorted(set(sidx[te].tolist()))
        for seed in seeds:
            c = torch.load(ckd / f"{name}_{Tk.replace('/', '_')}_s{seed}.pt", weights_only=False); prm = {k_: v.numpy() for k_, v in c["prm"].items()}; k = c["k"]
            perm = c.get("perm"); perm = np.asarray(perm) if perm is not None else None
            Z = ((P6s - prm["pm"]) / prm["ps"]) @ prm["V"].T; blocks = [Z]
            if ps_:
                TK = TOK[perm] if perm is not None else TOK; PRu = PRs[perm] if perm is not None else PRs
                SPz = (((TK - prm["sp_mi"]) / prm["sp_sd"]) @ prm["sp_V"].T).reshape(len(orders), 2, 8, 8, 8).reshape(len(orders), 2, 4, 2, 4, 2, 8).mean((3, 5)).reshape(len(orders), -1)
                blocks += [PRu, SPz]
            S_ = np.concatenate(blocks, 1).astype(np.float32); ns = S_.shape[1]; X = (np.concatenate([S_[si], T], 1) - prm["xm"]) / prm["xs"]; X = X.astype(np.float32)
            Sst = ((S_ - prm["xm"][:ns]) / prm["xs"][:ns]).astype(np.float32)  # standardized state block per state
            net = (ConcatMLP(k, nsp=271) if name == "mlp_prop_spatial" else ConcatMLP(k) if name == "base" else GatedFusion(k + 271) if name in ("gated_ps", "gated_ps_sh")
                   else GatedFusion(k, hs=c.get("hs", 64))).to(dev); net.load_state_dict(c["state"]); net.eval(); ys, ym = c["ys"], c["ym"]
            xs_t = prm["xs"][ns:]
            ti = np.nonzero(te)[0]
            with torch.no_grad(): pr_ = net(torch.tensor(X[ti], device=dev)).cpu().numpy() * ys + ym
            ref = np.array([PRED.loc[(Tk, seed, int(sidx[i]), D.key[i])] for i in ti]); chk.append(dict(config=name, fold=Tk, seed=seed, maxdiff=float(np.max(np.abs(pr_ - ref)))))
            def grads(Xb):
                xb = torch.tensor(Xb, device=dev, requires_grad=True); p = net(xb); p.sum().backward(); return xb.grad[:, ns:].cpu().numpy() / xs_t * ys, p.detach().cpu().numpy() * ys + ym
            for o in test_states:
                j = np.nonzero((sidx == o) & (D.key == "pi_orig").values)[0][0]; pr = np.nonzero((sidx == o) & (D.family == "perturb").values)[0]
                U = np.stack([(T[i] - T[j]) / (np.linalg.norm(T[i] - T[j]) + 1e-9) for i in pr]); dy = np.array([y[i] - y[j] for i in pr]); big = np.isfinite(dy) & (np.abs(dy) >= 0.05)
                conds = {"orig": X[j].copy()}
                v = X[j].copy(); v[:ns] = Sst[orders.index(SHUF[o])]; conds["full_shuf"] = v
                v = X[j].copy(); v[:ns] = 0; conds["full_zero"] = v
                if ps_:
                    v = X[j].copy(); v[k:ns] = Sst[orders.index(SHUF[o]), k:]; conds["add_shuf"] = v
                    v = X[j].copy(); v[k:ns] = 0; conds["add_zero"] = v
                names = list(conds); G, P = grads(np.stack([conds[n] for n in names]))
                g0 = G[0]; gd = lambda g: float(np.mean(np.sign(U[big] @ g) == np.sign(dy[big]))) if big.any() else np.nan
                rec = dict(config=name, fold=Tk, seed=seed, order=int(o), gnorm=float(np.linalg.norm(g0)), gpos_norm=float(np.linalg.norm(g0[POS])), pred=float(P[0]), gdir_orig=gd(g0), g0=g0.tolist())
                for n, g, p in zip(names[1:], G[1:], P[1:]):
                    rec.update({f"cos_{n}": cos(g, g0), f"cospos_{n}": cos(g[POS], g0[POS]), f"nratio_{n}": float(np.linalg.norm(g) / (np.linalg.norm(g0) + 1e-12)), f"dpred_{n}": float(p - P[0]), f"gdir_{n}": gd(g)})
                Xa = np.repeat(X[j][None], len(orders), 0); Xa[:, :ns] = Sst; Ga, Pa = grads(Xa); oth = np.array([q != o for q in orders])
                ca = np.array([cos(g, g0) for g in Ga[oth]]); cpa = np.array([cos(g[POS], g0[POS]) for g in Ga[oth]])
                rec.update(cos_between_mean=float(ca.mean()), cos_between_p10=float(np.percentile(ca, 10)), cospos_between_mean=float(cpa.mean()), nratio_between_mean=float(np.mean(np.linalg.norm(Ga[oth], axis=1) / (np.linalg.norm(g0) + 1e-12))),
                           gdir_between_mean=float(np.nanmean([gd(g) for g in Ga[oth]])), pred_between_sd=float(Pa.std()))
                out.append(rec)
        print(f"[{name}] {time.time() - t0:.0f}s", flush=True)
CK = pd.DataFrame(chk); print("rebuild max diff by config:", CK.groupby("config").maxdiff.max().to_dict())
O = pd.DataFrame(out)
# seed reference: cos between gradients of different seeds (same config, state)
sr = []
for (c_, o), g_ in O.groupby(["config", "order"]):
    if len(g_) > 1:
        V = [np.array(v) for v in g_.g0]; sr += [dict(config=c_, order=o, cos_seed=cos(V[a], V[b]), cospos_seed=cos(V[a][POS], V[b][POS])) for a in range(len(V)) for b in range(a + 1, len(V))]
pd.DataFrame(sr).to_csv(HERE / f"results/grad_seed_ref_{tag}.csv", index=False)
O.drop(columns=["g0"]).to_csv(HERE / f"results/grad_state_{tag}.csv", index=False); CK.to_csv(HERE / f"results/grad_rebuild_check_{tag}.csv", index=False); print("done", time.time() - t0)
