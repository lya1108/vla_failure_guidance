"""Exp 4 follow-up evaluation (exploratory; frozen plan in PLAN.md of this directory). Derived from ../eval_exp4.py (same metrics and statistics).
Families: G1 = gated_ps vs gated, gated_ps vs mlp_prop_spatial (m=2); G2 = gated_ps vs gated_ps_sh, gated_ps vs gated_pm (m=2); Holm within metric per family.
Optional 2nd arg 'excl_t2': sensitivity analysis without libero_10/t2 states."""
import sys, json
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from pathlib import Path
FG_ROOT = Path(__file__).resolve().parents[2]  # 저장소의 failure_guidance/ (데이터·결과 폴더도 여기 아래에 둔다)
HERE = Path(__file__).resolve().parent; SR = FG_ROOT; tag = sys.argv[1] if len(sys.argv) > 1 else "main"; rng = np.random.default_rng(0)
E4 = HERE.parent; F = HERE / "results"
def _ld(d, t, cfgs):
    p = pd.read_csv(d / f"predictions_{t}.csv"); m = pd.read_csv(d / f"meta_{t}.csv"); pr = pd.DataFrame(json.load(open(d / f"probes_{t}.json"))); g = pd.DataFrame(json.load(open(d / f"grads_{t}.json"))); cu = json.load(open(d / f"curves_{t}.json"))
    f = lambda x: x[x.config.isin(cfgs)]; return f(p), f(m), f(pr), f(g), [c for c in cu if c["config"] in cfgs]
FT = "smoke" if tag == "smoke" else "main"
parts = [_ld(E4 / "results", "main", ["base", "gated"]), _ld(E4 / "results", "exp1c", ["mlp_prop_spatial"]), _ld(F, FT, ["gated_ps", "gated_ps_sh", "gated_pm"])]
P, M, PR, G = (pd.concat([p_[i_] for p_ in parts]) for i_ in range(4)); CU = sum([p_[4] for p_ in parts], [])
if tag == "smoke": P = P[(P.fold == P[P.config == "gated_ps"].fold.iloc[0]) & (P.seed == 0)]; PR = PR[PR.order.isin(P.order)]; G = G[G.order.isin(P.order)]
R = F; EXCL = None
if len(sys.argv) > 2 and sys.argv[2] == "excl_t2": EXCL = "libero_10/t2"; tag = tag + "_excl_t2"
if EXCL: keep = P[P.fold != EXCL].order.unique(); P = P[P.order.isin(keep)]; PR = PR[PR.order.isin(keep)]; G = G[G.order.isin(keep)]
PS = pd.read_csv(SR / "analysis_guidance_cases/per_state.csv").set_index("order")
CFG = [c for c in ["base", "gated", "mlp_prop_spatial", "gated_ps", "gated_ps_sh", "gated_pm"] if c in set(P.config)]
NAME = {"base": "Baseline (concat MLP)", "gated": "4-B Gated", "mlp_prop_spatial": "Exp1-C MLP + Proprio + Spatial", "gated_ps": "Gated + Proprio + Spatial", "gated_ps_sh": "Gated + PR/SP shuffled across states", "gated_pm": "Gated, param-matched (base input)"}
LOC = {"orig", "perturb", "grip_shift"}
avg = P.groupby(["config", "order", "key"], as_index=False).agg(task=("fold", "first"), pred=("pred", "mean"), pred_shuf=("pred_shuf", "mean"), pred_zero=("pred_zero", "mean"), y_score=("y_score", "first"),
                                                                y=("y", "first"), close_xy=("close_xy", "first"), family=("family", "first"), dd_fd=("dd_fd", "mean"), dd_ag=("dd_ag", "mean"),
                                                                dd_fd_shuf=("dd_fd_shuf", "mean"), dd_fd_zero=("dd_fd_zero", "mean"))
def pairacc(v, p, thr):
    m = np.isfinite(v) & np.isfinite(p); v, p = v[m], p[m]; d = v[:, None] - v[None]; e = p[:, None] - p[None]; k = np.triu(np.abs(d) >= thr, 1)
    return float(np.mean(np.where(e[k] == 0, .5, np.sign(e[k]) == np.sign(d[k])))) if k.any() else np.nan
def auc(p, y): s, f = p[y == 1], p[y == 0]; return float(np.mean((s[:, None] < f[None]) + .5 * (s[:, None] == f[None]))) if len(s) and len(f) else np.nan
def sp_(a, b):
    m = np.isfinite(a) & np.isfinite(b); return float(spearmanr(a[m], b[m])[0]) if m.sum() > 2 and np.std(a[m]) > 0 and np.std(b[m]) > 0 else np.nan
def state_metrics(a, pc="pred", dc="dd_fd"):
    out = {}
    for o, x in a.groupby("order"):
        r = {}; loc = x[x.family.isin(LOC)]
        r["rank_loc"] = pairacc(loc.y_score.values, loc[pc].values, 0.01); r["rank_all"] = pairacc(x.y_score.values, x[pc].values, 0.01)
        r["auc_all"] = auc(x[pc].values, x.y.values); r["auc_loc"] = auc(loc[pc].values, loc.y.values)
        r["geo_loc"] = pairacc(loc.close_xy.values, loc[pc].values, 0.01)
        m = np.isfinite(x.y_score.values); r["mse"] = float(np.mean((x[pc].values[m] - x.y_score.values[m]) ** 2)); r["mae"] = float(np.mean(np.abs(x[pc].values[m] - x.y_score.values[m])))
        b = x[x.key == "pi_orig"]
        if len(b):
            b = b.iloc[0]; pp = x[x.family == "perturb"]; dy = pp.y_score.values - b.y_score; ok = np.isfinite(dy) & (np.abs(dy) >= 0.05)
            for c, col in (("gdir_fd", dc), ("gdir_ag", "dd_ag")):
                if col in pp and c == "gdir_ag" and dc != "dd_fd": continue
                dd = pp[col].values; okk = ok & np.isfinite(dd); r[c] = float(np.mean(np.sign(dd[okk]) == np.sign(dy[okk]))) if okk.any() else np.nan
            dg = pp.close_xy.values - b.close_xy; okg = np.isfinite(dg) & (np.abs(dg) >= 0.01) & np.isfinite(pp[dc].values)
            r["gd_geo"] = float(np.mean(np.sign(pp[dc].values[okg]) == np.sign(dg[okg]))) if okg.any() else np.nan
            lo = x[x.family.isin(["perturb", "grip_shift"])]; dp = lo[pc].values - b[pc]
            r["lc_geo"] = sp_(dp, lo.close_xy.values - b.close_xy); r["lcorr"] = sp_(dp, lo.y_score.values - b.y_score)
        out[o] = r
    return pd.DataFrame(out).T
SM = {c: state_metrics(avg[avg.config == c]) for c in CFG}
SMsh = {c: state_metrics(avg[avg.config == c], "pred_shuf", "dd_fd_shuf") for c in CFG}; SMz = {c: state_metrics(avg[avg.config == c], "pred_zero", "dd_fd_zero") for c in CFG}
# probes (seed-averaged per state; normalized by each model's training-prediction SD)
pc = [c for c in PR if c.startswith(("close_at", "never", "pos_"))]
for c in pc: PR[c + "_n"] = PR[c] / PR.sd_pred_train
PA = PR.groupby(["config", "order"], as_index=False)[[c + "_n" for c in pc] + pc].mean()
PA["fit"] = PA.order.map(lambda o: "good" if PS.loc[o, "base_close_off_xy"] < 0.03 else ("bad" if PS.loc[o, "base_close_off_xy"] > 0.08 else "mid"))
PA["early_n"] = PA[["close_at_0_n", "close_at_5_n", "close_at_10_n"]].mean(1); PA["tw_minus_aw_n"] = PA["pos_toward_0.25_n"] - PA["pos_away_0.25_n"]; PA["tw_lt_aw"] = (PA["pos_toward_0.25"] < PA["pos_away_0.25"]).astype(float)
for c in CFG:
    x = PA[PA.config == c].set_index("order"); SM[c]["early_n"] = x.early_n; SM[c]["early_dec_bad"] = (x.early_n < 0).astype(float)[x.fit == "bad"]
    SM[c]["early_dec_good"] = (x.early_n < 0).astype(float)[x.fit == "good"]; SM[c]["tw_lt_aw"] = x.tw_lt_aw; SM[c]["tw_minus_aw_n"] = x.tw_minus_aw_n
PRIMARY = ["rank_loc", "gdir_fd", "gdir_ag", "lc_geo", "early_dec_bad", "early_n", "tw_lt_aw"]
BETTER = {"early_dec_bad": -1, "early_n": +1, "mse": -1, "mae": -1}  # direction of improvement (others: higher is better; early_n: less negative = weaker shortcut)
SECOND = ["rank_all", "lcorr", "auc_all", "auc_loc", "geo_loc", "gd_geo", "mse", "mae", "tw_minus_aw_n", "early_dec_good"]
FAM = {"G1": [("gated_ps", "gated"), ("gated_ps", "mlp_prop_spatial")], "G2": [("gated_ps", "gated_ps_sh"), ("gated_ps", "gated_pm")],
       "desc": [("gated_ps", "base"), ("gated_pm", "gated"), ("gated_ps_sh", "gated")]}
FAM = {f: [(a, b) for a, b in v if a in CFG and b in CFG] for f, v in FAM.items()}
def boot(v): v = np.asarray(v, float); v = v[np.isfinite(v)]; b = rng.choice(v, (5000, len(v))).mean(1) if len(v) else np.array([np.nan]); return (v.mean() if len(v) else np.nan), np.percentile(b, 2.5), np.percentile(b, 97.5), len(v)
def flip(v, n=20000): v = np.asarray(v, float); v = v[np.isfinite(v)]; s = rng.choice([-1, 1], (n, len(v))) if len(v) else None; return (np.sum(np.abs((s * v).mean(1)) >= abs(v.mean())) + 1) / (n + 1) if len(v) else np.nan
def holm(ps):
    o = np.argsort(ps); out = np.empty(len(ps)); mx = 0
    for i, j in enumerate(o): mx = max(mx, min(1, (len(ps) - i) * ps[j])); out[j] = mx
    return out
# level table
lev = []
for c in CFG:
    r = dict(config=c, name=NAME[c])
    for k in PRIMARY + SECOND:
        if k in SM[c]: m_, lo, hi, n = boot(SM[c][k]); r[k], r[k + "_lo"], r[k + "_hi"], r[k + "_n"] = m_, lo, hi, n
    mm = M[M.config == c]; r.update(params_med=int(mm.params.median()), params_min=int(mm.params.min()), params_max=int(mm.params.max()), latency_ms=float(mm.latency_ms.dropna().iloc[0]),
                                   epoch_med=float(mm.epoch.median()), epoch_at_20=float((mm.epoch == 20).mean()), epoch_at_300=float((mm.epoch == 300).mean()), final_train_loss=float(mm.final_train_loss.median()))
    g = G[G.config == c]; r["grad_norm_med"] = float(g.grad_norm.median())
    ex = []
    for _, gg in g.iterrows():
        td = np.array(gg.true_d); dn = np.array(gg.dpred_along_neg_grad)
        if len(td) and np.nanmax(-td) > 0.05: ex.append(np.max(-dn) / np.nanmax(-td))
    r["excess_drop_med"] = float(np.median(ex)) if ex else np.nan
    lev.append(r)
LEV = pd.DataFrame(lev); LEV.to_csv(R / f"summary_{tag}.csv", index=False)
# comparisons
cmp_rows = []
for fam, pairs in FAM.items():
    for k in PRIMARY + SECOND:
        ps_, recs = [], []
        for a, b in pairs:
            if a not in SM or b not in SM or k not in SM[a] or k not in SM[b]: continue
            dv = (SM[a][k] - SM[b][k]).dropna(); m_, lo, hi, n = boot(dv); p = flip(dv); recs.append(dict(family=fam, metric=k, primary=k in PRIMARY, a=a, b=b, delta=m_, lo=lo, hi=hi, n=n, p=p)); ps_.append(p)
        if recs and fam in ("G1", "G2") and k in PRIMARY:
            for r_, h_ in zip(recs, holm(np.array(ps_))): r_["holm"] = h_
        cmp_rows += recs
CMP = pd.DataFrame(cmp_rows); CMP.to_csv(R / f"stats_{tag}.csv", index=False)
# per task (G1, G2 comparisons, primary metrics)
st_task = avg.groupby("order").task.first(); pt = []
for fam in ("G1", "G2"):
    for a, b in FAM[fam]:
        for k in PRIMARY:
            dv = (SM[a][k] - SM[b][k]).dropna(); t_ = st_task.reindex(dv.index)
            for tk, g_ in dv.groupby(t_): pt.append(dict(family=fam, a=a, b=b, metric=k, task=tk, n_states=len(g_), delta=float(g_.mean())))
            loo = [dv[t_ != tk].mean() for tk in sorted(t_.unique())]; pt.append(dict(family=fam, a=a, b=b, metric=k, task="LOO_min", n_states=len(dv), delta=float(np.min(loo))))
            pt.append(dict(family=fam, a=a, b=b, metric=k, task="LOO_max", n_states=len(dv), delta=float(np.max(loo))))
PT = pd.DataFrame(pt); PT.to_csv(R / f"per_task_{tag}.csv", index=False)
# state-dependence sensitivity (OOD inputs)
sens = []
for c in CFG:
    x = avg[avg.config == c]; between = x.groupby("order").pred.mean().std()
    sens.append(dict(config=c, between_state_sd=between, shuf_absdiff_rel=float(np.mean(np.abs(x.pred_shuf - x.pred)) / between), zero_absdiff_rel=float(np.mean(np.abs(x.pred_zero - x.pred)) / between),
                     rank_loc=SM[c].rank_loc.mean(), rank_loc_shuf=SMsh[c].rank_loc.mean(), rank_loc_zero=SMz[c].rank_loc.mean(),
                     gdir_fd=SM[c].gdir_fd.mean(), gdir_fd_shuf=SMsh[c].gdir_fd.mean(), gdir_fd_zero=SMz[c].gdir_fd.mean(),
                     within_state_sd=x.groupby("order").pred.std().mean(), within_state_sd_shuf=x.groupby("order").pred_shuf.std().mean()))
SENS = pd.DataFrame(sens); SENS.to_csv(R / f"state_sensitivity_{tag}.csv", index=False)
# ---------------- print
pd.set_option("display.width", 250)
print("== level (state mean [95% CI])")
for k in PRIMARY + ["rank_all", "auc_all", "auc_loc", "mse", "lcorr", "geo_loc", "gd_geo", "early_dec_good", "tw_minus_aw_n"]:
    print(f"  {k:14s} " + " | ".join(f"{c}: {LEV.set_index('config').loc[c, k]:.3f}" for c in CFG))
print(LEV[["config", "params_min", "params_max", "latency_ms", "epoch_med", "epoch_at_20", "epoch_at_300", "final_train_loss", "grad_norm_med", "excess_drop_med"]].to_string(index=False))
print("\n== comparisons (primary)"); print(CMP[CMP.primary].round(4).to_string(index=False))
print("\n== comparisons (secondary, uncorrected)"); print(CMP[~CMP.primary & CMP.family.isin(["G1", "G2"])][["family", "metric", "a", "b", "delta", "lo", "hi", "p"]].round(4).to_string(index=False))
print("\n== state sensitivity (OOD)"); print(SENS.round(3).to_string(index=False))
# ---------------- figures
COL = {"gated_ps": "#eb6834", "gated_ps_sh": "#f2a07e", "gated_pm": "#6250d6", "mlp_prop_spatial": "#008300", "base": "#6f6e69", "two_stream": "#2a78d6", "gated": "#1baf7a", "xattn_slots": "#eb6834", "xattn_spatial": "#e34948", "mlp_spatial": "#9a9893", "tf": "#6250d6"}
fig, ax = plt.subplots(1, 7, figsize=(20, 3.8))
for a_, k in zip(ax, PRIMARY):
    L = LEV.set_index("config"); y_ = [L.loc[c, k] for c in CFG]; e = [[L.loc[c, k] - L.loc[c, k + "_lo"] for c in CFG], [L.loc[c, k + "_hi"] - L.loc[c, k] for c in CFG]]
    a_.bar(range(len(CFG)), y_, yerr=e, color=[COL[c] for c in CFG], capsize=2, edgecolor="white"); a_.set_xticks(range(len(CFG)), [c.replace("_", "\n") for c in CFG], fontsize=7); a_.set_title(k, fontsize=10)
    a_.axhline(L.loc["base", k], color="k", lw=0.6, ls="--")
fig.suptitle("Exp 4 primary metrics (state mean, 95% CI; dashed = Baseline)", x=0.01, ha="left"); fig.tight_layout(); fig.savefig(R / f"fig_primary_{tag}.png", dpi=120); plt.close(fig)
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
xs_ = [0, 5, 10, 20, 30, 50]
for c in CFG:
    x = PA[PA.config == c]; ax[0].plot(xs_, [x[f"close_at_{s}_n"].mean() for s in (0, 5, 10, 20, 30)] + [x["never_close_n"].mean()], marker="o", color=COL[c], label=c)
ax[0].set_xticks(xs_, ["0", "5", "10", "20", "30", "never"]); ax[0].axhline(0, color="k", lw=0.6); ax[0].set_xlabel("gripper close start (step)"); ax[0].set_ylabel("Δpred / train pred SD"); ax[0].legend(fontsize=7); ax[0].set_title("shortcut probe")
S_ = SENS.set_index("config")
for i, c in enumerate(CFG):
    ax[1].bar(i - 0.2, S_.loc[c, "shuf_absdiff_rel"], 0.4, color=COL[c]); ax[1].bar(i + 0.2, S_.loc[c, "zero_absdiff_rel"], 0.4, color=COL[c], alpha=0.45)
    ax[2].plot([0, 1, 2], [S_.loc[c, "rank_loc"], S_.loc[c, "rank_loc_shuf"], S_.loc[c, "rank_loc_zero"]], marker="o", color=COL[c], label=c)
ax[1].set_xticks(range(len(CFG)), [c.replace("_", "\n") for c in CFG], fontsize=7); ax[1].set_title("|Δpred| when state shuffled (solid) / zeroed (light), ÷ between-state SD\n(OOD sensitivity)")
ax[2].set_xticks([0, 1, 2], ["original", "shuffled", "zeroed"]); ax[2].set_title("rank_loc under state perturbation (OOD)"); ax[2].legend(fontsize=7)
fig.tight_layout(); fig.savefig(R / f"fig_probe_state_{tag}.png", dpi=120); plt.close(fig)
f1 = PT[(PT.family.isin(["G1", "G2"])) & ~PT.task.str.startswith("LOO")]
if len(f1):
    piv = f1[f1.metric.isin(["rank_loc", "gdir_ag", "early_dec_bad"])].pivot_table(index="task", columns=["metric", "a", "b"], values="delta")
    fig, ax = plt.subplots(figsize=(max(8, 0.9 * piv.shape[1]), 6)); v = np.nanmax(np.abs(piv.values)); im = ax.imshow(piv.values, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
    ax.set_yticks(range(len(piv)), piv.index, fontsize=7); ax.set_xticks(range(piv.shape[1]), [f"{m}\n{a} vs {b}" for m, a, b in piv.columns], rotation=90, fontsize=6); plt.colorbar(im)
    ax.set_title("per-task Δ (state mean within task); early_dec_bad: negative = better"); fig.tight_layout(); fig.savefig(R / f"fig_per_task_{tag}.png", dpi=120); plt.close(fig)
CUv = pd.DataFrame([dict(config=c["config"], epoch=c["epoch"]) for c in CU])
fig, ax = plt.subplots(figsize=(8, 3.5)); ax.boxplot([CUv[CUv.config == c].epoch for c in CFG], tick_labels=[c.replace("_", "\n") for c in CFG]); ax.set_ylabel("selected epoch"); fig.tight_layout(); fig.savefig(R / f"fig_epochs_{tag}.png", dpi=120); plt.close(fig)
print("figs saved")
