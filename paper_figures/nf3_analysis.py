"""Figure 3: why first grasps fail and what guidance changes.
(a,b) counterfactual dataset: safe_repro/results_cf_full/full/results.jsonl (3,094 rollouts = 119 states x 26 variants).
      future-risk target = mean over all policy calls of the base failure predictor score h_{-T} (field own_scores);
      closing error = horizontal hand-object offset at the first gripper close (field close_rel).
(c,d) full-episode evaluation: per-step end-effector and target-object positions in safe_repro/fullep_eval/out/full/o###.npz,
      first-close index from analysis/rollouts.csv (anchor); offset uses the same index and target object (first goal predicate) as the stored close_xy column, checked by assert."""
import json, numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.stats import beta
import style as S
S.apply()
def cp(k, n): return (beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0), (beta.ppf(0.975, k + 1, n - k) if k < n else 1.0)
C = pd.DataFrame([json.loads(l) for l in open(S.SR / "results_cf_full/full/results.jsonl")]); assert len(C) == 3094
C["risk"] = C.own_scores.apply(lambda v: float(np.mean(v)) if len(v) else np.nan)
C["cxy"] = C.close_rel.apply(lambda v: float(np.hypot(v[0], v[1])) * 100 if v else np.nan)
fig = plt.figure(figsize=(S.TEXTW, 2.05)); G = fig.add_gridspec(1, 4, width_ratios=[1, 1.05, 1, 1.05], wspace=0.62)
ga = G[0].subgridspec(2, 1, hspace=0.12)
# (a) interpolation alpha: first-grasp rate (top) and future-risk target (bottom), shared x, no dual axis
I = C[C.family == "interp"].copy(); I["a"] = I.alpha.astype(float); al = np.sort(I.a.unique())
ax1 = fig.add_subplot(ga[0]); ax2 = fig.add_subplot(ga[1], sharex=ax1); S.panel(ax1, "a", x=-0.38, y=1.06)
k = np.array([I[I.a == a].grasp.sum() for a in al]); n = np.array([(I.a == a).sum() for a in al]); lo, hi = np.array([cp(kk, nn) for kk, nn in zip(k, n)]).T
ax1.fill_between(al, 100 * lo, 100 * hi, color=S.light("#3d3c39", 0.8), lw=0); ax1.plot(al, 100 * k / n, "o-", color="#3d3c39", ms=2.6, lw=1.1)
ax1.set_ylabel("First grasp (%)"); ax1.set_ylim(0, 105); ax1.tick_params(labelbottom=False); ax1.set_title("Interpolation to scripted grasp", fontsize=7, pad=4)
m = np.array([I[I.a == a].risk.mean() for a in al]); se = np.array([I[I.a == a].risk.std() / np.sqrt((I.a == a).sum()) for a in al])
ax2.fill_between(al, m - 1.96 * se, m + 1.96 * se, color=S.light("#3d3c39", 0.8), lw=0); ax2.plot(al, m, "o-", color="#3d3c39", ms=2.6, lw=1.1)
ax2.set_ylabel("Future risk"); ax2.set_xlabel(r"Interpolation weight $\alpha$"); ax2.set_xticks([0, 0.5, 1])
for a_ in (ax1, ax2): a_.yaxis.grid(True, color=S.GRID, lw=0.5); a_.set_axisbelow(True)
# (b) first-grasp success vs horizontal closing error (all variants that closed)
ax = fig.add_subplot(G[1]); S.panel(ax, "b", x=-0.27, y=1.03)
X = C.dropna(subset=["cxy"]); edges = [0, 1, 2, 3, 4, 6, 8, 12, 40]; mids, rate, l_, h_, ns = [], [], [], [], []
for a_, b_ in zip(edges[:-1], edges[1:]):
    x = X[(X.cxy > a_) & (X.cxy <= b_)]; kk, nn = int(x.grasp.sum()), len(x); lo_, hi_ = cp(kk, nn); mids.append(len(mids)); rate.append(100 * kk / nn); l_.append(100 * lo_); h_.append(100 * hi_); ns.append(nn)
ax.bar(mids, rate, width=0.72, color="#77756f", edgecolor="white", lw=0.6, zorder=2); ax.errorbar(mids, rate, yerr=[np.array(rate) - l_, np.array(h_) - rate], fmt="none", color=S.INK2, lw=0.6, capsize=1.2, zorder=3)
ax.set_xticks(mids); ax.set_xticklabels([f"{a_}–{b_}" if b_ < 40 else f">{a_}" for a_, b_ in zip(edges[:-1], edges[1:])], rotation=60, ha="right", rotation_mode="anchor", fontsize=6)
ax.set_xlabel("Horizontal error at close (cm)"); ax.set_ylabel("First-grasp success (%)"); ax.set_ylim(0, 100); ax.yaxis.grid(True, color=S.GRID, lw=0.5); ax.set_axisbelow(True)
ax.set_title("Grasp vs. closing error", fontsize=7, pad=4); ax.text(0.97, 0.97, f"n = {len(X):,} rollouts", transform=ax.transAxes, ha="right", va="top", fontsize=6, color=S.INK2)
# (c) closing offsets in the full-episode evaluation: unguided vs Random vs Position (Renormalized)
R = pd.read_csv(S.FE / "analysis/rollouts.csv"); off = {}
for c in ("base", "RB_pos", "A_full", "B_pos"):
    pts = []
    for _, r in R[R.cond == c].iterrows():
        if not np.isfinite(r.anchor): continue
        z = np.load(S.FE / f"o{int(r.order):03d}.npz"); a = int(r.anchor) + 1; e = z[f"{c}|eef"]
        tgt = str(z["goal"][0]).split()[1]; allobj = [str(v) for v in z["allobj"]]; o = z[f"{c}|allobj"][:, allobj.index(tgt) if tgt in allobj else 0]  # same target definition as analyze_fullep.py
        if a < len(e): pts.append((e[a] - o[a])[:2] * 100)
    off[c] = np.array(pts)
    chk = R[(R.cond == c) & np.isfinite(R.anchor)].close_xy.dropna().values * 100; assert np.allclose(np.sort(np.hypot(*off[c].T)), np.sort(chk), atol=1e-6), c
lim = 15; th = np.linspace(0, 2 * np.pi, 200)
ax = fig.add_subplot(G[2]); S.panel(ax, "c", x=-0.3, y=1.03)
for rr in (2, 4, 8): ax.plot(rr * np.cos(th), rr * np.sin(th), color=S.INK2 if rr == 2 else S.MUTED, lw=0.6, ls="-" if rr == 2 else ":", zorder=1)
for c in ("base", "B_pos"):
    p = off[c]; ax.scatter(p[:, 0], p[:, 1], s=6, color=S.COND[c][1], edgecolor="white", lw=0.3, zorder=3 if c == "B_pos" else 2, label=("π0.5" if c == "base" else S.COND[c][0]))
ax.plot(0, 0, marker="+", color=S.INK, ms=6, mew=1.0, zorder=4); ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
ax.set_xticks([-10, 0, 10]); ax.set_yticks([-10, 0, 10]); ax.set_xlabel("Δx to target (cm)"); ax.set_ylabel("Δy to target (cm)", labelpad=1)
ax.set_title("Hand offset at first close", fontsize=7, pad=13); ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=2, fontsize=5.6, handletextpad=0.1, columnspacing=0.8, borderaxespad=0.0, markerscale=1.3)
# (d) ECDF of horizontal error at first close, four conditions
ax = fig.add_subplot(G[3]); S.panel(ax, "d", x=-0.27, y=1.03)
for c, ls in (("base", "-"), ("RB_pos", (0, (2.2, 1.2))), ("A_full", "-"), ("B_pos", "-")):
    if c not in off: continue
    d = np.sort(np.hypot(*off[c].T)); col = S.COND[S.RANDOM_OF.get(c, c)][1]; col = S.light(col, 0.35) if c in S.RANDOM_OF else col
    lab = {"base": "π0.5", "RB_pos": "Pos. (R) Random", "A_full": "Full", "B_pos": "Pos. (Renorm.)"}[c]
    ax.step(np.r_[0, d], np.r_[0, np.arange(1, len(d) + 1)] / 119 * 100, where="post", color=col, ls=ls, lw=1.1, label=lab)
ax.axvspan(0, 2, color="#f1f0ec", zorder=0, lw=0); ax.set_xlim(0, 15); ax.set_ylim(0, 100); ax.set_xlabel("Horizontal error at first close (cm)"); ax.set_ylabel("% of 119 states")
ax.set_title("Cumulative closing error", fontsize=7, pad=4); ax.legend(loc="upper left", ncol=2, fontsize=5.5, handlelength=1.3, borderaxespad=0.1, labelspacing=0.25, columnspacing=0.7); ax.yaxis.grid(True, color=S.GRID, lw=0.5); ax.set_axisbelow(True)
S.save(fig, "nf3_analysis")
print({c: (len(v), float(np.median(np.hypot(*v.T))), float((np.hypot(*v.T) <= 2).mean())) for c, v in off.items()})
print("interp grasp", dict(zip(al, (k / n).round(3))), "risk", dict(zip(al, m.round(3))))
print("bins", list(zip(edges[:-1], np.round(rate, 1), ns)))
