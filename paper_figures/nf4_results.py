"""Figure 4: full-episode evaluation (119 hard states x 8 conditions, one rollout each).
Data: safe_repro/fullep_eval/out/full/analysis/rollouts_with_target.csv (per-rollout outcomes),
      safe_repro/fullep_eval/out/full/analysis_report.txt (paired McNemar tests, Holm within metric over the 3 guided-vs-Random pairs)."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.stats import beta
import style as S
S.apply()
R = pd.read_csv(S.FE / "analysis/rollouts_with_target.csv"); N = R.order.nunique(); assert N == 119 and len(R) == 952
ORDER = ["base", "A_full", "A_pos", "RA_pos", "A_pos+rot", "RA_pos+rot", "B_pos", "RB_pos"]
def colour(c): return S.COND[S.RANDOM_OF.get(c, c)][1]
def label(c): return S.COND[c][0] if c in S.COND else S.COND[S.RANDOM_OF[c]][0] + " Random"
def cp_ci(k, n):  # Clopper-Pearson 95%
    return (beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0), (beta.ppf(0.975, k + 1, n - k) if k < n else 1.0)
METRICS = [("fg_target", "First target grasp"), ("fa_target", "First-attempt success"), ("success", "Final task success")]
# paired tests copied from analysis_report.txt (guided vs its Random; Holm within metric)
# B_pos first_attempt: report prints Holm 0.000 (<0.001)
HOLM = {"first_attempt": {"A_pos": 0.022, "A_pos+rot": 0.001, "B_pos": 0.0}, "success": {"A_pos": 0.058, "A_pos+rot": 0.064, "B_pos": 0.003}}
fig = plt.figure(figsize=(S.TEXTW, 2.35)); gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.25], wspace=0.42)
xpos = np.array([0, 1.25, 2.25, 3.05, 4.05, 4.85, 5.85, 6.65])
for j, (col, title) in enumerate(METRICS):
    ax = fig.add_subplot(gs[j]); S.panel(ax, "abc"[j], x=-0.16, y=1.0)
    for x, c in zip(xpos, ORDER):
        k = int(R[R.cond == c][col].sum()); lo, hi = cp_ci(k, N); rnd = c in S.RANDOM_OF; cc = colour(c)
        ax.bar(x, 100 * k / N, width=0.72, color=S.light(cc, 0.62) if rnd else cc, edgecolor=cc if rnd else "white", linewidth=0.6, hatch="//////" if rnd else None, zorder=2)
        ax.errorbar(x, 100 * k / N, yerr=[[100 * (k / N - lo)], [100 * (hi - k / N)]], color=S.INK2, lw=0.6, capsize=1.2, zorder=3)
        ax.text(x, 100 * hi + 1.2, str(k), ha="center", va="bottom", fontsize=5.6, color=S.INK2)
    key = {"fa_target": "first_attempt", "success": "success"}.get(col)
    if key:
        for g in ("A_pos", "A_pos+rot", "B_pos"):
            i = ORDER.index(g); top = max(cp_ci(int(R[R.cond == c][col].sum()), N)[1] for c in (g, ORDER[i + 1])) * 100 + 7
            p = HOLM[key][g]; s = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
            ax.plot([xpos[i], xpos[i], xpos[i + 1], xpos[i + 1]], [top - 1.2, top, top, top - 1.2], color=S.INK2, lw=0.5); ax.text((xpos[i] + xpos[i + 1]) / 2, top + 0.6, s, ha="center", va="bottom", fontsize=5.8, color=S.INK2)
    ax.set_xticks(xpos); ax.set_xticklabels([]); ax.tick_params(axis="x", length=0); ax.set_ylim(0, 58); ax.set_ylabel("% of 119 states" if j == 0 else ""); ax.set_title(title, fontsize=7, pad=4)
    ax.yaxis.grid(True, color=S.GRID, lw=0.5, zorder=0); ax.set_axisbelow(True)
# d: cumulative task success vs steps after the branch point
ax = fig.add_subplot(gs[3]); S.panel(ax, "d", x=-0.2, y=1.0); T = np.arange(0, 501)
for c in ORDER:
    x = R[R.cond == c]; st = np.sort(x[x.success].n_steps.values); cum = np.searchsorted(st, T, side="right") / N * 100; rnd = c in S.RANDOM_OF
    ax.step(T, cum, where="post", color=S.light(colour(c), 0.35) if rnd else colour(c), lw=0.9 if rnd else 1.3, ls=(0, (2.2, 1.2)) if rnd else "-", zorder=3 if not rnd else 2)
ax.set_xlim(0, 500); ax.set_ylim(0, 40); ax.set_xlabel("Steps after branch point"); ax.set_ylabel("Cumulative success (%)"); ax.set_title("Task success over time", fontsize=7, pad=4)
ax.yaxis.grid(True, color=S.GRID, lw=0.5); ax.set_axisbelow(True)
med = {c: R[(R.cond == c) & R.success].n_steps.median() for c in ORDER}
# legend (shared)
h = [Patch(facecolor=S.COND["base"][1], label=S.COND["base"][0])] + [Patch(facecolor=S.COND[g][1], label=S.COND[g][0]) for g in ("A_full", "A_pos", "A_pos+rot", "B_pos")] + [Patch(facecolor="#e9e8e4", edgecolor=S.INK2, hatch="//////", lw=0.6, label="matched Random control (same subspace & step size)")]
fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.2), columnspacing=1.2, handlelength=1.6, fontsize=6.3)
S.save(fig, "nf4_results")
print("counts:", {c: [int(R[R.cond == c][m].sum()) for m, _ in METRICS] for c in ORDER}); print("median steps to success:", med)
