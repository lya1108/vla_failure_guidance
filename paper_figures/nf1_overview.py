"""Figure 1: one real hard state (o177, libero_goal/t2 "put the wine bottle on top of the cabinet"), same initial state and noise seeds.
Frames: agentview frames from safe_repro/fullep_eval/out/full/o177_libero_goal_t2_i5.mp4 (8-condition grid, 128x128 per panel; frame index = steps after branch).
Trajectories, first-close index, per-call predicted risk (s0 = unguided chunk, s1 = executed chunk): safe_repro/fullep_eval/out/full/o177.npz.
Outcomes: safe_repro/fullep_eval/out/full/analysis/rollouts.csv."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt, imageio.v2 as io
from matplotlib.patches import FancyArrowPatch, Rectangle
import style as S
S.apply()
O = 177; z = np.load(S.FE / f"o{O:03d}.npz"); t0 = int(z["t0"]); R = pd.read_csv(S.FE / "analysis/rollouts.csv"); R = R[R.order == O].set_index("cond")
vid = sorted(S.FE.glob(f"o{O:03d}_*.mp4"))[0]; FR = [f for f in io.get_reader(vid)]
GRID = ["base", "A_full", "A_pos", "RA_pos", "A_pos+rot", "RA_pos+rot", "B_pos", "RB_pos"]
def crop(c, s): i = GRID.index(c); r, k = divmod(i, 4); f = FR[min(s, len(FR) - 1)]; return f[26 + r * 168 + 40: 26 + r * 168 + 168, k * 128:(k + 1) * 128]
CONDS = [("base", "π0.5", S.COND["base"][1]), ("B_pos", "Ours", S.COND["B_pos"][1])]; STEPS = [0, 20, 40, 60]
anc = {c: int(R.loc[c].anchor) for c, _, _ in CONDS}
fig = plt.figure(figsize=(S.TEXTW, 1.9)); G = fig.add_gridspec(1, 3, width_ratios=[2.3, 1.0, 0.9], wspace=0.36)
gf = G[0].subgridspec(2, 4, wspace=0.03, hspace=0.06)
for r, (c, nm, col) in enumerate(CONDS):
    for j, s in enumerate(STEPS):
        ax = fig.add_subplot(gf[r, j]); ax.imshow(crop(c, s)); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_visible(True); sp.set_color(col); sp.set_linewidth(1.2)
        ax.text(0.03, 0.97, f"t+{s}", transform=ax.transAxes, fontsize=5.6, color="white", va="top", ha="left", bbox=dict(boxstyle="round,pad=0.15", fc="#000000aa", ec="none"))
        if j == len(STEPS) - 1:
            res = R.loc[c]; sub = "task failed" if not res.success else f"task done (t+{int(res.n_steps)})"
            ax.text(0.5, 0.03, sub, transform=ax.transAxes, fontsize=5.2, color="white", va="bottom", ha="center", bbox=dict(boxstyle="round,pad=0.15", fc=col, ec="none"))
        if s >= anc[c] and (j == 0 or STEPS[j - 1] < anc[c]):
            ax.text(0.97, 0.97, "first close" , transform=ax.transAxes, fontsize=5.2, color="white", va="top", ha="right", bbox=dict(boxstyle="round,pad=0.15", fc=col, ec="none"))
        if j == 0:
            ax.set_ylabel(nm, fontsize=7, color=col, fontweight="bold", labelpad=2)
            if r == 0: S.panel(ax, "a", x=-0.16, y=1.04)
ax0 = fig.axes[0]; ax0.text(0.0, 1.06, "“put the wine bottle on top of the cabinet”", transform=ax0.transAxes, fontsize=6.4, color=S.INK, va="bottom")
# (b) top-view end-effector path
ax = fig.add_subplot(G[1]); S.panel(ax, "b", x=-0.3, y=1.02); H = 100
for c, nm, col in CONDS:
    e = z[f"{c}|eef"][:H] * 100; ct = z[f"{c}|call_t"] - t0; gd = z[f"{c}|guided"]; gend = int(ct[gd].max() + 10) if gd.any() else 0
    ax.plot(e[:, 0], e[:, 1], color=col, lw=1.0, alpha=0.9, zorder=2, label=nm)
    if gend: ax.plot(e[:gend + 1, 0], e[:gend + 1, 1], color=col, lw=2.6, alpha=0.35, solid_capstyle="round", zorder=1)
    a = anc[c] + 1; ax.plot(e[a, 0], e[a, 1], marker="X", ms=5, color=col, mec="white", mew=0.5, zorder=4)
ax.plot(*(z["base|eef"][0, :2] * 100), "o", ms=4, color=S.INK, zorder=4); ax.annotate("start", z["base|eef"][0, :2] * 100, xytext=(5, 2), textcoords="offset points", fontsize=5.6, color=S.INK)
tgt = str(z["goal"][0]).split()[1]; allobj = [str(v) for v in z["allobj"]]; ob = z["base|allobj"][0, allobj.index(tgt), :2] * 100
ax.plot(*ob, marker="*", ms=8, color=S.INK, mec="white", mew=0.4, zorder=5); ax.annotate("target\n(bottle)", ob, xytext=(-2, 5), textcoords="offset points", fontsize=5.6, color=S.INK, ha="center", va="bottom")
ax.set_aspect("equal", adjustable="datalim"); ax.set_xlabel("x (cm)"); ax.set_ylabel("y (cm)", labelpad=1); ax.set_title("End-effector path (top view)", fontsize=6.8, pad=4)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], color=S.COND["base"][1], lw=1, label="π0.5"), Line2D([], [], color=S.COND["B_pos"][1], lw=1, label="Ours"), Line2D([], [], color=S.MUTED, lw=2.6, alpha=0.5, label="guidance active"),
          Line2D([], [], marker="X", ls="", color=S.INK2, ms=4, label="first close")], loc="lower left", fontsize=5.4, handlelength=1.4, borderaxespad=0.1)
# (c) predicted future risk of the planned chunk before execution, per guided call of Ours
ax = fig.add_subplot(G[2]); S.panel(ax, "c", x=-0.36, y=1.02); sc = z["B_pos|score"]; gd = z["B_pos|guided"]; ct = z["B_pos|call_t"] - t0; idx = np.nonzero(gd)[0]
w = 0.36
for i, k in enumerate(idx):
    ax.bar(i - w / 2, sc[k, 0], w, color=S.light(S.COND["base"][1], 0.35), edgecolor="white", lw=0.5, label="π0.5 chunk (unguided)" if i == 0 else None)
    ax.bar(i + w / 2, sc[k, 1], w, color=S.COND["B_pos"][1], edgecolor="white", lw=0.5, label="guided chunk (executed)" if i == 0 else None)
ax.axhline(0, color=S.INK2, lw=0.5); ax.set_xticks(range(len(idx))); ax.set_xticklabels([f"t+{int(ct[k])}" for k in idx]); ax.set_xlabel("Policy call")
ax.set_ylabel("Predicted future risk (lower = safer)", labelpad=1); ax.set_title("Risk of planned chunk", fontsize=6.8, pad=4); ax.set_ylim(-7.5, 3.2); ax.legend(loc="upper right", fontsize=5.4, handlelength=1.2, borderaxespad=0.1)
ax.yaxis.grid(True, color=S.GRID, lw=0.5); ax.set_axisbelow(True)
S.save(fig, "nf1_overview")
print("anchors", anc, "guided calls", [(int(ct[k]), sc[k].round(2).tolist()) for k in idx]); print(R.loc[["base", "B_pos"], ["first", "first_attempt", "success", "n_steps", "anchor"]])
