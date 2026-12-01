"""Figure 1 (teaser, v2). Same hard state o177 (libero_goal/t2, "put the wine bottle on top of the cabinet") as nf1_overview.py.
Sources (read-only):
  frames  safe_repro/fullep_eval/out/full/o177_libero_goal_t2_i5.mp4  (frame index = steps after branch; 271 frames = steps 0..270)
  data    safe_repro/fullep_eval/out/full/o177.npz: '<cond>|eef', '|allobj' (target = first goal predicate object, as in analyze_fullep.py),
          '|call_t', '|guided', '|base' (unguided chunk), '|used' (executed chunk), '|score' ([f(unguided chunk), f(used chunk)])
  outcome safe_repro/fullep_eval/out/full/analysis/rollouts_with_target.csv
Checked facts (asserted below): unguided and guided chunks of a call share the observation and the noise seed (run_fullep.py l.96-99);
at the first call the unguided chunk equals the chunk executed by the unguided rollout; pi0.5 never grasps and fails within the 270-step budget.
Annotation circles in the start frame mark object locations read off the frame by eye (visual aid only)."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt, imageio.v2 as io
from matplotlib.patches import FancyArrowPatch, Circle, Rectangle
from matplotlib.lines import Line2D
from PIL import Image
import style as S
S.apply()
O = 177; z = np.load(S.FE / f"o{O:03d}.npz"); t0 = int(z["t0"])
R = pd.read_csv(S.FE / "analysis/rollouts_with_target.csv"); R = R[R.order == O].set_index("cond")
FR = [f for f in io.get_reader(sorted(S.FE.glob(f"o{O:03d}_*.mp4"))[0])]; assert len(FR) == 271
GRID = ["base", "A_full", "A_pos", "RA_pos", "A_pos+rot", "RA_pos+rot", "B_pos", "RB_pos"]
X0, Y0, CW = 40, 8, 88  # crop window in the 128x128 agentview panel (gripper, bottle and cabinet top)
def frame(c, s, zoom=True):
    i = GRID.index(c); r, k = divmod(i, 4); f = FR[s][26 + r * 168 + 40: 26 + r * 168 + 168, k * 128:(k + 1) * 128]
    return np.asarray(Image.fromarray(f[Y0:Y0 + CW, X0:X0 + CW]).resize((352, 352), Image.LANCZOS)) if zoom else f
# ---- checks
assert np.abs(z["base|used"][0] - z["B_pos|base"][0]).max() == 0.0
b, o = R.loc["base"], R.loc["B_pos"]; assert (not b.success) and (not b.fg_target) and int(b.n_steps) == int(b.budget) == 270 and b.n_hold_segments == 0
assert o.success and o.fa_target and int(o.n_steps) == 65
anc = {"base": int(b.anchor), "B_pos": int(o.anchor)}; END = int(o.n_steps)
CB, CO = S.COND["base"][1], S.COND["B_pos"][1]
fig = plt.figure(figsize=(S.TEXTW, 2.25))
G = fig.add_gridspec(1, 3, width_ratios=[2.5, 1.38, 1.55], wspace=0.30)
# ---------------------------------------------------------------- (a) frames
ga = G[0].subgridspec(2, 3, wspace=0.04, hspace=0.06)
sc = 352 / CW
def circ(ax, xy, r, col, lab=None, dx=0, dy=0):
    x, y = (xy[0] - X0) * sc, (xy[1] - Y0) * sc; ax.add_patch(Circle((x, y), r * sc, fill=False, ec=col, lw=1.0, ls=(0, (2.5, 1.2))))
    if lab: ax.text(x + dx * sc, y + dy * sc, lab, fontsize=5.4, color=S.INK, ha="center", va="center", bbox=dict(boxstyle="round,pad=0.12", fc=col, ec="none", alpha=0.92))
cols = [("start", lambda c: 0), ("first close", lambda c: anc[c]), (f"t+{END}", lambda c: END)]
for r, (c, nm, col) in enumerate((("base", "π0.5", CB), ("B_pos", "Ours", CO))):
    for j, (ttl, fs) in enumerate(cols):
        st = fs(c); ax = fig.add_subplot(ga[r, j]); ax.imshow(frame(c, st)); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_color(col); sp.set_linewidth(1.4)
        ax.text(0.03, 0.97, f"t+{st}", transform=ax.transAxes, fontsize=5.8, color="white", va="top", bbox=dict(boxstyle="round,pad=0.15", fc="#000000b0", ec="none"))
        if r == 0: ax.set_title(ttl, fontsize=6.6, pad=3)
        if r == 0 and j == 0:
            S.panel(ax, "a", x=-0.08, y=1.04)
            circ(ax, (70, 62), 8, "#ffd23f", "target", -1, 17); circ(ax, (86, 37), 9, "#ffffff", "gripper", 16, -8); circ(ax, (113, 50), 11, "#7fd1ff", "goal", 0, 21)
        if j == 1: circ(ax, (70, 62), 8, "#ffd23f")
        if j == 0: ax.set_ylabel(nm, fontsize=7.2, fontweight="bold", color=col, labelpad=2)
        if j == 1: ax.text(0.97, 0.03, "empty grasp" if c == "base" else "bottle grasped", transform=ax.transAxes, fontsize=5.6, color="white", ha="right", va="bottom", bbox=dict(boxstyle="round,pad=0.15", fc=col, ec="none"))
        if j == 2: ax.text(0.97, 0.03, "task success" if c == "B_pos" else "not grasped", transform=ax.transAxes, fontsize=5.6, color="white", ha="right", va="bottom", bbox=dict(boxstyle="round,pad=0.15", fc=col, ec="none"))
# ---------------------------------------------------------------- (b) end-effector paths
ax = fig.add_subplot(G[1]); S.panel(ax, "b", x=-0.26, y=1.02)
tgt = str(z["goal"][0]).split()[1]; allobj = [str(v) for v in z["allobj"]]; ti = allobj.index(tgt)
def path_arrows(e, col, every, lw):
    for i in range(every, len(e) - 2, every):
        d = e[i + 2] - e[i]
        if np.linalg.norm(d) > 0.15: ax.add_patch(FancyArrowPatch(tuple(e[i]), tuple(e[i] + d / np.linalg.norm(d) * 0.9), arrowstyle="-|>", mutation_scale=6, lw=0, color=col, zorder=6))
H = 100
eb = z["base|eef"][:H + 1, :2] * 100; ax.plot(eb[:, 0], eb[:, 1], color=CB, lw=1.0, zorder=3); path_arrows(eb, CB, 12, 1.0)
eo = z["B_pos|eef"][:, :2] * 100; ct = z["B_pos|call_t"] - t0; gend = int(ct[z["B_pos|guided"]].max() + 10)
ax.plot(eo[gend:, 0], eo[gend:, 1], color=S.light(CO, 0.35), lw=1.0, zorder=3); ax.plot(eo[:gend + 1, 0], eo[:gend + 1, 1], color=CO, lw=2.4, solid_capstyle="round", zorder=4); path_arrows(eo, CO, 8, 1.0)
ob0 = z["base|allobj"][0, ti, :2] * 100; ax.plot(*eb[0], "o", ms=4, color=S.INK, zorder=7); ax.annotate("start", eb[0], xytext=(4, 3), textcoords="offset points", fontsize=6, color=S.INK)
ax.plot(*ob0, marker="*", ms=9, color="#e8b400", mec=S.INK, mew=0.4, zorder=8); ax.annotate("bottle", ob0, xytext=(8, 4), textcoords="offset points", fontsize=6, color=S.INK, ha="left")
for c, col, off in (("base", CB, (10, -11)), ("B_pos", CO, (2, 12))):
    a = anc[c] + 1; e = z[f"{c}|eef"][a, :2] * 100; obj = z[f"{c}|allobj"][a, ti, :2] * 100; d = np.linalg.norm(e - obj)
    assert abs(d / 100 - R.loc[c].close_xy) < 1e-9
    ax.plot([e[0], obj[0]], [e[1], obj[1]], color=col, lw=0.8, ls=(0, (1.5, 1)), zorder=5); ax.plot(*e, marker="X", ms=6, color=col, mec="white", mew=0.5, zorder=9)
    ax.annotate(f"{d:.1f} cm", (e + obj) / 2, xytext=off, textcoords="offset points", fontsize=6, color=col, ha="center", fontweight="bold")
ax.set_aspect("equal", adjustable="datalim"); ax.set_xlabel("x (cm)"); ax.set_ylabel("y (cm)", labelpad=1); ax.set_title("End-effector path (top view)", fontsize=6.8, pad=4)
ax.legend(handles=[Line2D([], [], color=CB, lw=1, label="π0.5 (first 100 steps)"), Line2D([], [], color=CO, lw=2.4, label="Ours, guidance on"), Line2D([], [], color=S.light(CO, 0.35), lw=1, label="Ours, guidance off"),
                   Line2D([], [], marker="X", ls="", color=S.INK2, ms=4.5, label="first close (→ bottle offset)")], loc="lower left", fontsize=5.6, handlelength=1.5, borderaxespad=0.1, labelspacing=0.25)
# ---------------------------------------------------------------- (c) before execution: risk-guided denoising of the planned chunk
gc = G[2].subgridspec(2, 1, height_ratios=[1.3, 1], hspace=1.05)
ax = fig.add_subplot(gc[0]); S.panel(ax, "c", x=-0.2, y=1.05)
k0 = 0; u0, g0 = z["B_pos|base"][k0][:50], z["B_pos|used"][k0][:50]; s0, s1 = z["B_pos|score"][k0]
cu, cg = np.cumsum(u0[:, :2], 0), np.cumsum(g0[:, :2], 0); cu = np.vstack([[0, 0], cu]); cg = np.vstack([[0, 0], cg])
ax.plot(cu[:, 0], cu[:, 1], color=CB, lw=1.0, ls=(0, (2.4, 1.3)), zorder=3, label=f"unguided plan, $f_\\phi$={s0:+.2f}")
ax.plot(cg[:, 0], cg[:, 1], color=S.light(CO, 0.45), lw=1.0, zorder=3, label=f"guided plan, $f_\\phi$={s1:+.2f}")
ax.plot(cg[:11, 0], cg[:11, 1], color=CO, lw=2.6, solid_capstyle="round", zorder=4, label="executed: first 10 of 50 steps")
for i in (20, 30, 40):
    ax.add_patch(FancyArrowPatch(tuple(cu[i]), tuple(cg[i]), arrowstyle="-|>", mutation_scale=5, lw=0.6, color=S.INK2, connectionstyle="arc3,rad=0.2", zorder=5))
ax.text(0.02, 0.03, "$-\\nabla f_\\phi$ applied in each\nof the 10 denoising steps", transform=ax.transAxes, fontsize=5.6, color=S.INK2, va="bottom", ha="left")
ax.plot(0, 0, "o", ms=3.5, color=S.INK, zorder=6)
ax.set_aspect("equal", adjustable="datalim"); ax.set_xticks([]); ax.set_yticks([]); ax.set_title("Call t+0: plan corrected before execution", fontsize=6.8, pad=4)
ax.set_xlabel("cumulative commanded Δx, Δy (axes as in b)", fontsize=5.4, labelpad=2)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=5.3, handlelength=1.6, borderaxespad=0.0, labelspacing=0.2, ncol=1)
ax = fig.add_subplot(gc[1]); idx = np.nonzero(z["B_pos|guided"])[0]; scs = z["B_pos|score"]; w = 0.36
for i, kk in enumerate(idx):
    ax.bar(i - w / 2, scs[kk, 0], w, color=S.light(CB, 0.35), edgecolor="white", lw=0.5, label="unguided plan" if i == 0 else None)
    ax.bar(i + w / 2, scs[kk, 1], w, color=CO, edgecolor="white", lw=0.5, label="guided plan" if i == 0 else None)
ax.axhline(0, color=S.INK2, lw=0.5); ax.set_xticks(range(len(idx))); ax.set_xticklabels([f"t+{int(ct[kk])}" for kk in idx]); ax.set_xlabel("policy call with guidance", labelpad=1)
ax.set_ylabel("predictor score $f_\\phi$\n(lower = lower risk)", fontsize=5.8, labelpad=1, linespacing=1.1); ax.set_ylim(-7.6, 3.4); ax.tick_params(labelsize=5.8)
ax.legend(loc="upper right", fontsize=5.4, handlelength=1.1, borderaxespad=0.1, ncol=2, columnspacing=0.6); ax.yaxis.grid(True, color=S.GRID, lw=0.5); ax.set_axisbelow(True)
S.save(fig, "nf1_overview_v2")
print("anchors", anc, "guided until step", gend, "close_xy cm", {c: round(R.loc[c].close_xy * 100, 2) for c in anc}, "scores", [(int(ct[kk]), scs[kk].round(2).tolist()) for kk in idx])
