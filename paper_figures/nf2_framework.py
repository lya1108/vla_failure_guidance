"""Figure 2: overall framework. Diagram elements are schematic (boxes, arrows, network icon, Masked/Renormalized vector sketch);
every embedded plot/image is real data:
  (a) state o000 (libero_goal/t2): first frame of fullep_eval/out/full/o000_*.mp4 (π0.5 panel, t+0);
      26 counterfactual action sequences results_cf_full/full/o000_*.npz['seq'] (cumulative commanded Δx,Δy);
      per-call base-predictor scores own_scores in results_cf_full/full/results.jsonl;
      a_{1:50} heatmap = o000 'pi_orig' seq (first 50 steps, padded like tc_train_cf.py).
  (b) state o177 (libero_goal/t2), condition B_pos (Position (Renormalized)), first policy call, from fullep_eval/out/full/o177.npz:
      'B_pos|grad' (gradient g wrt clean estimate, normalized action space, denoising step k), 'B_pos|upd' (applied update),
      'B_pos|base' / 'B_pos|used' (unguided vs executed chunk, env units). Frame: o177 video t+0."""
import json, numpy as np, matplotlib.pyplot as plt, imageio.v2 as io
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Arc
import style as S
S.apply()
W, H = S.TEXTW, 3.55
fig = plt.figure(figsize=(W, H)); A = fig.add_axes([0, 0, 1, 1]); A.set_xlim(0, W); A.set_ylim(0, H); A.axis("off")  # canvas in inches
def ax_in(x, y, w, h): return fig.add_axes([x / W, y / H, w / W, h / H])
def box(x, y, w, h, fc="#f6f5f2", ec="#c9c7c0", lw=0.6, r=0.05, ls="-", z=0):
    A.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))
def arrow(x0, y0, x1, y1, col=S.INK2, lw=0.8, cs="arc3", ms=6, ls="-"):
    A.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=ms, lw=lw, color=col, connectionstyle=cs, linestyle=ls, zorder=5, shrinkA=0, shrinkB=0))
def txt(x, y, s, **k): k.setdefault("fontsize", 6.2); k.setdefault("ha", "center"); k.setdefault("va", "center"); A.text(x, y, s, zorder=6, **k)
def lock(x, y, s=0.07, col=S.INK2):
    A.add_patch(Rectangle((x - s / 2, y - s / 2), s, s * 0.8, fc=col, ec=col, zorder=7)); A.add_patch(Arc((x, y + s * 0.3), s * 0.7, s * 0.9, theta1=0, theta2=180, color=col, lw=0.9, zorder=7))
def frame(path):
    f = io.get_reader(path).get_data(0); return f[26 + 40: 26 + 168, 0:128]
def heat(ax, M, cmap="RdBu_r", vmax=None, rows=("x", "y", "z", "rx", "ry", "rz", "grip"), title=None):
    v = vmax or np.abs(M).max(); ax.imshow(M.T, aspect="auto", cmap=cmap, vmin=-v, vmax=v, interpolation="nearest")
    ax.set_yticks(range(7)); ax.set_yticklabels(rows, fontsize=4.6); ax.set_xticks([0, 49]); ax.set_xticklabels(["1", "50"], fontsize=4.6); ax.tick_params(length=1.5, pad=1)
    for sp in ax.spines.values(): sp.set_visible(True); sp.set_linewidth(0.4); sp.set_color(S.MUTED)
    if title: ax.set_title(title, fontsize=5.8, pad=2)
C_TR, C_TE = "#f7f6f3", "#f3f6fb"
# ---------------------------------------------------------------- (a) training
box(0.02, 1.86, W - 0.04, 1.64, fc=C_TR, ec="#dcdad3"); A.text(0.08, 3.40, "a", fontsize=8.5, fontweight="bold", va="center"); A.text(0.22, 3.40, "Training (offline, in simulation)", fontsize=7, va="center", fontweight="bold")
im = ax_in(0.12, 2.05, 0.95, 0.95); im.imshow(frame(sorted(S.FE.glob("o000_*.mp4"))[0])); im.set_xticks([]); im.set_yticks([]); [sp.set_linewidth(0.4) for sp in im.spines.values()]
txt(0.595, 3.12, "hard state $s_{t_0}$\n(branch point)", fontsize=6)
# candidates
CF = S.SR / "results_cf_full/full"; R = {json.loads(l)["alpha"]: json.loads(l) for l in open(CF / "results.jsonl") if json.loads(l)["order"] == 0}
ax = ax_in(1.42, 2.08, 1.05, 0.95); cmap = plt.get_cmap("Blues")
for k, r in R.items():
    q = np.load(CF / f"o000_{k}.npz")["seq"]; c = np.cumsum(q[:, :2], 0); fam = r["family"]
    st = dict(orig=dict(color=S.INK, lw=1.2, zorder=5), interp=dict(color=cmap(0.3 + 0.65 * float(k if fam == "interp" else 0)), lw=0.7), alt_path=dict(color="#6250d6", lw=0.7, ls="--"),
              perturb=dict(color="#9a9893", lw=0.5), grip_shift=dict(color=S.INK, lw=0.6, ls=":"))[fam]
    ax.plot(c[:, 0], c[:, 1], **st)
ax.set_xticks([]); ax.set_yticks([]); ax.set_title("26 counterfactual action sequences", fontsize=6, pad=2); ax.set_xlabel("cumulative commanded Δx, Δy", fontsize=5.2, labelpad=1)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], color=S.INK, lw=1.2, label="π0.5"), Line2D([], [], color=cmap(0.8), lw=0.8, label="interp. α"), Line2D([], [], color="#6250d6", lw=0.7, ls="--", label="alt. path"),
                   Line2D([], [], color="#9a9893", lw=0.6, label="perturb"), Line2D([], [], color=S.INK, lw=0.6, ls=":", label="gripper shift")], fontsize=4.6, loc="lower right", handlelength=1.2, borderaxespad=0.1, labelspacing=0.15)
arrow(1.08, 2.52, 1.38, 2.52)
# simulator box
box(2.62, 2.18, 0.82, 0.72, fc="white", ec="#9a9893"); txt(3.03, 2.70, "execute in\nLIBERO", fontsize=6.2, fontweight="bold"); txt(3.03, 2.38, "then π0.5 closed loop\n(3,094 rollouts)", fontsize=5.2, color=S.INK2)
arrow(2.50, 2.54, 2.60, 2.54)
# per-call base-predictor scores
ax = ax_in(3.86, 2.30, 0.88, 0.74)
for k, col, lab in (("pi_orig", S.INK2, "failed grasp"), ("1.0", "#2a78d6", "grasped")):
    sc = np.array(R[k]["own_scores"]); ax.plot(np.arange(1, len(sc) + 1), sc, "o-", ms=1.8, lw=0.8, color=col, label=lab); ax.axhline(sc.mean(), color=col, lw=0.7, ls="--")
ax.set_title("base predictor $h$ on each call", fontsize=6, pad=2); ax.set_xlabel("policy call", fontsize=5.2, labelpad=1); ax.tick_params(labelsize=4.8, length=1.5, pad=1); ax.set_ylabel("risk", fontsize=5.2, labelpad=1)
ax.legend(fontsize=4.6, loc="upper right", handlelength=1.0, borderaxespad=0.1, labelspacing=0.15)
arrow(3.46, 2.54, 3.60, 2.54); txt(4.20, 2.00, "target $y$ = mean over calls (dashed)", fontsize=5.2, color=S.INK2)
# TC predictor training
box(4.86, 1.98, 1.93, 1.30, fc="white", ec="#9a9893"); txt(5.83, 3.16, "TC failure predictor $f_\\phi$ (trainable)", fontsize=6.2, fontweight="bold")
# inputs: p tokens + a_{1:50} heatmap
for i in range(8): A.add_patch(Rectangle((4.98 + i * 0.07, 2.80), 0.055, 0.12, fc=plt.get_cmap("Greys")(0.25 + 0.08 * (i % 4)), ec="none", zorder=6))
txt(5.25, 2.70, "prefix latent $p$ (PCA)", fontsize=5.0)
q = np.load(CF / "o000_pi_orig.npz")["seq"]; q = q[:50] if len(q) >= 50 else np.concatenate([q, np.repeat(q[-1:], 50 - len(q), 0)])
hx = ax_in(5.00, 2.10, 0.55, 0.42); heat(hx, q, vmax=1.0); hx.set_title("actions $a_{1:50}$", fontsize=5.0, pad=1.5)
# MLP icon
xs = [5.86, 6.12, 6.38, 6.60]; ns = [4, 5, 5, 1]; ys = {}
for li, (x, n) in enumerate(zip(xs, ns)):
    ys[li] = np.linspace(2.62 - 0.11 * (n - 1) / 2, 2.62 + 0.11 * (n - 1) / 2, n)
    for y in ys[li]: A.add_patch(Circle((x, y), 0.028, fc="#2a78d6" if li == 3 else "white", ec=S.INK2, lw=0.5, zorder=7))
for li in range(3):
    for y0 in ys[li]:
        for y1 in ys[li + 1]: A.plot([xs[li], xs[li + 1]], [y0, y1], color="#c9c7c0", lw=0.3, zorder=6)
arrow(5.55, 2.86, 5.80, 2.70, cs="arc3,rad=-0.1"); arrow(5.60, 2.31, 5.80, 2.52, cs="arc3,rad=0.1"); txt(6.60, 2.40, "$\\hat y$", fontsize=6.2)
txt(6.25, 2.14, "MLP, MSE($\\hat y$, $y$), LOTO", fontsize=5.0, color=S.INK2)
arrow(4.76, 2.62, 4.84, 2.62)
txt(W / 2, 1.93, "", fontsize=5)
# ---------------------------------------------------------------- (b) test time
box(0.02, 0.04, W - 0.04, 1.74, fc=C_TE, ec="#d5dbe6"); A.text(0.08, 1.66, "b", fontsize=8.5, fontweight="bold", va="center"); A.text(0.22, 1.66, "Test-time guidance (no rollouts; π0.5 and $f_\\phi$ frozen)", fontsize=7, va="center", fontweight="bold")
z = np.load(S.FE / "o177.npz"); im = ax_in(0.12, 0.50, 0.78, 0.78); im.imshow(frame(sorted(S.FE.glob("o177_*.mp4"))[0])); im.set_xticks([]); im.set_yticks([]); [sp.set_linewidth(0.4) for sp in im.spines.values()]
txt(0.51, 0.33, "observation $o_t$\n(+ wrist view, instruction)", fontsize=5.2, color=S.INK2)
box(1.02, 0.30, 0.92, 1.14, fc="white", ec="#9a9893"); txt(1.42, 1.30, "π0.5", fontsize=6.6, fontweight="bold"); lock(1.76, 1.31)
box(1.09, 0.88, 0.78, 0.30, fc="#eceae5", ec="none"); txt(1.48, 1.03, "VLM (PaliGemma)", fontsize=5.4)
box(1.09, 0.40, 0.78, 0.38, fc="#eceae5", ec="none"); txt(1.48, 0.59, "action expert\n$v_\\theta(x_\\tau,\\tau\\,|\\,o_t)$", fontsize=5.4)
arrow(0.93, 0.88, 1.01, 0.88)
for i in range(8): A.add_patch(Rectangle((2.14 + i * 0.07, 1.27), 0.055, 0.12, fc=plt.get_cmap("Greys")(0.25 + 0.08 * (i % 4)), ec="none", zorder=6))
txt(2.42, 1.48, "prefix latent $p$", fontsize=5.2); arrow(1.88, 1.06, 2.12, 1.30)
# denoising loop
box(2.10, 0.12, 3.30, 1.02, fc="white", ec="#9a9893", ls="--"); txt(5.34, 1.04, "denoising loop: K = 10 steps, τ 1→0", fontsize=5.2, ha="right", color=S.INK2)
txt(2.52, 0.80, "Euler step\n$x \\leftarrow x+\\Delta\\tau\\, v_\\theta$", fontsize=5.2); txt(2.52, 0.47, "clean estimate\n$\\hat x = x-\\tau' v_\\theta$", fontsize=5.2)
arrow(1.88, 0.62, 2.18, 0.78); arrow(2.52, 0.68, 2.52, 0.58)
box(2.92, 0.50, 0.40, 0.32, fc="#e8eef8", ec="#2a78d6", lw=0.7); txt(3.12, 0.69, "$f_\\phi(p,\\hat x)$", fontsize=5.6); txt(3.12, 0.57, "risk", fontsize=4.8, color=S.INK2); lock(3.27, 0.79, s=0.05)
arrow(2.84, 0.47, 2.92, 0.58); A.add_patch(FancyArrowPatch((2.70, 1.27), (3.12, 0.84), arrowstyle="-|>", mutation_scale=6, lw=0.7, color=S.INK2, connectionstyle="arc3,rad=0.25", zorder=5))
k = 5; g = z["B_pos|grad"][0, k]; u = z["B_pos|upd"][0, k]
hx = ax_in(3.58, 0.48, 0.56, 0.40); heat(hx, g, title="gradient $g=\\nabla_{\\hat x}[-f_\\phi]$")
hx = ax_in(4.72, 0.48, 0.56, 0.40); heat(hx, u, title="update $\\Delta x$")
arrow(3.33, 0.66, 3.46, 0.66); arrow(4.18, 0.68, 4.58, 0.68); txt(4.39, 0.80, "mask $M$", fontsize=4.8, color=S.INK2); txt(4.39, 0.57, "renorm.", fontsize=4.8, color=S.INK2)
# loop-back arrow along the bottom
oc = "#eb6834"; A.plot([5.00, 5.00, 2.28], [0.40, 0.22, 0.22], color=oc, lw=0.9, zorder=5); A.add_patch(FancyArrowPatch((2.28, 0.22), (2.28, 0.66), arrowstyle="-|>", mutation_scale=6, lw=0.9, color=oc, zorder=5, shrinkA=0, shrinkB=0))
txt(3.64, 0.29, "$x \\leftarrow x + \\Delta x$  (next denoising step)", fontsize=5.0, color=oc)
# update rule sketch (schematic)
box(5.50, 0.80, 1.32, 0.88, fc="white", ec="#9a9893"); txt(6.16, 1.59, "update rule (schematic)", fontsize=5.4, fontweight="bold")
o_ = np.array([5.62, 0.98]); gv = np.array([0.17, 0.30])
def vec(o, v, c, lw=1.1, ls="-"): A.add_patch(FancyArrowPatch(tuple(o), tuple(o + v), arrowstyle="-|>", mutation_scale=5, lw=lw, color=c, zorder=7, linestyle=ls, shrinkA=0, shrinkB=0))
A.plot([o_[0], o_[0]], [o_[1], o_[1] + 0.42], color=S.MUTED, lw=0.4); A.plot([o_[0], o_[0] + 0.42], [o_[1], o_[1]], color=S.MUTED, lw=0.4)
vec(o_, gv, S.INK2, 0.8, (0, (2, 1.2))); vec(o_ + [0, 0.035], np.array([gv[0], 0]), "#1baf7a"); vec(o_ - [0, 0.035], np.array([np.linalg.norm(gv), 0]), oc)
txt(o_[0] + 0.21, o_[1] - 0.10, "position", fontsize=4.4, color=S.INK2); txt(o_[0] - 0.03, o_[1] + 0.22, "other", fontsize=4.4, rotation=90, color=S.INK2)
for yy, c_, l1, l2 in ((1.40, S.INK2, "Full: $\\lambda/K \\cdot g/\\|g\\|$", ""), (1.20, "#1baf7a", "Masked: keep the", "position part"), (0.98, oc, "Renormalized: rescale", "it to length $\\lambda/K$")):
    txt(6.10, yy, l1, fontsize=4.6, ha="left", color=c_)
    if l2: txt(6.10, yy - 0.09, l2, fontsize=4.6, ha="left", color=c_)
# output chunk (real): unguided vs guided, position dims
ax = ax_in(5.62, 0.30, 1.14, 0.34); b0, b1 = z["B_pos|base"][0], z["B_pos|used"][0]
for d, f in ((0, 0.0), (1, 0.35), (2, 0.6)):
    ax.plot(b0[:, d], color=S.light("#6f6e69", f), lw=0.6, ls=(0, (2, 1.2))); ax.plot(b1[:, d], color=S.light(oc, f), lw=0.9)
ax.axvspan(-0.5, 9.5, color=oc, alpha=0.12, lw=0); ax.set_xlim(-0.5, 49.5); ax.set_xticks([0, 49]); ax.set_xticklabels(["1", "50"], fontsize=4.6); ax.tick_params(labelsize=4.6, length=1.5, pad=1); ax.set_yticks([])
ax.set_title("planned chunk, position dims", fontsize=4.8, pad=1.5); ax.text(4.5, ax.get_ylim()[0], "exec.", fontsize=4.4, color=oc, ha="center", va="bottom")
A.text(5.62, 0.075, "dashed: unguided, solid: guided\nexecute 1–10, replan; stop at first close", fontsize=4.4, color=S.INK2, va="bottom", linespacing=1.15)
arrow(5.40, 0.45, 5.58, 0.45)
S.save(fig, "nf2_framework")
