"""Exp 2 평가. exp1 과 같은 상태 단위 지표·통계(시드 평균 예측, 부트스트랩 5000, 부호 뒤집기 20000) + Holm(주 비교 tcn·gru·tf vs mlp, 지표별).
tf_nope 는 tf 대비로 따로 검정. 추가: 시간 순서 섞기, 손실 곡선·epoch 분포(그림), 원본 주변 기울기 분석."""
import sys, json
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fm.fontManager.addfont("/usr/share/fonts/truetype/nanum/NanumSquareR.ttf"); plt.rcParams.update({"font.family": "NanumSquare", "axes.unicode_minus": False})
from pathlib import Path
FG_ROOT = Path(__file__).resolve().parents[1]  # 저장소의 failure_guidance/ (데이터·결과 폴더도 여기 아래에 둔다)
from scipy.stats import spearmanr
D = (FG_ROOT / "exp2_architecture/results"); tag = sys.argv[1] if len(sys.argv) > 1 else "main"; rng = np.random.default_rng(0)
P = pd.read_csv(D / f"predictions_{tag}.csv"); M = pd.read_csv(D / f"meta_{tag}.csv"); LOC = {"orig", "perturb", "grip_shift"}; ORDER = ["mlp", "tcn", "gru", "tf", "tf_nope"]
def sm_(a, col="pred"):
    out = {k: {} for k in ("rank_all", "rank_loc", "auc_all", "auc_loc", "lcorr", "gdir_fd", "gdir_ag", "se_all", "ae_all", "se_loc", "ae_loc")}
    for o, x in a.groupby("order"):
        for nm, xx in (("all", x), ("loc", x[x.family.isin(LOC)])):
            v, p, yy = xx.y_score.values, xx[col].values, xx.y.values; m = np.isfinite(v); d = v[m][:, None] - v[m][None]; e = p[m][:, None] - p[m][None]; k = np.triu(np.abs(d) >= 0.01, 1)
            if k.any(): out[f"rank_{nm}"][o] = float(np.mean(np.where(e[k] == 0, .5, np.sign(e[k]) == np.sign(d[k]))))
            if 0 < yy.sum() < len(yy): s_, f_ = p[yy == 1], p[yy == 0]; out[f"auc_{nm}"][o] = float(np.mean((s_[:, None] < f_[None]) + .5 * (s_[:, None] == f_[None])))
            out[f"se_{nm}"][o] = float(np.mean((p[m] - v[m]) ** 2)); out[f"ae_{nm}"][o] = float(np.mean(np.abs(p[m] - v[m])))
        b = x[x.key == "pi_orig"]; loc = x[x.family.isin(["perturb", "grip_shift"])]
        if len(b) and np.isfinite(b.y_score.iloc[0]):
            dt = loc.y_score.values - b.y_score.iloc[0]; dp = loc[col].values - b[col].iloc[0]; mm = np.isfinite(dt)
            if mm.sum() > 2 and np.std(dp[mm]) > 0 and np.std(dt[mm]) > 0: out["lcorr"][o] = float(spearmanr(dp[mm], dt[mm])[0])
            pp = x[x.family == "perturb"]; dtp = pp.y_score.values - b.y_score.iloc[0]; big = np.isfinite(dtp) & (np.abs(dtp) >= 0.05)
            for c in ("fd", "ag"):
                if f"dd_{c}" in pp:
                    dd = pp[f"dd_{c}"].values; ok = big & np.isfinite(dd)
                    if ok.any(): out[f"gdir_{c}"][o] = float(np.mean(np.sign(dd[ok]) == np.sign(dtp[ok])))
    return {k: pd.Series(v, dtype=float) for k, v in out.items()}
def agg(s): r = {k: v.mean() for k, v in s.items() if not k.startswith(("se_", "ae_"))}; r.update(MSE_all=s["se_all"].mean(), MAE_all=s["ae_all"].mean(), MSE_loc=s["se_loc"].mean(), MAE_loc=s["ae_loc"].mean()); return r
def boot(v): v = np.asarray(v, float); v = v[np.isfinite(v)]; b = rng.choice(v, (5000, len(v))).mean(1); return v.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)
def flip(v, n=20000): v = np.asarray(v, float); v = v[np.isfinite(v)]; s = rng.choice([-1, 1], (n, len(v))); return (np.sum(np.abs((s * v).mean(1)) >= abs(v.mean())) + 1) / (n + 1)
avg = P.groupby(["config", "order", "key"], as_index=False).agg(pred=("pred", "mean"), pred_tshuf=("pred_tshuf", "mean"), y_score=("y_score", "first"), y=("y", "first"), family=("family", "first"), dd_fd=("dd_fd", "mean"), dd_ag=("dd_ag", "mean"))
SM = {c: sm_(avg[avg.config == c]) for c in ORDER}; PS = {c: [agg(sm_(g)) for _, g in P[P.config == c].groupby("seed")] for c in ORDER}
KEYS = ["rank_all", "rank_loc", "gdir_fd", "gdir_ag", "auc_all", "auc_loc", "lcorr", "MSE_all", "MAE_all", "MSE_loc", "MAE_loc"]; SEK = {"MSE_all": "se_all", "MAE_all": "ae_all", "MSE_loc": "se_loc", "MAE_loc": "ae_loc"}
rows = []
for c in ORDER:
    a = agg(SM[c]); ref = "tf" if c == "tf_nope" else "mlp"; r = dict(config=c, ref=ref if c != "mlp" else "", params=int(M[M.config == c].params.median()), latency_ms=float(M[(M.config == c)].latency_ms.dropna().iloc[0]),
                                                                     epoch_med=float(M[M.config == c].epoch.median()), epoch_q=list(np.percentile(M[M.config == c].epoch, [10, 25, 75, 90])), epoch_at_bounds=float(M[M.config == c].epoch.isin([20, 300]).mean()))
    for k in KEYS:
        r[k] = a[k]; r[k + "_sd"] = float(np.std([s[k] for s in PS[c]]))
        kk = SEK.get(k, k)
        if c != "mlp":
            dv = (SM[c][kk] - SM[ref][kk]).dropna(); dm, dlo, dhi = boot(dv); r[k + "_d"], r[k + "_dlo"], r[k + "_dhi"], r[k + "_p"] = dm, dlo, dhi, flip(dv)
    rows.append(r)
S = pd.DataFrame(rows)
for k in ("rank_all", "rank_loc", "gdir_fd", "gdir_ag"):
    main = S[S.config.isin(["tcn", "gru", "tf"])].sort_values(k + "_p"); mx = 0; hol = {}
    for i, (_, r) in enumerate(main.iterrows()): mx = max(mx, min(1, (len(main) - i) * r[k + "_p"])); hol[r.config] = mx
    S[k + "_pholm"] = S.config.map(hol)
# 시간 순서 섞기
ts = []
for c in ORDER:
    x = avg[avg.config == c]; dabs = np.abs(x.pred_tshuf - x.pred); sh = agg(sm_(x, "pred_tshuf")); bsd = x.groupby("order").pred.mean().std()
    ts.append(dict(config=c, mean_abs_change=dabs.mean(), rel_to_between_state_sd=dabs.mean() / bsd, within_state_sd=x.groupby("order").pred.std().mean(), rank_all_shuf=sh["rank_all"], rank_loc_shuf=sh["rank_loc"], MSE_shuf=sh["MSE_all"]))
TS = pd.DataFrame(ts)
# 기울기 분석
G = pd.DataFrame(json.load(open(D / f"grads_{tag}.json"))); ga = []
for c in ORDER:
    g = G[G.model == c]; slope, corr, ratio, cosabs, dsel = [], [], [], [], []
    for _, r in g.iterrows():
        td, pd_ = np.array(r.true_d), np.array(r.pred_d); ok = np.isfinite(td)
        if ok.sum() > 2: slope.append(float((pd_[ok] @ td[ok]) / (td[ok] @ td[ok] + 1e-12))); corr.append(float(np.corrcoef(pd_[ok], td[ok])[0, 1]) if np.std(td[ok]) > 0 and np.std(pd_[ok]) > 0 else np.nan)
        cosabs += list(np.abs(r.cos)); rmax = max(x[0] for x in r.dpred_along_neg_grad); dg = [x[1] for x in r.dpred_along_neg_grad if x[0] == rmax][0]
        nr = np.array(r.pert_norm); big = ok & (nr >= np.percentile(nr, 50))
        if big.any(): ratio.append(dict(pred_drop=-dg, best_true_drop=-np.min(td[big]), best_pred_drop_on_real=-np.min(pd_[big])))
    R_ = pd.DataFrame(ratio)
    ga.append(dict(config=c, grad_norm_med=g.grad_norm.median(), cos_abs_mean=np.mean(cosabs), slope_pred_vs_true_med=np.nanmedian(slope), corr_pred_vs_true_mean=np.nanmean(corr),
                   pred_drop_along_neg_grad_med=R_.pred_drop.median(), best_true_drop_same_size_med=R_.best_true_drop.median(), ratio_med=(R_.pred_drop / R_.best_true_drop.clip(lower=1e-3)).median(),
                   frac_pred_drop_gt_2x_true=float(np.mean(R_.pred_drop > 2 * R_.best_true_drop.clip(lower=1e-3)))))
GA = pd.DataFrame(ga)
S.to_csv(D / f"summary_{tag}.csv", index=False); TS.to_csv(D / f"time_shuffle_{tag}.csv", index=False); GA.to_csv(D / f"grad_analysis_{tag}.csv", index=False)
fmt = lambda r, k: f"{r[k]:.3f}±{r[k+'_sd']:.3f}" + ("" if r.config == "mlp" else f" ({r[k+'_d']:+.3f} [{r[k+'_dlo']:+.3f},{r[k+'_dhi']:+.3f}] p={r[k+'_p']:.3f}" + (f" H={r[k+'_pholm']:.3f}" if k + "_pholm" in r and np.isfinite(r[k + "_pholm"]) else "") + f" vs {r['ref']})")
print(f"상태 {len(SM['mlp']['rank_all'])} | 시드 {P.seed.nunique()} | fold {P.fold.nunique()}")
for k in KEYS: print(f"\n== {k}"); [print(f"  {r.config:8s} {fmt(r, k)}") for _, r in S.iterrows()]
print("\n== params / latency(ms) / epoch 중앙값 [10,25,75,90 분위] / 경계(20 or 300) 비율"); print(S[["config", "params", "latency_ms", "epoch_med", "epoch_q", "epoch_at_bounds"]].to_string(index=False))
print("\n== 시간 순서 섞기 (평가 입력만 재배열)"); print(TS.round(4).to_string(index=False))
print("\n== 원본 주변 기울기"); print(GA.round(4).to_string(index=False))
C = json.load(open(D / f"curves_{tag}.json")); fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
for c, col in zip(ORDER, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]):
    cc = [x for x in C if x["model"] == c]; ep = np.array([e for e, _ in cc[0]["inner_train"]])
    it = np.array([[v for _, v in x["inner_train"]] for x in cc]); iv = np.array([[v for _, v in x["inner_val"]] for x in cc])
    ax[0].plot(ep, it.mean(0), color=col, label=c); ax[1].plot(ep, np.median(iv, 0), color=col, label=c); ax[2].hist([x["epoch"] for x in cc], bins=np.arange(10, 320, 20), histtype="step", linewidth=2, color=col, label=c)
ax[0].set_title("내부 학습 손실 (표준화 MSE, fold·시드 평균)"); ax[1].set_title("내부 검증 MSE (원 단위, 중앙값)"); ax[2].set_title("선택된 epoch 분포 (42 = 14 fold x 3 시드)")
for a_ in ax[:2]: a_.set_xlabel("epoch"); a_.legend(frameon=False)
ax[2].set_xlabel("epoch"); ax[2].legend(frameon=False)
import matplotlib.font_manager as fm
fig.savefig(D / f"curves_{tag}.png", dpi=120, bbox_inches="tight")
