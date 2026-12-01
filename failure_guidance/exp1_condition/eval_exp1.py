"""Exp 1 평가: results/predictions_<tag>.csv -> results/summary_<tag>.csv, 콘솔 표.
상태 단위 지표(시드 평균 예측 기준) + 시드별 지표 평균±SD. Baseline 대비 상태 단위 쌍대 차이: 부트스트랩 95% CI(5000) + 부호 뒤집기 순열 p(20000),
주 실험 A·B·C·D0·D1 에 대해 지표별 Holm 보정. 부분집합: ALL(26 변형) / LOCAL(π0.5 원본 + 섭동 8 + 닫힘 시점 이동 2 = 11).
주 지표: within-state pairwise ranking(|Δ|>=0.01 쌍), local gradient direction agreement(원본->섭동 방향 미분 부호 vs 실제 Δ, |Δ|>=0.05)."""
import sys
import numpy as np, pandas as pd
from pathlib import Path
FG_ROOT = Path(__file__).resolve().parents[1]  # 저장소의 failure_guidance/ (데이터·결과 폴더도 여기 아래에 둔다)
from scipy.stats import spearmanr
D = (FG_ROOT / "exp1_condition/results"); tag = sys.argv[1] if len(sys.argv) > 1 else "main"; rng = np.random.default_rng(0)
P = pd.read_csv(D / f"predictions_{tag}.csv"); M = pd.read_csv(D / f"meta_{tag}.csv"); LOC = {"orig", "perturb", "grip_shift"}

def state_metrics(a):
    """a: 한 설정의 롤아웃별 예측(pred, y_score, y, family, key, dd_fd, dd_ag) -> 상태별 지표 dict of Series"""
    out = {k: {} for k in ("rank_all", "rank_loc", "auc_all", "auc_loc", "lcorr", "gdir_fd", "gdir_ag", "se_all", "ae_all", "se_loc", "ae_loc")}
    for o, x in a.groupby("order"):
        for nm, xx in (("all", x), ("loc", x[x.family.isin(LOC)])):
            v, p, yy = xx.y_score.values, xx.pred.values, xx.y.values; m = np.isfinite(v)
            d = v[m][:, None] - v[m][None]; e = p[m][:, None] - p[m][None]; k = np.triu(np.abs(d) >= 0.01, 1)
            if k.any(): out[f"rank_{nm}"][o] = float(np.mean(np.where(e[k] == 0, .5, np.sign(e[k]) == np.sign(d[k]))))
            if 0 < yy.sum() < len(yy): s_, f_ = p[yy == 1], p[yy == 0]; out[f"auc_{nm}"][o] = float(np.mean((s_[:, None] < f_[None]) + .5 * (s_[:, None] == f_[None])))
            out[f"se_{nm}"][o] = float(np.mean((p[m] - v[m]) ** 2)); out[f"ae_{nm}"][o] = float(np.mean(np.abs(p[m] - v[m])))
        b = x[x.key == "pi_orig"]; loc = x[x.family.isin(["perturb", "grip_shift"])]
        if len(b) and np.isfinite(b.y_score.iloc[0]):
            dt = loc.y_score.values - b.y_score.iloc[0]; dp = loc.pred.values - b.pred.iloc[0]; mm = np.isfinite(dt)
            if mm.sum() > 2 and np.std(dp[mm]) > 0 and np.std(dt[mm]) > 0: out["lcorr"][o] = float(spearmanr(dp[mm], dt[mm])[0])
            pp = x[x.family == "perturb"]; dtp = pp.y_score.values - b.y_score.iloc[0]; big = np.isfinite(dtp) & (np.abs(dtp) >= 0.05)
            for c in ("fd", "ag"):
                dd = pp[f"dd_{c}"].values; ok = big & np.isfinite(dd)
                if ok.any(): out[f"gdir_{c}"][o] = float(np.mean(np.sign(dd[ok]) == np.sign(dtp[ok])))
    return {k: pd.Series(v) for k, v in out.items()}
def agg(sm):
    r = {k: v.mean() for k, v in sm.items() if not k.startswith(("se_", "ae_"))}
    r.update(MSE_all=sm["se_all"].mean(), MAE_all=sm["ae_all"].mean(), MSE_loc=sm["se_loc"].mean(), MAE_loc=sm["ae_loc"].mean()); return r
def boot(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]; b = rng.choice(v, (5000, len(v))).mean(1); return v.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)
def flip(v, n=20000):
    v = np.asarray(v, float); v = v[np.isfinite(v)]; s = rng.choice([-1, 1], (n, len(v))); return (np.sum(np.abs((s * v).mean(1)) >= abs(v.mean())) + 1) / (n + 1)

cfgs = list(dict.fromkeys(P.config)); avg = P.groupby(["config", "order", "key"], as_index=False).agg(pred=("pred", "mean"), y_score=("y_score", "first"), y=("y", "first"), family=("family", "first"), dd_fd=("dd_fd", "mean"), dd_ag=("dd_ag", "mean"))
SM = {c: state_metrics(avg[avg.config == c]) for c in cfgs}
PS = {c: [agg(state_metrics(g)) for _, g in P[P.config == c].groupby("seed")] for c in cfgs}
KEYS = ["rank_all", "rank_loc", "gdir_fd", "gdir_ag", "auc_all", "auc_loc", "lcorr", "MSE_all", "MAE_all", "MSE_loc", "MAE_loc"]
rows = []
for c in cfgs:
    a = agg(SM[c]); r = dict(config=c, params=int(M[M.config == c].params.median()), d=int(M[M.config == c].d.median()), h=int(M[M.config == c].h.median()),
                             latency_ms=float(M[(M.config == c) & M.latency_ms.notna()].latency_ms.iloc[0]) if "latency_ms" in M and M[(M.config == c) & M.latency_ms.notna()].shape[0] else np.nan,
                             epoch_med=float(M[M.config == c].epoch.median()))
    for k in KEYS:
        r[k] = a[k]; r[k + "_sd"] = float(np.std([s[k] for s in PS[c]]))
        if not k.startswith(("MSE", "MAE")):
            m, lo, hi = boot(SM[c][k]); r[k + "_lo"], r[k + "_hi"] = lo, hi
            if c != "base":
                dv = (SM[c][k] - SM["base"][k]).dropna(); dm, dlo, dhi = boot(dv); r[k + "_d"], r[k + "_dlo"], r[k + "_dhi"], r[k + "_p"] = dm, dlo, dhi, flip(dv)
        elif c != "base":
            kk = {"MSE_all": "se_all", "MAE_all": "ae_all", "MSE_loc": "se_loc", "MAE_loc": "ae_loc"}[k]; dv = (SM[c][kk] - SM["base"][kk]).dropna(); dm, dlo, dhi = boot(dv); r[k + "_d"], r[k + "_dlo"], r[k + "_dhi"], r[k + "_p"] = dm, dlo, dhi, flip(dv)
    rows.append(r)
S = pd.DataFrame(rows)
for k in ("rank_all", "rank_loc", "gdir_fd", "gdir_ag"):
    main = S[S.config.isin(["A", "B", "C", "D0", "D1"])].sort_values(k + "_p"); mx = 0; hol = {}
    for i, (_, r) in enumerate(main.iterrows()): mx = max(mx, min(1, (len(main) - i) * r[k + "_p"])); hol[r.config] = mx
    S[k + "_pholm"] = S.config.map(hol)
S.to_csv(D / f"summary_{tag}.csv", index=False)
pd.set_option("display.width", 250); f = lambda k: S.apply(lambda r: f"{r[k]:.3f}±{r[k+'_sd']:.3f}" + (f" ({r[k+'_d']:+.3f} [{r[k+'_dlo']:+.3f},{r[k+'_dhi']:+.3f}] p={r[k+'_p']:.3f}{(' H=' + format(r[k+'_pholm'], '.3f')) if k+'_pholm' in r and np.isfinite(r.get(k+'_pholm', np.nan)) else ''})" if r.config != "base" else ""), axis=1)
print(f"상태 {len(SM['base']['rank_all'])} | 시드 {P.seed.nunique()} | fold {P.fold.nunique()}")
for k in KEYS: print(f"\n== {k} (평균±시드SD, Δ vs base [95% CI] p, H=Holm)"); print(pd.DataFrame({"config": S.config, k: f(k)}).to_string(index=False))
print("\n== params / latency / d / h / epoch 중앙값"); print(S[["config", "params", "latency_ms", "d", "h", "epoch_med"]].to_string(index=False))
