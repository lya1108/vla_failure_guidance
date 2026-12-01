"""Target ablation 평가. 시드 평균 예측(위험 점수: 낮을수록 안전; C 계열은 −logit)으로 상태 단위 지표, Baseline 대비 쌍대 부트스트랩·부호 뒤집기, Holm(주 지표별, 9 타깃).
자기 타깃 기준: 순위(|Δy|>=0.01, C 는 라벨이 다른 쌍), 기울기 방향 일치(|Δy|>=0.05, C 는 Δ라벨≠0), 국소 변화 상관.
공통 기준(타깃 무관): 실제 첫 파지(C0 라벨) 같은 상태 AUROC, 닫힘 순간 목표 물체 수평 오차 기준 순위(|Δ|>=1cm, 작을수록 좋음)·기울기 방향 일치·국소 상관.
탐침: 기본 π0.5 청크의 그리퍼 닫힘 시작 0/5/10/20/30·닫지 않음, 위치 물체 쪽/반대쪽 0.1·0.25. 변화량 / 그 모델의 학습 데이터 예측 SD(정규화), 감소 비율.
주 지표: 공통 π0.5 주변 수평오차 순위, 공통 기울기 방향 일치, 일찍 닫기(0~10) 감소 비율(부적절 상태), 물체 쪽<반대쪽 비율."""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from scipy.stats import spearmanr
from pathlib import Path
FG_ROOT = Path(__file__).resolve().parents[1]  # 저장소의 failure_guidance/ (데이터·결과 폴더도 여기 아래에 둔다)
B = (FG_ROOT / "target_ablation"); O = B / "out"; tag = sys.argv[1] if len(sys.argv) > 1 else "main"; rng = np.random.default_rng(0)
fm.fontManager.addfont("/usr/share/fonts/truetype/nanum/NanumSquareR.ttf"); plt.rcParams.update({"font.family": "NanumSquare", "axes.unicode_minus": False, "font.size": 10})
P = pd.read_csv(O / f"predictions_{tag}.csv"); PR = pd.read_csv(O / f"probes_{tag}.csv"); M = pd.read_csv(O / f"meta_{tag}.csv")
PS = pd.read_csv(str(FG_ROOT / "analysis_guidance_cases/per_state.csv")).set_index("order")
TG = [t for t in ["base", "A20", "A40", "A60", "A60x", "B", "Bx", "C0", "C1", "C2"] if t in set(P.target)]; LOC = {"orig", "perturb", "grip_shift"}
avg = P.groupby(["target", "order", "key"], as_index=False).agg(pred=("pred", "mean"), y=("y_own", "first"), g=("y_grasp", "first"), xy=("close_xy", "first"), fam=("family", "first"), dd=("dirderiv", "mean"))
def pairacc(v, p, thr, smaller_better=True):
    m = np.isfinite(v) & np.isfinite(p); v, p = v[m], p[m]; d = v[:, None] - v[None]; e = p[:, None] - p[None]; k = np.triu(np.abs(d) >= thr, 1)
    return float(np.mean(np.where(e[k] == 0, .5, np.sign(e[k]) == np.sign(d[k])))) if k.any() else np.nan
def auc(p, y):
    s, f = p[y == 1], p[y == 0]; return float(np.mean((s[:, None] < f[None]) + .5 * (s[:, None] == f[None]))) if len(s) and len(f) else np.nan
def state_metrics(a, cls):
    if cls: a = a.assign(y=1.0 - a.y)  # C 라벨(1=파지 성공)을 위험 방향(1=실패)으로 뒤집어 예측(위험)과 부호를 맞춤
    out = {k: {} for k in ("own_all", "own_loc", "auc_all", "auc_loc", "geo_all", "geo_loc", "gd_own", "gd_geo", "lc_own", "lc_geo")}
    thr = 0.5 if cls else 0.01
    for o, x in a.groupby("order"):
        for nm, xx in (("all", x), ("loc", x[x.fam.isin(LOC)])):
            out[f"own_{nm}"][o] = pairacc(xx.y.values.astype(float), xx.pred.values, thr); out[f"auc_{nm}"][o] = auc(xx.pred.values, xx.g.values); out[f"geo_{nm}"][o] = pairacc(xx.xy.values, xx.pred.values, 0.01)
        b = x[x.key == "pi_orig"]
        if not len(b): continue
        pp = x[x.fam == "perturb"]; dy = pp.y.values - b.y.iloc[0]; dg = pp.xy.values - b.xy.iloc[0]; dd = pp.dd.values
        ok = np.isfinite(dy) & np.isfinite(dd) & (np.abs(dy) >= (0.5 if cls else 0.05)); out["gd_own"][o] = float(np.mean(np.sign(dd[ok]) == np.sign(dy[ok]))) if ok.any() else np.nan
        ok = np.isfinite(dg) & np.isfinite(dd) & (np.abs(dg) >= 0.01); out["gd_geo"][o] = float(np.mean(np.sign(dd[ok]) == np.sign(dg[ok]))) if ok.any() else np.nan
        lo = x[x.fam.isin(["perturb", "grip_shift"])]; dp = lo.pred.values - b.pred.iloc[0]; dy2 = lo.y.values - b.y.iloc[0]; dg2 = lo.xy.values - b.xy.iloc[0]
        for k, dv in (("lc_own", dy2), ("lc_geo", dg2)):
            m = np.isfinite(dv) & np.isfinite(dp)
            out[k][o] = float(spearmanr(dp[m], dv[m])[0]) if m.sum() > 2 and np.std(dp[m]) > 0 and np.std(dv[m]) > 0 else np.nan
    return {k: pd.Series(v, dtype=float) for k, v in out.items()}
SM = {t: state_metrics(avg[avg.target == t], t.startswith("C")) for t in TG}
# 탐침 (상태별 시드 평균, 정규화)
PR["fit"] = PR.order.map(lambda o: "적절(<3cm)" if PS.loc[o, "base_close_off_xy"] < 0.03 else ("부적절(>8cm)" if PS.loc[o, "base_close_off_xy"] > 0.08 else "중간"))
pc = [c for c in PR if c.startswith(("close_at", "never", "pos_"))]
for c in pc: PR[c + "_n"] = PR[c] / PR.sd_pred_train
PA = PR.groupby(["target", "order"], as_index=False)[[c + "_n" for c in pc] + [c for c in pc]].mean(); PA["fit"] = PA.order.map(PR.drop_duplicates("order").set_index("order").fit)
PA["early_n"] = PA[["close_at_0_n", "close_at_5_n", "close_at_10_n"]].mean(1); PA["late_n"] = PA[["close_at_20_n", "close_at_30_n"]].mean(1)
PA["toward_lt_away"] = (PA["pos_toward_0.25"] < PA["pos_away_0.25"]).astype(float); PA["tw_minus_aw_n"] = PA["pos_toward_0.25_n"] - PA["pos_away_0.25_n"]
for t in TG:
    x = PA[PA.target == t].set_index("order"); SM[t]["early_dec"] = (x.early_n < 0).astype(float); SM[t]["early_dec_bad"] = (x.early_n < 0).astype(float)[x.fit == "부적절(>8cm)"]
    SM[t]["early_dec_good"] = (x.early_n < 0).astype(float)[x.fit == "적절(<3cm)"]; SM[t]["early_n"] = x.early_n; SM[t]["tw_lt_aw"] = x.toward_lt_away; SM[t]["tw_minus_aw_n"] = x.tw_minus_aw_n
KEYS = ["own_all", "own_loc", "auc_all", "auc_loc", "geo_all", "geo_loc", "gd_own", "gd_geo", "lc_own", "lc_geo", "early_n", "early_dec", "early_dec_good", "early_dec_bad", "tw_lt_aw", "tw_minus_aw_n"]
PRIMARY = ["geo_loc", "gd_geo", "early_dec_bad", "tw_lt_aw"]
def boot(v): v = np.asarray(v, float); v = v[np.isfinite(v)]; b = rng.choice(v, (5000, len(v))).mean(1) if len(v) else np.array([np.nan]); return (v.mean() if len(v) else np.nan), np.percentile(b, 2.5), np.percentile(b, 97.5)
def flip(v, n=20000): v = np.asarray(v, float); v = v[np.isfinite(v)]; s = rng.choice([-1, 1], (n, len(v))) if len(v) else None; return (np.sum(np.abs((s * v).mean(1)) >= abs(v.mean())) + 1) / (n + 1) if len(v) else np.nan
rows = []
for t in TG:
    r = dict(target=t)
    for k in KEYS:
        m, lo, hi = boot(SM[t][k]); r[k], r[k + "_lo"], r[k + "_hi"] = m, lo, hi
        if t != "base": dv = (SM[t][k] - SM["base"][k]).dropna(); dm, dlo, dhi = boot(dv); r[k + "_d"], r[k + "_dlo"], r[k + "_dhi"], r[k + "_p"] = dm, dlo, dhi, flip(dv)
    # 시드별 SD (주 지표 일부)
    r["epoch_med"] = float(M[M.target == t].epoch.median()); rows.append(r)
S = pd.DataFrame(rows)
for k in PRIMARY:
    sub = S[S.target != "base"].sort_values(k + "_p"); mx = 0; hol = {}
    for i, (_, rr) in enumerate(sub.iterrows()): mx = max(mx, min(1, (len(sub) - i) * rr[k + "_p"])); hol[rr.target] = mx
    S[k + "_holm"] = S.target.map(hol)
S.to_csv(O / f"summary_{tag}.csv", index=False)
NM = {"own_all": "자기타깃 순위(전체)", "own_loc": "자기타깃 순위(π0.5 주변)", "auc_all": "첫파지 AUROC(전체)", "auc_loc": "첫파지 AUROC(π0.5 주변)", "geo_all": "수평오차 순위(전체)", "geo_loc": "수평오차 순위(π0.5 주변)*",
      "gd_own": "기울기 일치(자기)", "gd_geo": "기울기 일치(수평오차)*", "lc_own": "국소 상관(자기)", "lc_geo": "국소 상관(수평오차)", "early_n": "일찍 닫기 변화/SD", "early_dec": "일찍 닫기 감소 비율", "early_dec_good": "일찍 닫기 감소(적절 상태)",
      "early_dec_bad": "일찍 닫기 감소(부적절 상태)*", "tw_lt_aw": "물체쪽<반대쪽 비율*", "tw_minus_aw_n": "물체쪽−반대쪽 /SD"}
for k in KEYS:
    print(f"\n== {NM[k]}"); [print(f"  {r.target:5s} {r[k]:.3f} [{r[k+'_lo']:.3f},{r[k+'_hi']:.3f}]" + ("" if r.target == "base" else f"  Δ {r[k+'_d']:+.3f} [{r[k+'_dlo']:+.3f},{r[k+'_dhi']:+.3f}] p={r[k+'_p']:.3f}" + (f" Holm={r[k+'_holm']:.3f}" if k in PRIMARY else ""))) for _, r in S.iterrows()]
print("\n[탐침 곡선: 닫힘 시작 시점별 변화/SD, 상태 평균]"); print(PA.groupby("target")[["close_at_0_n", "close_at_5_n", "close_at_10_n", "close_at_20_n", "close_at_30_n", "never_close_n"]].mean().reindex(TG).round(3).to_string())
print("\n[타깃 분포 (평가 과제 값)]"); print(avg.groupby("target").y.describe()[["mean", "std", "min", "50%", "max"]].reindex(TG).round(3).to_string())
print("epoch 중앙값:", S.set_index("target").epoch_med.to_dict())
# ---- 그림 ----
fig, ax = plt.subplots(1, 4, figsize=(19, 4.6))
for a_, k in zip(ax, PRIMARY):
    y_ = S[k].values; e = np.vstack([y_ - S[k + "_lo"].values, S[k + "_hi"].values - y_]); col = ["#898781" if t == "base" else ("#eb6834" if t.startswith("C") else ("#2a78d6" if t.startswith("A") else "#1baf7a")) for t in S.target]
    a_.bar(range(len(S)), y_, yerr=e, color=col, edgecolor="#fcfcfb", linewidth=2, capsize=3); a_.set_xticks(range(len(S)), S.target, rotation=45); a_.set_title(NM[k].rstrip("*"), fontsize=11)
    a_.axhline(0.5 if k != "early_dec_bad" else S.loc[S.target == "base", k].iloc[0], color="#52514e", lw=1, ls="--")
fig.suptitle("Target ablation 주 지표 (막대 = 상태 평균, 오차막대 = 95% CI; 회색 Baseline, 파랑 A 고정구간, 초록 B 닫힘직후, 주황 C 파지라벨)", x=0.01, ha="left"); fig.savefig(O / f"fig_primary_{tag}.png", dpi=120, bbox_inches="tight"); plt.close(fig)
fig, ax = plt.subplots(1, 2, figsize=(14, 4.6)); xs_ = [0, 5, 10, 20, 30, 50]
for t in TG:
    x = PA[PA.target == t]; m = [x[f"close_at_{s}_n"].mean() for s in (0, 5, 10, 20, 30)] + [x["never_close_n"].mean()]
    ax[0].plot(xs_, m, marker="o", label=t, lw=2 if t in ("base", "A40", "B", "C1") else 1)
ax[0].set_xticks(xs_, ["0", "5", "10", "20", "30", "닫지 않음"]); ax[0].axhline(0, color="#52514e", lw=1, ls="--"); ax[0].set_xlabel("그리퍼 닫힘 시작 스텝 (위치·회전 고정)"); ax[0].set_ylabel("예측 위험 변화 / 학습 예측 SD"); ax[0].legend(fontsize=8, ncol=2); ax[0].set_title("지름길 탐침: 닫힘 시점별 예측 위험 변화")
for t in TG:
    x = PA[PA.target == t]; ax[1].scatter(x["pos_toward_0.25_n"].mean(), x["pos_away_0.25_n"].mean(), s=60); ax[1].annotate(t, (x["pos_toward_0.25_n"].mean(), x["pos_away_0.25_n"].mean()))
lo_, hi_ = min(ax[1].get_xlim()[0], ax[1].get_ylim()[0]), max(ax[1].get_xlim()[1], ax[1].get_ylim()[1]); lim = [lo_, hi_]; ax[1].plot(lim, lim, color="#52514e", lw=1, ls="--"); ax[1].set_xlabel("물체 쪽 0.25 이동: 예측 변화/SD"); ax[1].set_ylabel("반대쪽 0.25 이동: 예측 변화/SD"); ax[1].set_title("위치 방향 탐침 (대각선 위 = 물체 쪽을 더 안전하게 예측)")
fig.savefig(O / f"fig_probes_{tag}.png", dpi=120, bbox_inches="tight"); plt.close(fig)
fig, ax = plt.subplots(2, 5, figsize=(20, 7))
for a_, t in zip(ax.ravel(), TG):
    x = avg[avg.target == t]; a_.hist([x[x.g == 1].y.dropna(), x[x.g == 0].y.dropna()], bins=30, color=["#2a78d6", "#eb6834"], label=["첫 파지 성공", "실패"], stacked=False, histtype="stepfilled", alpha=0.6); a_.set_title(t); a_.legend(fontsize=7)
fig.suptitle("타깃별 분포 (평가 과제 값, 첫 파지 성공/실패별)", x=0.01, ha="left"); fig.savefig(O / f"fig_target_dist_{tag}.png", dpi=110, bbox_inches="tight"); plt.close(fig)
print("figs saved")
