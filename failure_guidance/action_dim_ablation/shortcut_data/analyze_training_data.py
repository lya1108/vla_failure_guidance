"""학습 데이터(results_cf_full, 3,094 롤아웃)에서 지름길(그리퍼 닫힘) 편향의 출처 분석. 학습·롤아웃 없음, CPU 만.
변수(롤아웃별):
  c_cmd   = 실행 구간(seq, 예측기 입력) 안 첫 닫힘 명령 스텝(그리퍼>0), 없으면 NaN  /  frac50 = 입력 50 스텝 중 닫힘 명령 비율
  t_close = 판정(judge2) 첫 닫힘 스텝(분기 기준)  /  xy, dz = 닫힘 명령 순간 eef−물체 (results.jsonl close_rel, 월드)  /  grasp = 첫 파지 성공
  y       = 기존 실패 예측기(Ours/base failure predictor) 롤아웃 평균 점수 (예측기 학습 타깃; LOTO 평가 과제 헤드로 계산된 값, predictions.csv y_score)
  pred    = 궤적 조건부 예측기(2차, mean/all/mse) LOTO 예측, 시드 3 평균
  y_pre / y_post = 닫힘(t_close) 이전·이후 호출의 Ours 점수 평균 (자기 과제 헤드 own_scores — 기술용)
같은 상태 비교는 상태 평균을 뺀 값(상태 고정효과) 또는 같은 상태 안 쌍으로."""
import json, numpy as np, pandas as pd
from pathlib import Path
FG_ROOT = Path(__file__).resolve().parents[2]  # 저장소의 failure_guidance/ (데이터·결과 폴더도 여기 아래에 둔다)
from scipy.stats import spearmanr
SR = FG_ROOT; OUT = SR / "action_dim_ablation/shortcut_data"
R = pd.DataFrame([json.loads(l) for l in open(SR / "results_cf_full/full/results.jsonl")])
P = pd.read_csv(SR / "results_cf_train/predictions.csv"); P = P[(P.target == "mean") & (P.data == "all") & (P.loss == "mse")]
P = P.groupby(["order", "key"], as_index=False).agg(pred=("pred", "mean"), y=("y_score", "first"))
rows = []
for _, r in R.iterrows():
    s = np.load(SR / f"results_cf_full/full/o{r.order:03d}_{r.alpha}.npz")["seq"]; s50 = s[:50] if len(s) >= 50 else np.concatenate([s, np.repeat(s[-1:], 50 - len(s), 0)])
    cc = np.nonzero(s[:, 6] > 0)[0]; ct = np.array(r.call_t); sc = np.array(r.own_scores); tcl = r.t_close
    pre = sc[(ct - ct.min() + 10) <= (tcl if tcl is not None else 1e9)] if len(sc) else sc  # 호출 시점(분기 기준) <= 닫힘
    rel = np.array(r.close_rel) if r.close_rel else np.full(3, np.nan)
    rows.append(dict(order=r.order, task=r.task, key=r.alpha, family=r.family, grasp=int(r.grasp), result=r.result, c_cmd=float(cc[0]) if len(cc) else np.nan, frac50=float(np.mean(s50[:, 6] > 0)),
                     t_close=float(tcl) if tcl is not None else np.nan, xy=float(np.linalg.norm(rel[:2])), dz=float(rel[2]), L=r.L,
                     y_own=float(sc.mean()) if len(sc) else np.nan, y_pre=float(sc[ct - ct.min() < (tcl or 1e9)].mean()) if len(sc) and (ct - ct.min() < (tcl or 1e9)).any() else np.nan,
                     y_post=float(sc[ct - ct.min() >= (tcl or 1e9)].mean()) if len(sc) and (ct - ct.min() >= (tcl or 1e9)).any() else np.nan, n_post=int((ct - ct.min() >= (tcl or 1e9)).sum()) if len(sc) else 0))
D = pd.DataFrame(rows).merge(P, left_on=["order", "key"], right_on=["order", "key"], how="left"); D.to_csv(OUT / "rollouts.csv", index=False)
print(f"롤아웃 {len(D)}, 상태 {D.order.nunique()}, 예측 병합 {D.pred.notna().sum()}")
print("\n[분포] 닫힘 명령 스텝(c_cmd) 사분위:", D.c_cmd.quantile([.1, .25, .5, .75, .9]).round(1).to_dict(), "| 입력 안에서 안 닫음:", int(D.c_cmd.isna().sum()))
print("묶음별: n / 첫 파지 성공률 / c_cmd 중앙 / frac50 중앙 / xy 중앙(cm) / dz 중앙(cm) / y 중앙 / pred 중앙")
print(D.groupby("family").agg(n=("grasp", "size"), grasp=("grasp", "mean"), c=("c_cmd", "median"), f=("frac50", "median"), xy=("xy", lambda v: v.median() * 100), dz=("dz", lambda v: v.median() * 100), y=("y", "median"), pred=("pred", "median")).round(3).to_string())
# ---- 상태 고정효과 상관 ----
for c in ["c_cmd", "frac50", "xy", "dz", "grasp", "y", "pred"]: D[c + "_w"] = D[c] - D.groupby("order")[c].transform("mean")
def corr(a, b, df):
    m = df[[a, b]].dropna(); return spearmanr(m[a], m[b])[0], len(m)
print("\n[상관: 전체 / 같은 상태 안(상태 평균 제거)] Spearman")
for a in ["c_cmd", "frac50", "xy", "dz", "grasp"]:
    for b in ["y", "pred"]:
        r1, n1 = corr(a, b, D); r2, n2 = corr(a + "_w", b + "_w", D); print(f"  {a:7s} vs {b:4s}: 전체 {r1:+.3f} | 상태 안 {r2:+.3f} (n={n2})")
print("  y vs pred: 전체 %+.3f | 상태 안 %+.3f" % (corr("y", "pred", D)[0], corr("y_w", "pred_w", D)[0]))
# ---- 성공·실패를 고정했을 때 닫힘 시점과 점수 (기존 예측기 편향 여부) ----
print("\n[파지 결과를 고정한 상태 안 상관: 닫힘 명령 비율(frac50) vs 점수]")
for gv, nm in ((1, "성공만"), (0, "실패만")):
    x = D[D.grasp == gv].copy()
    for c in ["frac50", "c_cmd", "y", "pred"]: x[c + "_w2"] = x[c] - x.groupby("order")[c].transform("mean")
    print(f"  {nm}: frac50~y {corr('frac50_w2', 'y_w2', x)[0]:+.3f} | frac50~pred {corr('frac50_w2', 'pred_w2', x)[0]:+.3f} | c_cmd~y {corr('c_cmd_w2', 'y_w2', x)[0]:+.3f} | c_cmd~pred {corr('c_cmd_w2', 'pred_w2', x)[0]:+.3f} (n={len(x)})")
# ---- 상태 고정효과 회귀: y, pred ~ grasp + frac50 + xy ----
def fe_ols(yname, X):
    m = D[[yname] + X + ["order"]].dropna().copy()
    for c in [yname] + X: m[c] = m[c] - m.groupby("order")[c].transform("mean")
    A = m[X].values; b = np.linalg.lstsq(A, m[yname].values, rcond=None)[0]; return dict(zip(X, np.round(b, 3))), len(m)
print("\n[상태 고정효과 선형회귀 계수] (frac50: 0->1 = 50스텝 모두 닫힘 명령, xy·dz 단위 m)")
for yn in ("y", "pred"): print(f"  {yn:4s} ~ grasp + frac50 + xy + dz : {fe_ols(yn, ['grasp', 'frac50', 'xy', 'dz'])}")
# ---- 기존 예측기 자체: 빈손(닫았지만 실패) vs 닫힘없음 vs 정상파지 ----
print("\n[기존 예측기 점수 (상태 안 편차 y_w, own 기준 닫힘 전/후)] 결과 라벨별 중앙값")
D["lab"] = D.result.str.replace(r"\(.*\)", "", regex=True)
print(D.groupby("lab").agg(n=("y", "size"), y_w=("y_w", "median"), pred_w=("pred_w", "median"), y_pre=("y_pre", "median"), y_post=("y_post", "median"), frac50=("frac50", "median")).round(3).to_string())
# ---- 같은 상태 안 쌍 비교 1~4 ----
pairs = {k: [] for k in ("early_succ_vs_early_fail", "late_succ_vs_late_fail", "same_time_diff_pos", "same_pos_diff_time")}
for o, x in D.groupby("order"):
    x = x.dropna(subset=["c_cmd", "xy", "y", "pred"]); med = x.c_cmd.median(); a = x.to_dict("records")
    for i in range(len(a)):
        for j in range(len(a)):
            if i == j: continue
            p, q = a[i], a[j]
            if p["grasp"] == 1 and q["grasp"] == 0 and p["c_cmd"] <= med and q["c_cmd"] <= med: pairs["early_succ_vs_early_fail"].append((p, q))
            if p["grasp"] == 1 and q["grasp"] == 0 and p["c_cmd"] > med and q["c_cmd"] > med: pairs["late_succ_vs_late_fail"].append((p, q))
            if i < j and abs(p["c_cmd"] - q["c_cmd"]) <= 2 and abs(p["xy"] - q["xy"]) >= 0.03:
                pp, qq = (p, q) if p["xy"] < q["xy"] else (q, p); pairs["same_time_diff_pos"].append((pp, qq))
            if i < j and abs(p["xy"] - q["xy"]) <= 0.01 and abs(p["c_cmd"] - q["c_cmd"]) >= 8:
                pp, qq = (p, q) if p["c_cmd"] < q["c_cmd"] else (q, p); pairs["same_pos_diff_time"].append((pp, qq))
print("\n[같은 상태 안 쌍 비교] Δ = 앞쪽 − 뒤쪽 (앞쪽: 1·2=성공 행동, 3=수평 오차 작은 행동, 4=일찍 닫은 행동)")
for k, v in pairs.items():
    if not v: print(f"  {k}: 쌍 없음"); continue
    dy = np.array([p["y"] - q["y"] for p, q in v]); dp = np.array([p["pred"] - q["pred"] for p, q in v]); dg = np.array([p["grasp"] - q["grasp"] for p, q in v])
    print(f"  {k}: 쌍 {len(v)} (상태 {len({p['order'] for p, _ in v})}) | Δy 중앙 {np.median(dy):+.3f} (음수 비율 {np.mean(dy < 0):.2f}) | Δpred 중앙 {np.median(dp):+.3f} (음수 {np.mean(dp < 0):.2f}) | Δ첫파지 평균 {dg.mean():+.2f}"
          + (f" | 묶음 조합 상위 {pd.Series([p['family'] + '/' + q['family'] for p, q in v]).value_counts().head(3).to_dict()}"))
# ---- 생성 방식별: 실패 롤아웃만, 닫힘 비율과 점수 ----
print("\n[생성 방식별, 첫 파지 실패 롤아웃만: 상태 안 frac50 vs y / pred Spearman]")
for f_, x in D[D.grasp == 0].groupby("family"):
    print(f"  {f_:10s} n={len(x)} frac50 중앙 {x.frac50.median():.2f} | frac50_w~y_w {corr('frac50_w', 'y_w', x)[0]:+.3f} | frac50_w~pred_w {corr('frac50_w', 'pred_w', x)[0]:+.3f}")
