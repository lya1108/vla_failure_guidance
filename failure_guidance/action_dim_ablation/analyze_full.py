"""119 상태 확장 분석: 28 파일럿(out/pilot, 같은 코드·조건 재사용) + 91 신규(out/full91). 핵심 8 조건.
주 비교(사전 지정): A_pos vs RA_pos, A_pos+rot vs RA_pos+rot, B_pos vs RB_pos — 첫 파지·과제 성공 각각, 상태 짝 McNemar 정확 검정,
  상태 단위 부트스트랩 95% CI(차이), Holm 보정(결과 지표별 3 비교, 그리고 6 검정 전체). 보조: 각 조건 vs 기본·A_full.
집합: 전체 119 / 파일럿 28 / 신규 91 (따로 보고). 닫힘 = first_anchor, 위치 오차 = 그 직후 eef−물체."""
import json, numpy as np, pandas as pd
from pathlib import Path
FG_ROOT = Path(__file__).resolve().parents[1]  # 저장소의 failure_guidance/ (데이터·결과 폴더도 여기 아래에 둔다)
from scipy.stats import binomtest
B = (FG_ROOT / "action_dim_ablation"); rng = np.random.default_rng(0)
CONDS = ["base", "A_full", "A_pos", "RA_pos", "A_pos+rot", "RA_pos+rot", "B_pos", "RB_pos"]; PAIRS = [("A_pos", "RA_pos"), ("A_pos+rot", "RA_pos+rot"), ("B_pos", "RB_pos")]
PILOT = [0, 96, 114, 144, 167, 168, 269, 16, 29, 98, 102, 125, 153, 170, 177, 183, 188, 233, 235, 251, 258, 36, 45, 256, 90, 145, 180, 285]
def fa(g):
    for t in range(len(g)):
        if g[t] > 0 and (g[t - 1] if t > 0 else -1.0) <= 0 and len(g) - t >= 5 and all(x > 0 for x in g[t:t + 5]): return t
    return None
rows = []
for tag in ("pilot", "full91"):
    S = pd.read_csv(B / f"out/{tag}/summary.csv"); S = S[S.cond.isin(CONDS)]
    for o, x in S.groupby("order"):
        z = np.load(B / f"out/{tag}/o{o:03d}.npz", allow_pickle=True)
        for _, r in x.iterrows():
            c = r.cond; e, ob = z[f"{c}|eef"], z[f"{c}|obj"]; t = fa(list(z[f"{c}|gcmd"])); d = dict(r)
            if t is not None and t + 1 < len(e): rel = e[t + 1] - ob[t + 1]; d.update(close_xy=float(np.linalg.norm(rel[:2])), close_dz=float(rel[2]))
            d["set"] = "파일럿28" if o in PILOT else "신규91"; rows.append(d)
D = pd.DataFrame(rows); D["lab"] = D.result.str.replace(r"\(.*\)", "", regex=True); D.to_csv(B / "analysis/full119_rows.csv", index=False)
OLD = {(r["order"], r["cond"]): r for r in map(json.loads, open(str(FG_ROOT / "results_tc_guidance_mix/cf_mean_119/results.jsonl")))}
for c, oc in (("base", "base"), ("A_full", "g32")):
    x = D[D.cond == c]; ok = [r.result == OLD[(r.order, oc)]["result"] for _, r in x.iterrows()]; print(f"재현 {c} vs 기존 cf_mean_119: 첫 파지 라벨 일치 {sum(ok)}/{len(ok)}")
def table(df, name):
    n = df.order.nunique(); print(f"\n===== {name} ({n} 상태) =====")
    T = df.groupby("cond").agg(첫파지=("grasp", "mean"), 과제=("success", "mean"), 빈손=("lab", lambda v: (v == "빈손").mean()), 닫힘없음=("lab", lambda v: (v == "닫힘없음").mean()),
                               닫힘시점=("anchor", "median"), 수평오차cm=("close_xy", lambda v: v.median() * 100), 수직오차cm=("close_dz", lambda v: v.median() * 100)).reindex(CONDS)
    T.insert(0, "첫파지_n", df.groupby("cond").grasp.sum().reindex(CONDS)); T.insert(2, "과제_n", df.groupby("cond").success.sum().reindex(CONDS)); print(T.round(3).to_string())
    out = []
    for g, r in PAIRS + [(c, "base") for c in CONDS[1:]] + [(c, "A_full") for c in ["A_pos", "A_pos+rot", "B_pos"]]:
        a = df[df.cond == g].set_index("order"); b = df[df.cond == r].set_index("order").reindex(a.index)
        for met in ("grasp", "success"):
            x, y = a[met].astype(int).values, b[met].astype(int).values; d = x - y; n10, n01 = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
            bs = rng.choice(d, (5000, len(d))).mean(1); p = binomtest(n10, n10 + n01).pvalue if n10 + n01 else 1.0
            out.append(dict(비교=f"{g} vs {r}", 지표={"grasp": "첫파지", "success": "과제"}[met], 차이=d.mean(), CI_lo=np.percentile(bs, 2.5), CI_hi=np.percentile(bs, 97.5), 앞만성공=n10, 뒤만성공=n01, p=p, 주비교=(g, r) in PAIRS))
    O = pd.DataFrame(out)
    for scope, m in (("지표별", None), ("6검정", "all")):
        sub = O[O.주비교].copy(); grp = [sub] if m else [sub[sub.지표 == k] for k in ("첫파지", "과제")]
        for gdf in grp:
            gdf = gdf.sort_values("p"); mx = 0
            for i, (ix, r) in enumerate(gdf.iterrows()): mx = max(mx, min(1, (len(gdf) - i) * r.p)); O.loc[ix, f"Holm_{scope}"] = mx
    print("\n[짝 비교: 차이(앞−뒤) [95% CI], 앞만/뒤만 성공, McNemar p, Holm]"); print(O.round(3).to_string(index=False)); return T, O
T1, O1 = table(D, "전체 119"); T2, O2 = table(D[D.set == "신규91"], "신규 91"); T3, O3 = table(D[D.set == "파일럿28"], "파일럿 28")
for nm, O in (("119", O1), ("91", O2), ("28", O3)): O.to_csv(B / f"analysis/full_pairs_{nm}.csv", index=False)
print("\n[과제별 첫 파지 성공 수 / 상태 수 (전체 119)]"); print(D.pivot_table(index="task", columns="cond", values="grasp", aggfunc="sum").reindex(columns=CONDS).assign(n=D.groupby("task").order.nunique()).to_string())
print("\n[과제별 과제 성공 수]"); print(D.pivot_table(index="task", columns="cond", values="success", aggfunc="sum").reindex(columns=CONDS).to_string())
F = D[D.cond == "A_full"].set_index("order").grasp
print("\n[A_full 대비 첫 파지 전환 (전체 119)]")
for c in CONDS:
    if c == "A_full": continue
    x = D[D.cond == c].set_index("order").grasp.reindex(F.index); print(f"  {c:11s} Full실패→성공 {int(((~F) & x).sum())} | Full성공→실패 {int((F & ~x).sum())}")
