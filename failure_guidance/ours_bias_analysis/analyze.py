"""기존 실패 예측기(Ours/base failure predictor)의 그리퍼 닫힘 편향 원인 분석. 학습·롤아웃 없음, 저장 데이터와 저장 헤드만. 출력 ours_bias_analysis/*.csv.
A) 1,000 에피소드(stage2_A+stage3_A): 호출 시점별 그리퍼 상태(opening<0.04 = 닫힘), 목표 물체 파지 중(touch & ~support) 여부, 에피소드 라벨, LOTO 점수(loto1000_scores.csv).
   첫 닫힘(실행 그리퍼 명령의 first_anchor) 결과 = judge2(정상파지/빈손/접촉만/...), 첫 닫힘 기준 호출 정렬.
B) 2차 데이터 3,094 롤아웃: 호출별 Ours 점수(자기 과제 헤드 own_scores)를 닫힘 전/직후 첫 호출/이후로 나눔. 타깃(롤아웃 평균)의 닫힘 편향을 구간별로 분해.
C) latent 방향: Ours 헤드 W 와 '닫힘−열림', '파지 중−빈손 닫힘' 클래스 평균 차 방향의 코사인(학습 없음)."""
import json, sys, numpy as np, pandas as pd
from pathlib import Path
FG_ROOT = Path(__file__).resolve().parents[1]  # 저장소의 failure_guidance/ (데이터·결과 폴더도 여기 아래에 둔다)
from scipy.stats import spearmanr, mannwhitneyu
SR = FG_ROOT; sys.path.insert(0, str(SR)); OUT = SR / "ours_bias_analysis"
import pilot_bon2 as P2
LO = pd.read_csv(SR / "results_diag/loto1000_scores.csv"); H = np.load(SR / "results_tc/ours_loto_heads.npz", allow_pickle=True)["heads"].item()
rows, eps, LAT = [], [], {}
for src in ("stage2_A", "stage3_A"):
    for l in (SR / "data" / src / "episodes.jsonl").read_text().splitlines():
        if not l.strip(): continue
        r = json.loads(l); z = np.load(SR / "data" / src / r["npz"]); tn = f"{r['suite']}/t{r['task']}"
        op, T, Sup, cs, A = z["opening"], z["obj_touch"], z["obj_support"], z["call_step"], z["actions"]; names = [str(x) for x in z["object_names"]]
        gidx = [names.index(g) for g in [str(x) for x in z["goal_objects"]] if g in names] or list(range(T.shape[1]))
        hold = (T[:, gidx] & ~Sup[:, gidx]).any(1); anytouch = T.any(1)
        g = np.concatenate([A[k, :10, 6] for k in range(len(A))])[: r["n_steps"]]; fa = P2.first_anchor(list(g))
        res, tc = P2.judge2(g, T, T & ~Sup); sc = LO[(LO.task == tn) & (LO.init == r["init"]) & (LO.src == src)].sort_values("k").score.values
        eps.append(dict(src=src, task=tn, init=r["init"], success=int(r["success"]), first=res, anchor=fa, n_calls=len(cs)))
        for k, t in enumerate(cs):
            i = max(int(t) - 1, 0)
            rows.append(dict(src=src, task=tn, init=r["init"], k=k, t=int(t), success=int(r["success"]), score=float(sc[k]) if k < len(sc) else np.nan, closed=bool(op[i] < 0.04), hold=bool(hold[i]),
                             touch=bool(anytouch[i]), first=res, rel=(int(t) - fa) if fa is not None else np.nan, frac_t=int(t) / r["n_steps"]))
        LAT[(src, tn, r["init"])] = z["suf_mean"].astype(np.float32)
C = pd.DataFrame(rows); E = pd.DataFrame(eps); C.to_csv(OUT / "calls.csv", index=False); E.to_csv(OUT / "episodes.csv", index=False)
C["state"] = np.where(~C.closed, "열림", np.where(C.hold, "닫힘·파지 중", "닫힘·빈손/기타"))
print(f"에피소드 {len(E)} (성공 {E.success.sum()}), 호출 {len(C)}")
print("\n[1] 호출 상태 분포 (에피소드 라벨별 비율)"); print(pd.crosstab(C.success.map({1: "성공 에피소드", 0: "실패 에피소드"}), C.state, normalize="index").round(3).to_string())
print("  호출 수:", pd.crosstab(C.success, C.state).to_dict())
print("  첫 닫힘 결과 x 에피소드 라벨:"); print(pd.crosstab(E["first"], E.success).to_string())
print("\n[5] 상태별 '성공' 라벨 비율 (= 학습 시 이 상태가 받은 라벨의 평균) | 같은 과제·비슷한 진행 시점(20스텝 구간) 안에서 열림 대비 차이")
C["tbin"] = (C.t // 20) * 20; C["succ_w"] = C.success - C.groupby(["task", "tbin"]).success.transform("mean"); C["score_w"] = C.score - C.groupby(["task", "tbin"]).score.transform("mean")
print(C.groupby("state").agg(n=("success", "size"), 성공라벨비율=("success", "mean"), 성공라벨_과제시점보정=("succ_w", "mean"), 점수=("score", "median"), 점수_과제시점보정=("score_w", "median")).round(3).to_string())
print("\n[4] 같은 과제·시점 구간에서 상태 x 에피소드 결과별 점수(과제·시점 평균 대비, 중앙값)"); print(C.pivot_table(index="state", columns="success", values="score_w", aggfunc="median").round(3).to_string())
print("\n[2·3] 첫 닫힘 기준 정렬: 닫힘 직전 호출 vs 직후 호출 점수 (같은 에피소드 짝)")
out = []
for (src, tn, init), x in C.groupby(["src", "task", "init"]):
    x = x.dropna(subset=["rel"]); b = x[x.rel <= 0]; a = x[x.rel > 0]
    if len(b) and len(a):
        out.append(dict(first=x["first"].iloc[0], success=x.success.iloc[0], pre=b.score.iloc[-1], post1=a.score.iloc[0], post_mean=a.score.mean(), pre_mean=b.score.mean(),
                        post_hold=bool(a.hold.iloc[0]), post_closed=bool(a.closed.iloc[0])))
Q = pd.DataFrame(out); Q["d1"] = Q.post1 - Q.pre; Q["dm"] = Q.post_mean - Q.pre_mean; Q["lab"] = Q["first"].str.replace(r"\(.*\)", "", regex=True)
print(Q.groupby(["lab", "success"]).agg(n=("d1", "size"), 직전=("pre", "median"), 직후=("post1", "median"), 변화_직후=("d1", "median"), 감소비율=("d1", lambda v: (v < 0).mean()), 변화_평균=("dm", "median")).round(3).to_string())
Q.to_csv(OUT / "close_aligned.csv", index=False)
print("\n  첫 닫힘 기준 상대 호출별 점수 중앙값 (정상파지 / 빈손):")
for lab in ("정상파지", "빈손"):
    x = C[C["first"].str.startswith(lab) & C.rel.notna()].copy(); x["rb"] = (x.rel // 10).clip(-4, 6)
    print(f"   {lab}: " + " ".join(f"{int(k)*10:+d}:{v:+.2f}" for k, v in x.groupby("rb").score.median().items()))
# ---- C) latent 방향 ----
print("\n[6] latent 방향 분석 (학습 없음): Ours 헤드 W 와 클래스 평균 차 방향의 코사인 (헤드별 표준화 공간, 20 헤드 평균)")
X = []; keys = []
for (src, tn, init), x in C.groupby(["src", "task", "init"]): L = LAT[(src, tn, init)]; X.append(L[x.k.values]); keys.append(x.index.values)
X = np.concatenate(X); idx = np.concatenate(keys); CC = C.loc[idx].reset_index(drop=True)
cos = []
for tn, h in H.items():
    Z = (X - h["mu"]) / h["sd"]; w = h["W"] / np.linalg.norm(h["W"])
    def dirv(m1, m0): v = Z[m1].mean(0) - Z[m0].mean(0); return v / np.linalg.norm(v)
    cos.append(dict(head=tn, closed_vs_open=float(w @ dirv(CC.closed.values, ~CC.closed.values)), hold_vs_emptyclosed=float(w @ dirv((CC.state == "닫힘·파지 중").values, (CC.state == "닫힘·빈손/기타").values)),
                    succ_vs_fail=float(w @ dirv(CC.success.values == 1, CC.success.values == 0)),
                    emptyclosed_vs_open=float(w @ dirv((CC.state == "닫힘·빈손/기타").values, (CC.state == "열림").values))))
K = pd.DataFrame(cos); print(K.drop(columns="head").agg(["mean", "std"]).round(3).to_string())
print("  (음수 = 그 방향으로 갈수록 Ours 점수 감소 = 덜 위험)")
from sklearn.metrics import roc_auc_score
print("  Ours LOTO 점수로 구분 AUROC: 열림 vs 닫힘·빈손 %.3f | 닫힘·빈손 vs 닫힘·파지 중 %.3f | 실패 vs 성공 에피소드 %.3f" % (
    roc_auc_score((C[C.state != "닫힘·파지 중"].state == "열림").astype(int), C[C.state != "닫힘·파지 중"].score),
    roc_auc_score((C[C.state != "열림"].state == "닫힘·빈손/기타").astype(int), C[C.state != "열림"].score), roc_auc_score(1 - C.success, C.score)))
# ---- B) 2차 데이터 3,094 롤아웃 ----
print("\n[B] 2차 데이터: 호출별 Ours 점수를 닫힘 전 / 직후 첫 호출 / 이후로 분해")
R = pd.DataFrame([json.loads(l) for l in open(SR / "results_cf_full/full/results.jsonl")]); br = []
for _, r in R.iterrows():
    ct = np.array(r.call_t); s = np.array(r.own_scores)
    if not len(s): continue
    rel = ct - (ct[0] - 10); tc = r.t_close; lab = r.result.split("(")[0]
    pre = s[rel <= tc] if tc is not None else s; post = s[rel > tc] if tc is not None else np.array([])
    br.append(dict(order=r.order, key=r.alpha, family=r.family, lab=lab, grasp=int(r.grasp), mean=s.mean(), pre=pre.mean() if len(pre) else np.nan, post1=post[0] if len(post) else np.nan,
                   post_rest=post[1:].mean() if len(post) > 1 else np.nan, n_pre=len(pre), n_post=len(post)))
Bd = pd.DataFrame(br); Bd.to_csv(OUT / "cf_split.csv", index=False)
print(Bd.groupby("lab").agg(n=("mean", "size"), 닫힘전=("pre", "median"), 직후첫호출=("post1", "median"), 이후=("post_rest", "median"), 롤아웃평균=("mean", "median"), 닫힌후호출비율=("n_post", lambda v: v.sum())).round(3).to_string())
Bd["post_frac"] = Bd.n_post / (Bd.n_pre + Bd.n_post)
RO = pd.read_csv(SR / "action_dim_ablation/shortcut_data/rollouts.csv")[["order", "key", "frac50", "grasp"]]
Bd2 = Bd.merge(RO, on=["order", "key"], suffixes=("", "_r"))
for c in ["mean", "pre", "post1", "post_rest", "frac50"]: Bd2[c + "_w"] = Bd2[c] - Bd2.groupby("order")[c].transform("mean")
print("\n  같은 상태 안, 실패 롤아웃만: 닫힘 명령 비율(frac50) vs 구간별 점수 Spearman")
f = Bd2[Bd2.grasp == 0]
for c in ["pre", "post1", "post_rest", "mean"]:
    m = f[[c + "_w", "frac50_w"]].dropna(); print(f"   frac50 ~ {c:9s}: {spearmanr(m.frac50_w, m[c + '_w'])[0]:+.3f} (n={len(m)})")
