"""analyze_failures.py 출력으로 표·그림 생성. 표는 results/*.csv, 그림은 results/fig_*.png, 요약은 results/report.txt."""
import json
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from pathlib import Path
FG_ROOT = Path(__file__).resolve().parents[1]  # 저장소의 failure_guidance/ (데이터·결과 폴더도 여기 아래에 둔다)
R = (FG_ROOT / "failure_taxonomy/results"); fm.fontManager.addfont("/usr/share/fonts/truetype/nanum/NanumSquareR.ttf")
plt.rcParams.update({"font.family": "NanumSquare", "axes.unicode_minus": False, "font.size": 9})
E = pd.read_csv(R / "episodes.csv"); A = pd.read_csv(R / "attempts.csv"); F = E[~E.success].copy(); out = []
P = lambda *a: out.append(" ".join(str(x) for x in a))
P(f"에피소드 {len(E)}, 성공 {E.success.sum()} ({E.success.mean():.1%}), 실패 {len(F)}")
# T1 최종 상태 범주
t1 = F.groupby(["category", "sub"], dropna=False).size().rename("n").reset_index(); t1["실패 중 비율"] = t1.n / len(F); t1["전체 중 비율"] = t1.n / len(E)
t1.to_csv(R / "t1_final_category.csv", index=False); P("\n[T1 최종 상태 범주]"); P(t1.to_string(index=False))
# T2 과제별
cats = sorted(F.category.unique()); t2 = E.groupby("task").agg(n=("success", "size"), 성공률=("success", "mean"), 종류=("kind", "first"))
for c in cats: t2[c[:2]] = F[F.category == c].groupby("task").size()
t2 = t2.fillna(0); t2.to_csv(R / "t2_per_task.csv"); P("\n[T2 과제별 (실패 범주 개수)]"); P(t2.to_string())
# T3 첫 실패 사건의 단계와 사건
t3 = F.groupby(["first_phase", "first_event"]).size().rename("n").reset_index(); t3["실패 중 비율"] = t3.n / len(F); t3.to_csv(R / "t3_first_event.csv", index=False)
P("\n[T3 첫 번째로 관측된 실패 사건]"); P(t3.to_string(index=False))
# T4 사건 빈도(다중 라벨): 실패/성공 에피소드에서 사건이 있었던 에피소드 수와 총 발생 수
EV = ["첫파지전_빈손", "첫파지전_접촉만", "닫힘없음", "재시도_빈손", "재시도_접촉만", "닫는중이탈", "비목표물체파지", "운반중떨어뜨림", "잘못놓음", "쥔채종료", "목표물체넘어짐", "관절한계", "비목표물체접촉"]
evs = E.events.apply(json.loads); t4 = []
for k in EV:
    has = evs.apply(lambda d: d.get(k, 0)); t4.append(dict(사건=k, 실패ep수=int((has[~E.success] > 0).sum()), 실패ep비율=float((has[~E.success] > 0).mean()), 성공ep수=int((has[E.success] > 0).sum()), 성공ep비율=float((has[E.success] > 0).mean()), 총발생=int(has.sum())))
t4 = pd.DataFrame(t4); t4.to_csv(R / "t4_event_frequency.csv", index=False); P("\n[T4 사건 빈도(에피소드당 다중 라벨)]"); P(t4.to_string(index=False))
# T5 다중 실패: 실패 에피소드당 서로 다른 실패 사건 종류 수 (넘어짐·관절한계·비목표접촉 제외한 단계 사건)
STAGE = EV[:10]; F["n_types"] = evs[~E.success].apply(lambda d: sum(1 for k in STAGE if d.get(k, 0) > 0)); F["n_occ"] = evs[~E.success].apply(lambda d: sum(d.get(k, 0) for k in STAGE))
t5 = F.groupby("n_types").size().rename("ep수").reset_index(); t5.to_csv(R / "t5_multi_failure.csv", index=False); P("\n[T5 실패 에피소드당 단계 사건 종류 수]"); P(t5.to_string(index=False)); P("사건 총 발생 수 중앙값", F.n_occ.median(), "최대", F.n_occ.max())
combo = evs[~E.success].apply(lambda d: " + ".join(k for k in STAGE if d.get(k, 0) > 0) or "(단계 사건 없음)").value_counts().head(12); combo.to_csv(R / "t5_combos.csv"); P(combo.to_string())
co = np.array([[int(((evs[~E.success].apply(lambda d: d.get(a, 0) > 0)) & (evs[~E.success].apply(lambda d: d.get(b, 0) > 0))).sum()) for b in STAGE] for a in STAGE])
# T6 위치 오차: 첫 파지 이전 빈손·접촉만 시도의 닫힘 시점 손–목표물체 수평 오차 (실패 에피소드의 B 범주)
pre = A.merge(E[["task", "init", "category", "sub"]], on=["task", "init"]);
Bfail = F[F.category.str.startswith("B") & F["sub"].isin(["빈손 닫힘만", "접촉했으나 들지 못함"])]
# 기준: 같은 (과제, 목표물체)에서 π0.5 가 목표물체를 실제로 집은 시도(파지성공)의 닫기 시작 수평거리 90번째 백분위수(성공 5회 이상일 때만).
# 물체 원점 기준 거리라 그릇·머그처럼 가장자리·손잡이를 잡는 물체는 정상 파지도 5~8cm 떨어져 있어 고정 임계값(3cm)은 쓰지 않는다.
OKG = A[(A.outcome == "파지성공") & (A.goal_obj == True) & (A.obj == A.tgt)]; REF = OKG.groupby(["task", "tgt"]).dxy.agg(p90=lambda v: v.quantile(0.9), n="size")
REF.to_csv(R / "t6_reference_p90.csv")
def thr(task, tgt):
    try: rr = REF.loc[(task, tgt)]; return rr.p90 if rr.n >= 5 else None
    except KeyError: return None
def pos_type(r):
    x = pre[(pre.task == r.task) & (pre.init == r.init) & pre.outcome.isin(["빈손", "접촉만"])]
    v = [(d > th) for d, th in ((row.dxy, thr(row.task, row.tgt)) for row in x.itertuples()) if th is not None and d == d]
    if not v: return "판별 불가(기준 부족)"
    return "모든 실패 시도가 성공 범위 밖" if all(v) else ("모든 실패 시도가 성공 범위 안" if not any(v) else "혼재")
Bfail = Bfail.assign(pos=Bfail.apply(pos_type, axis=1)); t6 = Bfail.groupby(["sub", "pos"]).size().rename("n").reset_index(); t6.to_csv(R / "t6_position_type.csv", index=False)
P("\n[T6 B(빈손·접촉만) 실패의 위치 오차형 여부]"); P(t6.to_string(index=False))
ok = A[(A.outcome == "파지성공") & (A.goal_obj == True) & (A.obj == A.tgt)]; bad = A[A.outcome.isin(["빈손", "접촉만"])]
bad = bad.assign(th=[thr(t_, g_) for t_, g_ in zip(bad.task, bad.tgt)]); okn = OKG.assign(th=[thr(t_, g_) for t_, g_ in zip(OKG.task, OKG.tgt)])
P("과제·물체별 성공 P90 대비 비율 중앙값: 파지성공", round((okn.dxy / okn.th).median(), 2), "빈손·접촉만", round((bad.dxy / bad.th).median(), 2), "; 성공 범위 밖 비율(빈손·접촉만)", round((bad.dxy > bad.th).mean(), 3), "기준 없는 시도", int(bad.th.isna().sum()))
# T7 Guidance 적합성 (가설): 실패 에피소드 최종 범주 → 필요한 guidance 유형
def gmap(r):
    c, s = r.category, r["sub"] if isinstance(r["sub"], str) else ""
    if c.startswith("A"): return "관절물체 조작 (판별 불가, 다른 guidance)"
    key = s if c.startswith(("B", "D")) else ""
    if c.startswith("E"): key = s.split(" / ")[-1] if " / " in s else s
    if c.startswith("C") or "쥔 채 종료" in key: return "운반·놓기 결정 (다른 guidance)"
    if "빈손" in key or "접촉했으나" in key:
        pt = pos_type(r); return {"모든 실패 시도가 성공 범위 밖": "위치 오차형: 현 Position Guidance 대상(가설)", "모든 실패 시도가 성공 범위 안": "수평 위치는 성공 범위 안 → 높이·자세·닫힘 시점 등 (다른 guidance)",
                                  "혼재": "위치 + 다른 요인 혼재 (부분적)"}.get(pt, "판별 불가")
    if "닫기 시도 없음" in key or "시도 없음" in key: return "접근·정지 (부분적: Position은 첫 닫힘 전 계속 적용되나 닫기 결정은 별도)"
    if "다른 물체" in key: return "목표 식별 (다른 guidance)"
    if "들어올리다" in key or "떨어뜨림" in key: return "파지 안정성 (회전·그리퍼, 다른 guidance)"
    if "잘못된 위치" in key: return "배치 위치 (Position 계열이나 파지 이후·배치 목표로 확장 필요)"
    return "미분류"
F["guidance"] = F.apply(gmap, axis=1); t7 = F.groupby("guidance").size().rename("n").sort_values(ascending=False).reset_index(); t7["실패 중 비율"] = t7.n / len(F)
t7.to_csv(R / "t7_guidance_fit.csv", index=False); P("\n[T7 실패 → 필요한 guidance 유형 (가설)]"); P(t7.to_string(index=False))
F[["task", "init", "category", "sub", "first_phase", "first_event", "guidance", "n_types", "n_occ"]].to_csv(R / "failed_episodes_labeled.csv", index=False)
(R / "report.txt").write_text("\n".join(out)); print("\n".join(out))
# ---------------- 그림
PAL = {"성공": "#9a9893", "A": "#6250d6", "B": "#eb6834", "C": "#eda100", "D": "#2a78d6", "E": "#1baf7a"}
fig, ax = plt.subplots(figsize=(9, 6.5)); tasks = list(t2.index)[::-1]; left = np.zeros(len(tasks))
seg = [("성공", E.groupby("task").success.sum())] + [(c[:1], F[F.category == c].groupby("task").size()) for c in cats]
for (k, s), lab in zip(seg, ["성공"] + cats):
    v = s.reindex(tasks).fillna(0).values; ax.barh(tasks, v, left=left, color=PAL[k], edgecolor="white", label=lab); left += v
ax.set_xlabel("에피소드 수 (과제당 50)"); ax.legend(fontsize=7, loc="lower right", bbox_to_anchor=(1.0, -0.38), ncol=2); ax.set_title("과제별 결과와 실패 최종 상태 범주")
fig.tight_layout(); fig.savefig(R / "fig1_per_task.png", dpi=130); plt.close(fig)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
x = np.arange(len(EV)); ax[0].bar(x - 0.2, t4.실패ep비율, 0.4, color="#eb6834", label=f"실패 에피소드 (n={len(F)})"); ax[0].bar(x + 0.2, t4.성공ep비율, 0.4, color="#9a9893", label=f"성공 에피소드 (n={E.success.sum()})")
ax[0].set_xticks(x, EV, rotation=60, ha="right", fontsize=7); ax[0].set_ylabel("사건이 한 번 이상 있었던 에피소드 비율"); ax[0].legend(fontsize=7); ax[0].set_title("실패 사건 빈도 (다중 라벨)")
ph = F.first_phase.value_counts().sort_index(); ax[1].bar(range(len(ph)), ph.values, color="#2a78d6"); ax[1].set_xticks(range(len(ph)), ph.index, rotation=20, ha="right", fontsize=8)
for i, v in enumerate(ph.values): ax[1].text(i, v + 3, f"{v} ({v / len(F):.0%})", ha="center", fontsize=7)
ax[1].set_title("첫 번째로 관측된 실패 사건의 단계 (실패 589)"); fig.tight_layout(); fig.savefig(R / "fig2_events_phase.png", dpi=130); plt.close(fig)
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
bins = np.linspace(0, 6, 49)
for d, c, l in (((okn.dxy / okn.th).dropna(), "#2a78d6", f"목표물체 파지성공 (n={okn.th.notna().sum()})"), ((bad.dxy / bad.th).dropna(), "#eb6834", f"빈손·접촉만 (n={bad.th.notna().sum()})")):
    ax[0].hist(d.clip(0, 6), bins=bins, color=c, alpha=0.55, density=True, label=l)
ax[0].axvline(1, color="k", lw=0.8, ls="--"); ax[0].set_xlabel("닫기 시작 수평 거리 ÷ 같은 과제·물체 성공 파지의 P90 (6 이상은 6)"); ax[0].set_ylabel("밀도"); ax[0].legend(fontsize=7); ax[0].set_title("파지 시도 결과별 수평 위치 오차 (물체별 기준)")
im = ax[1].imshow(co, cmap="Oranges"); ax[1].set_xticks(range(len(STAGE)), STAGE, rotation=60, ha="right", fontsize=7); ax[1].set_yticks(range(len(STAGE)), STAGE, fontsize=7)
for i in range(len(STAGE)):
    for j_ in range(len(STAGE)): ax[1].text(j_, i, co[i, j_], ha="center", va="center", fontsize=6)
ax[1].set_title("실패 에피소드에서 사건 동시 발생 (에피소드 수)"); fig.tight_layout(); fig.savefig(R / "fig3_offset_cooccur.png", dpi=130); plt.close(fig)
fig, ax = plt.subplots(figsize=(9, 3.8)); ax.barh(t7.guidance[::-1], t7.n[::-1], color="#1baf7a")
for i, (v, p_) in enumerate(zip(t7.n[::-1], t7["실패 중 비율"][::-1])): ax.text(v + 2, i, f"{v} ({p_:.0%})", va="center", fontsize=7)
ax.set_xlabel("실패 에피소드 수"); ax.set_title("실패 최종 상태 → 필요한 guidance 유형 (가설, 규칙 기반)"); fig.tight_layout(); fig.savefig(R / "fig4_guidance_fit.png", dpi=130); plt.close(fig)
