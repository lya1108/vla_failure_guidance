"""지름길 학습 가설 검증 (롤아웃·학습 없음): 같은 상태·같은 기본 청크에서 그리퍼/위치만 바꿨을 때 Predictor 예측 점수 변화. 119 상태.
기본 청크 = 분기 시점 기본 π0.5 청크(기반 데이터 actions[k], 환경 단위). 모델 = 그 상태 과제의 LOTO 2차 모델(mean_all_mse).
변형(학습 데이터 범위 안): 그리퍼 열/닫 ±1, 닫힘 시작 s∈{0,5,...,45}·닫지 않음 / 기본 닫힘 시점 ±5·±10 / 위치(xyz 중 수평 xy) 50 스텝 전체에 0.1·0.25 를
  물체 쪽·반대쪽·무작위 수평 4방향으로 더함(학습 데이터 '살짝 흔든 행동'과 같은 크기). 물체 방향은 분석용 시뮬레이터 위치(예측기 입력 아님).
손 위치 적절성: 기본 π0.5 가 닫은 순간 수평 오차(analysis_guidance_cases per_state.csv base_close_off_xy) <3cm 적절 / >8cm 부적절.
※ Predictor 반응일 뿐, 실제 성공 여부를 검증한 것이 아님."""
import sys, json, numpy as np, pandas as pd, torch
from pathlib import Path
FG_ROOT = Path(__file__).resolve().parents[1]  # 저장소의 failure_guidance/ (데이터·결과 폴더도 여기 아래에 둔다)
SR = FG_ROOT; sys.path.insert(0, str(SR))
import tc_train_v2reg as RG
OUT = SR / "action_dim_ablation/shortcut"; OUT.mkdir(parents=True, exist_ok=True)
P = pd.read_csv(SR / "results_tc/state_pool.csv").set_index("order"); st = json.load(open(SR / "results_cf_full/full/states.json"))
PS = pd.read_csv(SR / "analysis_guidance_cases/per_state.csv").set_index("order"); models = {}
def model(tn):
    if tn not in models:
        ck = torch.load(SR / f"results_cf_train/model_mean_all_mse_{tn.replace('/', '_')}.pt", map_location="cuda"); net = RG.Net(ck["d"]).cuda(); net.load_state_dict(ck["state"]); net.eval()
        models[tn] = (net, {k: v.float().cuda() for k, v in ck["prm"].items()}, ck["ym"], ck["ys"])
    return models[tn]
rows = []
for o in st:
    p = P.loc[o]; suite, tid = p.task.split("/")[0], int(p.task.split("/t")[1]); k = int(p.k); t0 = 10 * k
    z = np.load(SR / "data" / p.src / f"{suite}_t{tid}_i{int(p.init)}.npz"); ch = z["actions"][k].astype(np.float32); names = [str(x) for x in z["object_names"]]; tgt = str(z["goal_objects"][0]); oi = names.index(tgt) if tgt in names else 0
    rel = z["obj_pos"][t0 - 1, oi] - z["eef"][t0 - 1]; hdir = rel[:2] / (np.linalg.norm(rel[:2]) + 1e-9)
    net, m, ym, ys = model(p.task); zp = ((torch.tensor(np.load(SR / f"results_tc_prefix/full/o{o:03d}.npz")["agg6144"], device="cuda") - m["pm"]) / m["ps"]) @ m["V"].T
    def score(chs):
        a = torch.tensor(np.stack(chs), device="cuda"); x = torch.cat([zp.expand(len(chs), -1), a.reshape(len(chs), -1)], 1)
        with torch.no_grad(): return (net((x - m["xm"]) / m["xs"]) * ys + ym).cpu().numpy()
    V, names_v = [ch], ["base"]
    for s in list(range(0, 50, 5)) + [None]:
        c = ch.copy(); c[:, 6] = -1.0
        if s is not None: c[s:, 6] = 1.0
        V.append(c); names_v.append(f"close_at_{s}" if s is not None else "never_close")
    ci = int(np.argmax(ch[:, 6] > 0)) if (ch[:, 6] > 0).any() else None
    for dlt in (-10, -5, 5, 10):
        if ci is None: continue
        c = ch.copy(); c[:, 6] = -1.0; c[max(0, ci + dlt):, 6] = 1.0; V.append(c); names_v.append(f"shift_{dlt:+d}")
    rng = np.random.default_rng(o)
    for eps in (0.1, 0.25):
        for nm, d in [("toward", hdir), ("away", -hdir)] + [(f"rand{i}", (lambda v: v / np.linalg.norm(v))(rng.standard_normal(2))) for i in range(4)]:
            c = ch.copy(); c[:, :2] += eps * d; V.append(c); names_v.append(f"pos_{nm}_{eps}")
    sc = score(V); b = sc[0]
    rows.append(dict(order=o, task=p.task, base_score=float(b), base_close_idx=ci, base_close_off_xy=float(PS.loc[o, "base_close_off_xy"]) if o in PS.index else np.nan,
                     **{n: float(v - b) for n, v in zip(names_v[1:], sc[1:])}))
D = pd.DataFrame(rows); D.to_csv(OUT / "shortcut_scores.csv", index=False)
D["fit"] = np.where(D.base_close_off_xy < 0.03, "적절(<3cm)", np.where(D.base_close_off_xy > 0.08, "부적절(>8cm)", "중간"))
cl = [c for c in D if c.startswith("close_at_")] + ["never_close"]
print(f"상태 {len(D)} | 손 위치 적절성: {D.fit.value_counts().to_dict()}")
print("\n[그리퍼 닫힘 시작 시점별 예측 점수 변화 (기본 대비, 중앙값; 음수 = 덜 위험하다고 예측)]"); print(D.groupby("fit")[cl].median().T.round(3).to_string())
print("\n전체:", D[cl].median().round(3).to_dict())
print("\n[기본 닫힘 시점 이동]"); print(D[[c for c in D if c.startswith("shift_")]].median().round(3).to_dict(), "| 기본 청크 안에서 닫는 상태", int(D.base_close_idx.notna().sum()))
pc = [c for c in D if c.startswith("pos_")]
print("\n[위치만 변경 (0.1/0.25, 50스텝 전체)] 중앙값:"); print(D.groupby("fit")[pc].median().T.round(3).to_string())
early = D[["close_at_0", "close_at_5", "close_at_10"]].mean(1); posabs = D[[c for c in pc if c.endswith("0.25")]].abs().mean(1)
print(f"\n'일찍 닫기(0~10스텝)' 평균 변화 중앙값 {early.median():+.3f}, 음수 비율 {(early < 0).mean():.3f} | 부적절 상태만 {early[D.fit == '부적절(>8cm)'].median():+.3f} (음수 {(early[D.fit == '부적절(>8cm)'] < 0).mean():.3f})")
print(f"위치 변경(0.25) 평균 |변화| 중앙값 {posabs.median():.3f} vs 그리퍼 일찍 닫기 |변화| 중앙값 {early.abs().median():.3f}")
print(f"물체 쪽 이동(0.25) 이 반대쪽보다 점수가 낮은 비율 {(D['pos_toward_0.25'] < D['pos_away_0.25']).mean():.3f}")
