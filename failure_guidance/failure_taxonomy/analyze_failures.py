"""기존 π0.5 1,000 에피소드(stage2_A 360 + stage3_A 640, 20과제 × 50 초기상태)의 실패 유형 분석. 새 롤아웃·학습 없음, 기존 파일 수정 없음.
판별에 쓰는 저장 데이터(에피소드 npz, StateLogger 기록, 매 env 스텝):
  obj_touch (T,N)  그리퍼(손가락/손)가 물체 i 와 접촉        obj_support (T,N)  물체 i 가 다른 물체·바닥에 받쳐짐
  obj_pos (T,N,3), obj_quat (T,N,4), obj_quat0  물체 위치·자세      eef (T,3)  손 위치      opening (T)  손가락 간격
  goal (T,G)  목표 술어 참/거짓 (goal_names 순서)                  joint_margin, wrist  관절 여유
  g (T)  실행한 그리퍼 명령(+1 닫기, −1 열기; results_detect/episodes_cache.pkl, actions 의 실행 10스텝에서 복원된 값)
관절 물체(서랍·스토브·전자레인지 문)는 추적 대상이 아니라 접촉이 없고, 해당 목표는 술어 참/거짓만 있다.
규칙(모두 이 파일에 정의, 임계값은 상단 상수):
  held = touch & ~support (들려 있음)
  파지 시도 = 닫기 명령 구간(열림 뒤 닫기, 5스텝 이상), 시작 직전 아무것도 들고 있지 않음  (pilot_bon2.judge2 와 같은 규칙을 모든 시도에 적용)
    결과: 40스텝 안에 어떤 물체가 3스텝 연속 held → 들어올림. 그 뒤 15스텝 안에 그 물체와 10스텝 연속 접촉 없음 → 닫는중이탈, 아니면 파지성공(물체 기록)
          들어올림 없음: 닫기 5~40스텝 구간 접촉 비율 < 0.2 → 빈손, 아니면 접촉만
  파지 구간 = 물체 o 가 10스텝 이상 연속 held 로 시작, 그 물체와 10스텝 연속 접촉이 없어지는 첫 시점에 끝
    끝 유형: 끝 직전 3스텝 안에 열기 명령 → 놓음(release), 아니면 빠짐(drop, 닫힌 채 잃음). 에피소드 끝까지 접촉 유지 → 쥔채종료
    놓음/빠짐 뒤 20스텝 안(또는 그 시점)에 그 물체의 목표 술어가 참 → 정상배치, 아니면 목표 물체: 잘못놓음(release)/떨어뜨림(drop)
  넘어짐 = 목표 물체의 위쪽 축이 초기 대비 45° 초과(3스텝 연속)   관절한계·비목표접촉 = xattn_detector/conditions.evaluate 기본값(C6, C3)
"""
import json, pickle, sys
from pathlib import Path
FG_ROOT = Path(__file__).resolve().parents[1]  # 저장소의 failure_guidance/ (데이터·결과 폴더도 여기 아래에 둔다)
import numpy as np, pandas as pd
SR = FG_ROOT; OUT = SR / "failure_taxonomy/results"; OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(FG_ROOT.parent / "common")); from conditions import evaluate, quat2up
LIFT_WIN, LIFT_RUN, SLIP_WIN, LOST_RUN, EMPTY_FRAC, HOLD_MIN, REL_WIN, PLACE_WIN, TILT = 40, 3, 15, 10, 0.2, 10, 3, 20, 45.0
POS_THR, Z_THR = 0.03, 0.03   # 위치 오차형 판별 임계(수평 3cm: 반사실 데이터에서 닫힘 수평오차 3cm 초과 시 첫 파지 성공률 ≤16%, nf3 그림 b), 높이 3cm
C = pickle.load(open(SR / "results_detect/episodes_cache.pkl", "rb"))

def runs(b):
    b = np.asarray(b, bool); i = np.flatnonzero(np.diff(np.r_[0, b.astype(int), 0])); return list(zip(i[::2], i[1::2]))

def analyze(j, z, cache):
    names = [str(x) for x in z["object_names"]]; gobj = [str(x) for x in z["goal_objects"]]; gnames = [str(x) for x in z["goal_names"]]
    T_, Sp = z["obj_touch"].astype(bool), z["obj_support"].astype(bool); n = len(T_); H = T_ & ~Sp; g = np.asarray(cache["g"])[:n]; eef = z["eef"]; P = z["obj_pos"]; GL = z["goal"].astype(bool)
    preds = []
    for gi, gn in enumerate(gnames):
        tok = gn.split(); kind = tok[0]; o = tok[1]
        preds.append(dict(gi=gi, kind=kind, obj=o, pp=(kind in ("in", "on") and o in names), oi=names.index(o) if o in names else None))
    pp = [p for p in preds if p["pp"]]; art = [p for p in preds if not p["pp"]]
    goal_of = {p["oi"]: p["gi"] for p in pp}
    # ---- 파지 시도
    att = []; t = 0
    while t < n:
        if g[t] > 0 and (g[t - 1] if t > 0 else -1.0) <= 0:
            en = next((u for u in range(t, n) if g[u] <= 0), n)
            if en - t >= 5 and not (t > 0 and H[t - 1].any()):
                tgt = next((p["oi"] for p in pp if not GL[t, p["gi"]]), pp[0]["oi"] if pp else None)
                rec = dict(t=int(t), obj=None, goal_obj=None, outcome=None)
                if tgt is not None:
                    d = eef[t] - P[t, tgt]; rec.update(tgt=names[tgt], dxy=float(np.linalg.norm(d[:2])), dz=float(d[2]))
                lift = None
                for u in range(t, min(en, t + LIFT_WIN)):
                    if u + LIFT_RUN <= n:
                        hh = np.where(H[u:u + LIFT_RUN].all(0))[0]
                        if len(hh): lift = (u, int(hh[0])); break
                if lift:
                    u, o = lift; lost = next((v for v in range(u, min(u + SLIP_WIN, n - LOST_RUN)) if not T_[v:v + LOST_RUN, o].any()), None)
                    rec.update(outcome="닫는중이탈" if lost is not None else "파지성공", obj=names[o], goal_obj=names[o] in gobj)
                else:
                    tw = T_[t + 5:min(en, t + LIFT_WIN)].any(1); rec.update(outcome="빈손" if len(tw) == 0 or tw.mean() < EMPTY_FRAC else "접촉만")
                att.append(rec)
            t = max(en, t + 1)
        else: t += 1
    # ---- 파지 구간
    holds = []
    for o in range(len(names)):
        s0 = 0
        while True:
            st = next((a for a, b in runs(H[s0:, o]) if b - a >= HOLD_MIN), None)
            if st is None: break
            s = s0 + st; e = next((v for v in range(s, n - LOST_RUN + 1) if not T_[v:v + LOST_RUN, o].any()), None)
            rec = dict(obj=names[o], goal_obj=names[o] in gobj, s=int(s), e=None if e is None else int(e))
            if e is None: rec["end"] = "쥔채종료"
            else:
                rel = bool((g[max(0, e - REL_WIN):e + 1] <= 0).any()); rec["end"] = "놓음" if rel else "빠짐"
                if o in goal_of:
                    ok = bool(GL[e:min(n, e + PLACE_WIN), goal_of[o]].any())
                    rec["result"] = "정상배치" if ok else ("잘못놓음" if rel else "떨어뜨림")
                else: rec["result"] = "비목표물체"
            holds.append(rec)
            if e is None: break
            s0 = e + 1
    holds.sort(key=lambda r: r["s"])
    # ---- 기타 조건
    up0 = {o: quat2up(z["obj_quat0"][names.index(o)]) for o in gobj if o in names}
    tip = {}
    for o, u0 in up0.items():
        i = names.index(o); ang = np.array([np.degrees(np.arccos(np.clip(np.dot(quat2up(q), u0), -1, 1))) for q in z["obj_quat"][:, i]])
        r = [a for a, b in runs(ang > TILT) if b - a >= 3]; tip[o] = (int(r[0]) if r else None, bool(ang[-1] > TILT))
    ep = {k: z[k] for k in ("step", "object_names", "goal_objects", "obj_touch", "obj_support", "opening", "obj_quat", "obj_quat0", "joint_margin", "wrist")}
    _, ons = evaluate(ep)
    return dict(preds=preds, pp=pp, art=art, att=att, holds=holds, tip=tip, onsets=ons, GL_end=GL[-1].tolist(), n=n)

rows, A, Hd = [], [], []
for src in ("stage2_A", "stage3_A"):
    for l in (SR / "data" / src / "episodes.jsonl").read_text().splitlines():
        if not l.strip(): continue
        j = json.loads(l); task = f"{j['suite']}/t{j['task']}"; z = np.load(SR / "data" / src / j["npz"]); r = analyze(j, z, C[(task, j["init"])])
        pp, art = r["pp"], r["art"]; GLe = r["GL_end"]; succ = bool(j["success"])
        kind = "관절만" if not pp else ("혼합" if art else "집어놓기")
        goal_holds = [h for h in r["holds"] if h["goal_obj"]]; att = r["att"]
        first_goal_hold = goal_holds[0]["s"] if goal_holds else None
        # 사건(다중 라벨)
        ev = {}
        def add(k, t): ev.setdefault(k, []).append(t)
        if not att: add("닫힘없음", None)
        for a in att:
            pre = first_goal_hold is None or a["t"] < first_goal_hold
            if a["outcome"] in ("빈손", "접촉만"): add(("첫파지전_" if pre else "재시도_") + a["outcome"], a["t"])
            elif a["outcome"] == "닫는중이탈": add("닫는중이탈", a["t"])
            elif a["outcome"] == "파지성공" and not a["goal_obj"]: add("비목표물체파지", a["t"])
        for h in goal_holds:
            if h["end"] == "쥔채종료" and not succ: add("쥔채종료", h["s"])
            elif h.get("result") == "떨어뜨림": add("운반중떨어뜨림", h["e"])
            elif h.get("result") == "잘못놓음": add("잘못놓음", h["e"])
        for o, (t_, end_) in r["tip"].items():
            if t_ is not None: add("목표물체넘어짐", t_)
        if r["onsets"]["C6_joint_limit"] is not None: add("관절한계", int(r["onsets"]["C6_joint_limit"]))
        if r["onsets"]["C3_nontarget_contact"] is not None: add("비목표물체접촉", int(r["onsets"]["C3_nontarget_contact"]))
        # 최종 상태 범주 (실패 에피소드만)
        cat, sub = None, None
        if not succ:
            pp_true = [GLe[p["gi"]] for p in pp]; art_true = [GLe[p["gi"]] for p in art]
            if kind == "관절만": cat = "A. 관절물체 목표 미달성 (세부 판별 불가)"
            elif pp and all(pp_true) and not all(art_true): cat = "A. 관절물체 목표 미달성 (세부 판별 불가)"; sub = "집어놓기 목표는 달성"
            else:
                rem = [p for p in pp if not GLe[p["gi"]]]
                if any(pp_true): cat = "E. 일부 목표만 달성"
                # 남은 목표 물체 하나(첫 번째)의 이력으로 원인 하위 분류
                p = rem[0] if rem else None; hs = [h for h in r["holds"] if p and h["obj"] == p["obj"]]
                if p is None: c2 = "U. 미분류"
                elif hs and hs[-1]["end"] == "쥔채종료": c2 = "C. 목표물체를 쥔 채 종료 (운반·배치 미완료)"
                elif hs: c2 = "D. 들었으나 놓친 뒤 회복 못함"; sub = {"떨어뜨림": "운반 중 떨어뜨림(닫힌 채)", "잘못놓음": "잘못된 위치에 놓음(열어서)", "정상배치": "배치 후 다시 벗어남"}.get(hs[-1].get("result"), "기타")
                else:
                    c2 = "B. 목표물체를 한 번도 들지 못함"; outs = [a["outcome"] for a in att if a["t"] is not None]
                    if not att: sub = "닫기 시도 없음"
                    elif any(a["outcome"] == "파지성공" and not a["goal_obj"] for a in att): sub = "다른 물체를 집음"
                    elif "닫는중이탈" in outs: sub = "들어올리다 놓침"
                    elif "접촉만" in outs: sub = "접촉했으나 들지 못함"
                    elif "빈손" in outs: sub = "빈손 닫힘만"
                    else: sub = "남은 목표 물체에 대한 파지 시도 없음"
                if cat is None: cat = c2
                else: sub = (c2.split(". ")[1] + (f" / {sub}" if sub else "")) if c2 != "U. 미분류" else sub
        # 첫 실패 사건의 단계 (실패 에피소드)
        PH = {"첫파지전_빈손": "1 첫파지 이전", "첫파지전_접촉만": "1 첫파지 이전", "닫힘없음": "1 첫파지 이전", "닫는중이탈": "2 파지 과정", "비목표물체파지": "2 파지 과정",
              "재시도_빈손": "2 파지 과정", "재시도_접촉만": "2 파지 과정", "운반중떨어뜨림": "3 파지 이후(운반)", "잘못놓음": "4 배치", "쥔채종료": "3 파지 이후(운반)"}
        fe = sorted([(t_ if t_ is not None else -1, k) for k, ts in ev.items() if k in PH for t_ in ts])
        first_phase = PH[fe[0][1]] if fe and not succ else None; fev = fe[0][1] if fe and not succ else None
        if not succ and cat.startswith("A."): first_phase, fev = "5 관절물체 목표(판별 불가)", "관절목표미달성"
        elif not succ and first_phase is None: first_phase, fev = "1 첫파지 이전", "남은목표_시도없음"
        e1 = [a for a in att if a["outcome"] in ("빈손", "접촉만") and (first_goal_hold is None or a["t"] < first_goal_hold)]
        rows.append(dict(src=src, task=task, init=j["init"], success=succ, n_steps=j["n_steps"], kind=kind, category=cat, sub=sub, first_phase=first_phase,
                         first_event=fev, n_events=sum(len(v) for k, v in ev.items() if k in PH), events=json.dumps({k: len(v) for k, v in ev.items()}, ensure_ascii=False),
                         n_attempts=len(att), n_goal_holds=len(goal_holds), first_close_t=att[0]["t"] if att else None, first_close_dxy=att[0].get("dxy") if att else None, first_close_dz=att[0].get("dz") if att else None,
                         first_close_outcome=att[0]["outcome"] if att else None, pre_empty_contact=len(e1)))
        for a in att: A.append(dict(task=task, init=j["init"], success=succ, **a))
        for h in r["holds"]: Hd.append(dict(task=task, init=j["init"], success=succ, **h))
E = pd.DataFrame(rows); E.to_csv(OUT / "episodes.csv", index=False); pd.DataFrame(A).to_csv(OUT / "attempts.csv", index=False); pd.DataFrame(Hd).to_csv(OUT / "holds.csv", index=False)
print(len(E), "episodes; failures", int((~E.success).sum()))
