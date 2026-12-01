"""Two heads on the same 1024-D latent: will THIS ROLLOUT fail, and WHAT is about to go wrong.

    Head T (task failure)       y = the episode ends in failure.            One logit.
    Head D (failure diagnosis)  y = condition c starts within 10 steps.     Five logits, multi-label.

They are deliberately not the same question, and the whole point of running them side by side is that the
cheap one is the one that looks good for the wrong reason.

THE LEAK THAT DECIDES THIS FILE'S DESIGN

In cond200 a successful episode runs a median of 138 environment steps / 14 VLA calls; a failed one runs 300
/ 30, because failure is scored by running to the step cap. So "how long have I been going" is worth enormous
AUROC on its own and has nothing to do with the latent. `safe_detector` already hit this once and read 0.942
off it. Everything here is therefore reported three ways:

    naive        every call. Reported ONLY to show the size of the leak.
    exposed-N    the first N calls of every episode, so both classes get identical exposure.
    per-index    AUROC among calls at the same call index k. The index is constant inside a bucket, so it
                 cannot contribute, and episodes shorter than k are simply absent.

THE SECOND CONFOUND

Latents are 99.9% task identity (xattn_detector). A head that learns "libero_10 is hard" scores well pooled
and is useless for steering a particular rollout. Macro AUROC -- the mean of AUROCs computed WITHIN each
held-out task group -- is immune: inside one group the task is constant. Pooled is printed beside it only to
show the gap. The four held-out groups are `reward_guidance.detector.EVAL_GROUPS`, unchanged.

    conda activate fasi
    python xattn_detector/failure_heads.py --mode all
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "safe_detector"))

import labels_multi as LM  # noqa: E402
from train_detector import auroc  # noqa: E402

def W(s, w, right=True):
    """Pad to `w` TERMINAL columns -- Korean glyphs are two columns wide but one len()."""
    import unicodedata
    n = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in str(s))
    pad = " " * max(w - n, 0)
    return pad + str(s) if right else str(s) + pad


def KOR(c):
    return LM.KOR.get(c, c)


EVAL_GROUPS = ("libero_spatial/t9", "libero_object/t6", "libero_object/t0", "libero_goal/t2")
H_PRED = 10


# ------------------------------------------------------------------ fitting
def fit_masked(Xtr, Ytr, Mtr, seed=0, epochs=300, lr=1e-2, wd=1.0):
    """Linear head, multi-label, per-column class weighting, masked loss.

    With a single all-ones column this is arithmetically the same objective as reward_guidance.detector.fit;
    `--mode equiv` checks that numerically rather than asserting it.
    """
    torch.manual_seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    net = nn.Linear(Xtr.shape[1], Ytr.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    xt = torch.from_numpy((Xtr - mu) / sd).float()
    yt = torch.from_numpy(Ytr).float()
    mt = torch.from_numpy(Mtr).float()
    npos = (yt * mt).sum(0).clamp(min=1.0)
    nneg = ((1 - yt) * mt).sum(0).clamp(min=1.0)
    w = (torch.where(yt > 0, 1.0 / npos, 1.0 / nneg)) * mt
    for _ in range(epochs):
        opt.zero_grad()
        ls = nn.functional.binary_cross_entropy_with_logits(net(xt), yt, reduction="none")
        ((ls * w).sum() / w.sum()).backward()
        opt.step()
    return dict(mu=mu.astype(np.float32), sd=sd.astype(np.float32),
                w=net.weight.detach().numpy().astype(np.float32),
                b=net.bias.detach().numpy().astype(np.float32))


def apply_head(h, X):
    return ((X - h["mu"]) / h["sd"]) @ h["w"].T + h["b"]


# ------------------------------------------------------------------ metrics
def auprc(score, y):
    """Average precision: sum over thresholds of (R_n - R_{n-1}) * P_n."""
    y = np.asarray(y, float)
    if y.sum() == 0 or y.sum() == len(y):
        return float("nan")
    o = np.argsort(-np.asarray(score))
    y = y[o]
    tp = np.cumsum(y)
    prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / y.sum())


def prf(score, y, thr):
    p = np.asarray(score) >= thr
    y = np.asarray(y, bool)
    tp, fp, fn, tn = (p & y).sum(), (p & ~y).sum(), (~p & y).sum(), (~p & ~y).sum()
    pr = tp / max(tp + fp, 1)
    rc = tp / max(tp + fn, 1)
    return dict(P=pr, R=rc, F1=2 * pr * rc / max(pr + rc, 1e-9),
                FAR=fp / max(fp + tn, 1), TP=int(tp), FP=int(fp), FN=int(fn), TN=int(tn))


def far_threshold(score, y, far=0.05):
    """Threshold set on the TRAINING groups so that the false-alarm rate there is `far`.

    Recovery costs something every time it fires, so the operating point that matters is not the one with
    the best F1 but the one whose nuisance rate the system can afford. Chosen on train, applied to eval.
    """
    neg = np.asarray(score)[np.asarray(y) == 0]
    return float(np.quantile(neg, 1 - far)) if len(neg) else float("inf")


def best_f1_threshold(score, y):
    """Threshold maximising F1 on the TRAINING groups. Never touched by eval data."""
    cand = np.unique(np.quantile(score, np.linspace(0.01, 0.999, 200)))
    return float(max(cand, key=lambda t: prf(score, y, t)["F1"]))


def macro(score, y, groups):
    by = collections.defaultdict(lambda: ([], []))
    for s, yy, g in zip(score, y, groups):
        by[g][0].append(s)
        by[g][1].append(yy)
    per = {g: auroc(np.array(a), np.array(b)) for g, (a, b) in by.items() if 0 < sum(b) < len(b)}
    pooled = auroc(np.asarray(score), np.asarray(y)) if 0 < np.sum(y) < len(y) else float("nan")
    return (float(np.mean(list(per.values()))) if per else float("nan")), pooled, per



def boot_macro(te_rows, score, y, n_boot=600, seed=0):
    """95% CI for macro AUROC by CLUSTER bootstrap over episodes.

    Resampling calls would be wrong and would look better: the ~25 calls inside one episode share a task, an
    initial layout and one trajectory, so they are nowhere near independent. Episodes are the unit that was
    independently drawn, so episodes are what gets resampled.
    """
    rng = np.random.default_rng(seed)
    by_ep = collections.defaultdict(list)
    for i, r in enumerate(te_rows):
        by_ep[r["ep"]].append(i)
    eps = list(by_ep)
    score, y = np.asarray(score), np.asarray(y)
    out = []
    for _ in range(n_boot):
        idx = [i for j in rng.integers(0, len(eps), len(eps)) for i in by_ep[eps[j]]]
        m, _, _ = macro(score[idx], y[idx], [te_rows[i]["group"] for i in idx])
        if not np.isnan(m):
            out.append(m)
    if not out:
        return float("nan"), float("nan")
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def fisher(a, b, c, d):
    """Two-sided Fisher exact on the 2x2 [[a,b],[c,d]]."""
    from math import comb
    n = a + b + c + d
    def pr(x):
        y, z_, w = a + b - x, a + c - x, d - (a - x)
        if min(x, y, z_, w) < 0:
            return 0.0
        return comb(a + b, x) * comb(c + d, z_) / comb(n, a + c)
    p0 = pr(a)
    return float(sum(pr(x) for x in range(0, min(a + b, a + c) + 1) if pr(x) <= p0 + 1e-12))


# ------------------------------------------------------------------ data
def load(root: Path, extras=()):
    """Rows from labels_multi, annotated with episode length so exposure can be matched.

    `extras` are further collection directories merged in. They were rolled out by the same checkpoint
    (reward_guidance/verify_ckpt.py: call-0 cosine >= 0.999974, |delta logit| <= 0.6% of the head's spread),
    so they are the same policy's episodes -- but NOT bit-reproductions of any episode in `root`, because
    bf16 kernel noise amplifies chaotically. They must therefore be DISJOINT inits, never replays.
    """
    meta, rows = {}, []
    for rt in (root, *[Path(e) for e in extras]):
        for line in (rt / "episodes.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            k = (r["suite"], r["task"], r["init"])
            if k in meta:
                raise SystemExit(f"중복 에피소드 {k} — {rt} 가 기존 수집과 같은 init 을 담고 있다")
            meta[k] = (r["n_steps"], r["n_calls"], bool(r["success"]))
        new = LM.build_multi(rt)
        for r in new:
            r["src"] = rt.name
        rows += new
    for r in rows:
        ns, nc, su = meta[(r["suite"], r["task"], r["init"])]
        r["n_steps"], r["n_calls"], r["success"] = ns, nc, su
        r["calls_left"] = nc - 1 - r["call"]
        r["steps_left"] = ns - r["call_step"]
        r["ep"] = (r["suite"], r["task"], r["init"])
    return rows


def split(rows):
    tr = [r for r in rows if r["group"] not in EVAL_GROUPS]
    te = [r for r in rows if r["group"] in EVAL_GROUPS]
    return tr, te


# ------------------------------------------------------------------ Head T: task failure
def head_T(rows, feat="suf_mean", expose=None, seed=0):
    """Train on the 16 training groups, score the 4 held-out groups. y = the episode fails."""
    tr, te = split(rows)
    if expose is not None:
        tr = [r for r in tr if r["call"] < expose]
        te = [r for r in te if r["call"] < expose]
    Xtr = np.stack([r[feat] for r in tr]); Xte = np.stack([r[feat] for r in te])
    ytr = np.array([not r["success"] for r in tr], np.float32)
    yte = np.array([not r["success"] for r in te], np.float32)
    h = fit_masked(Xtr, ytr[:, None], np.ones_like(ytr)[:, None], seed=seed)
    return h, tr, te, ytr, yte, apply_head(h, Xtr)[:, 0], apply_head(h, Xte)[:, 0]


def mode_task(rows, args):
    print("=== Head T — 작업 실패 예측 (라벨 = 에피소드가 실패로 끝남) ===\n")
    print("노출(exposure)을 맞추지 않으면 '얼마나 오래 돌았는가'가 라벨을 거의 알려준다.")
    print("성공 중앙 14 호출 / 실패 중앙 30 호출 — 아래 naive 행이 그 누수의 크기다.\n")
    print(f"  {'설정':>12s} {'특징':>11s} {'표본':>6s} {'실패율':>7s} {'macro':>7s} {'pooled':>7s} {'AUPRC':>7s}")
    out = {}
    settings = [("naive", None)] + [(f"exposed-{n}", n)
                for n in sorted({5, 10, 14, args.expose})]
    for name, expose in settings:
        for feat in (args.feature, "state_hist", "call_index_only"):
            rs = rows
            if feat == "call_index_only":
                for r in rs:
                    r["call_index_only"] = np.array([r["call"], r["call_step"]], np.float32)
            h, tr, te, ytr, yte, str_, ste = head_T(rs, feat, expose, args.seed)
            g = [r["group"] for r in te]
            m, p, per = macro(ste, yte, g)
            out[(name, feat)] = dict(macro=m, pooled=p, ap=auprc(ste, yte), n=len(te), per=per,
                                     scores=ste, y=yte, te=te, thr=best_f1_threshold(str_, ytr))
            print(f"  {name:>12s} {feat:>11s} {len(te):6d} {yte.mean():7.1%} "
                  f"{m:7.3f} {p:7.3f} {auprc(ste, yte):7.3f}")
        print()

    key = (f"exposed-{args.expose}", args.feature)
    d = out[key]
    print(f"--- 노출을 맞춘 뒤 ({key[0]}, {key[1]}) 홀드아웃 그룹별 AUROC ---")
    for g, v in sorted(d["per"].items()):
        n = sum(1 for r in d["te"] if r["group"] == g)
        f = np.mean([not r["success"] for r in d["te"] if r["group"] == g])
        print(f"  {g:>22s}  표본 {n:4d}  실패율 {f:5.1%}  AUROC {v:.3f}")
    lo, hi = boot_macro(d["te"], d["scores"], d["y"])
    print(f"  macro {d['macro']:.3f} [{lo:.3f}, {hi:.3f}]   pooled {d['pooled']:.3f}"
          f"   (에피소드 군집 부트스트랩, pooled >> macro 이면 과제 난이도를 읽은 것)\n")

    print("--- 호출 인덱스 k 를 고정한 AUROC (k 가 상수이므로 길이 누수가 원리적으로 불가능) ---")
    print(f"  {'k':>3s} {'에피소드':>8s} {'실패율':>7s} {'macro':>7s} {'pooled':>7s}")
    h, tr, te, ytr, yte, _, ste = head_T(rows, args.feature, args.expose, args.seed)
    for k in range(args.expose):
        idx = [i for i, r in enumerate(te) if r["call"] == k]
        if len(idx) < 10:
            continue
        s = ste[idx]; y = yte[idx]; g = [te[i]["group"] for i in idx]
        if not 0 < y.sum() < len(y):
            continue
        m, p, _ = macro(s, y, g)
        print(f"  {k:3d} {len(idx):8d} {y.mean():7.1%} {m:7.3f} {p:7.3f}")

    print("\n--- 상수 오프셋 검정: 각 에피소드의 점수를 '첫 호출 점수'로 바꿔치기 ---")
    print("    바꿔도 AUROC 가 그대로면, 헤드는 진행 중인 상태가 아니라 과제·초기조건을 읽고 있다.")
    first = {}
    for r, s in zip(te, ste):
        if r["ep"] not in first or r["call"] < first[r["ep"]][0]:
            first[r["ep"]] = (r["call"], s)
    sub = np.array([first[r["ep"]][1] for r in te])
    g = [r["group"] for r in te]
    m0, p0, _ = macro(ste, yte, g); m1, p1, _ = macro(sub, yte, g)
    print(f"    원래      macro {m0:.3f}  pooled {p0:.3f}")
    print(f"    첫 호출로 macro {m1:.3f}  pooled {p1:.3f}   Δmacro {m1-m0:+.3f}")
    return out


# ------------------------------------------------------------------ Head D: failure diagnosis
def head_D(rows, feat="suf_mean", seed=0, H=H_PRED, guard=0):
    tr, te = split(rows)
    Y, M = LM.target_multi(rows, H, guard)
    itr = [i for i, r in enumerate(rows) if r["group"] not in EVAL_GROUPS]
    ite = [i for i, r in enumerate(rows) if r["group"] in EVAL_GROUPS]
    X = np.stack([r[feat] for r in rows])
    h = fit_masked(X[itr], Y[itr], M[itr], seed=seed)
    return h, tr, te, (Y[itr], M[itr], apply_head(h, X[itr])), (Y[ite], M[ite], apply_head(h, X[ite]))


def event_lead_times(rows_te, score_c, cname, thr, max_d=60):
    """Per ONSET EVENT, not per sample: how many environment steps of warning the head actually gives.

    lead_first      the earliest alarming call before the onset (gaps allowed)
    lead_sustained  the earliest call from which EVERY call up to the onset alarms
    """
    by_ep = collections.defaultdict(list)
    for r, s in zip(rows_te, score_c):
        d = r["d_onset"][cname]
        if d is not None and 0 < d <= max_d and not r["active"][cname]:
            by_ep[(r["ep"], r["call_step"] + d)].append((d, s))
    firsts, sustained, n_det = [], [], 0
    for _, v in by_ep.items():
        v.sort()
        al = [d for d, s in v if s >= thr]
        if not al:
            continue
        n_det += 1
        firsts.append(max(al))
        run = 0
        for d, s in v:
            if s >= thr:
                run = d
            else:
                break
        sustained.append(run)
    return firsts, sustained, n_det, len(by_ep)


def mode_diag(rows, args):
    print("=== Head D — 실패 유형 진단 (라벨 = 해당 조건이 이후 10 스텝 안에 발생) ===\n")
    h, tr, te, (Ytr, Mtr, Str), (Yte, Mte, Ste) = head_D(rows, args.feature, args.seed)
    gte = [r["group"] for r in te]

    print(f"  {W('조건', 14)} {'학습 양성':>9s} {'평가 양성':>9s} {'macro [95% CI]':>21s} {'pooled':>7s} "
          f"{'AUPRC':>7s} {'P':>6s} {'R':>6s} {'F1':>6s} {'FAR':>6s}".replace("조건", W("조건", 14)))
    res = {}
    for c, cname in enumerate(LM.CONDS):
        mtr, mte = Mtr[:, c] > 0, Mte[:, c] > 0
        ytr, yte = Ytr[mtr, c], Yte[mte, c]
        str_, ste = Str[mtr, c], Ste[mte, c]
        if yte.sum() == 0:
            print(f"  {W(KOR(cname), 14)} {int(ytr.sum()):9d} {0:9d}   — 홀드아웃 양성 없음")
            res[cname] = None
            continue
        thr = best_f1_threshold(str_, ytr)
        m, p, per = macro(ste, yte, [g for g, k in zip(gte, mte) if k])
        q = prf(ste, yte, thr)
        rws = [r for r, k in zip(te, mte) if k]
        lo, hi = boot_macro(rws, ste, yte)
        res[cname] = dict(thr=thr, macro=m, lo=lo, hi=hi, pooled=p, ap=auprc(ste, yte), **q,
                          npos_tr=int(ytr.sum()), npos_te=int(yte.sum()), per=per)
        print(f"  {W(KOR(cname), 14)} {int(ytr.sum()):9d} {int(yte.sum()):9d} "
              f"{m:7.3f} [{lo:.2f},{hi:.2f}] {p:7.3f} "
              f"{auprc(ste, yte):7.3f} {q['P']:6.2f} {q['R']:6.2f} {q['F1']:6.2f} {q['FAR']:6.3f}")

    print("\n--- 학습셋 오경보율 5% 로 고정한 작동점 (Recovery 는 울릴 때마다 비용이 든다) ---")
    print(f"  {W('조건', 14)} {'평가 FAR':>8s} {'Recall':>7s} {'Precision':>10s} "
          f"{'사건 탐지율':>11s} {'lead 중앙':>10s}")
    for c, cname in enumerate(LM.CONDS):
        if res[cname] is None:
            continue
        mtr, mte = Mtr[:, c] > 0, Mte[:, c] > 0
        thr5 = far_threshold(Str[mtr, c], Ytr[mtr, c], far=0.05)
        q5 = prf(Ste[mte, c], Yte[mte, c], thr5)
        rws = [r for r, k in zip(te, mte) if k]
        f5, s5, nd5, nt5 = event_lead_times(rws, Ste[mte, c], cname, thr5)
        res[cname]["far5"] = dict(thr=thr5, **q5, det=nd5 / max(nt5, 1),
                                  lead=float(np.median(f5)) if f5 else 0.0)
        print(f"  {W(KOR(cname), 14)} {q5['FAR']:8.3f} {q5['R']:7.2f} {q5['P']:10.2f} "
              f"{nd5/max(nt5,1):11.1%} {np.median(f5) if f5 else 0:10.1f}")

    print("\n--- Lead Time (홀드아웃 onset 사건 단위, 환경 스텝) ---")
    print(f"  {W('조건', 14)} {'사건':>5s} {'탐지':>5s} {'탐지율':>7s} {'첫 경보 중앙':>12s} {'연속 경보 중앙':>14s}")
    for c, cname in enumerate(LM.CONDS):
        if res[cname] is None:
            continue
        mte = Mte[:, c] > 0
        rows_te = [r for r, k in zip(te, mte) if k]
        f, s, nd, nt = event_lead_times(rows_te, Ste[mte, c], cname, res[cname]["thr"])
        if nt == 0:
            continue
        res[cname]["lead_first"] = float(np.median(f)) if f else 0.0
        res[cname]["lead_sust"] = float(np.median(s)) if s else 0.0
        res[cname]["det_rate"] = nd / nt
        print(f"  {W(KOR(cname), 14)} {nt:5d} {nd:5d} {nd/nt:7.1%} "
              f"{np.median(f) if f else 0:12.1f} {np.median(s) if s else 0:14.1f}")

    print("\n--- 단일 헛파지 헤드 vs 다중 헤드의 헛파지 성능 (같은 분할, 같은 특징) ---")
    c = LM.CONDS.index("C1_grasp_empty_close")
    Y, M = LM.target_multi(rows, H_PRED, 0)
    itr = [i for i, r in enumerate(rows) if r["group"] not in EVAL_GROUPS and M[i, c] > 0]
    ite = [i for i, r in enumerate(rows) if r["group"] in EVAL_GROUPS and M[i, c] > 0]
    X = np.stack([r[args.feature] for r in rows])
    hs = fit_masked(X[itr], Y[itr][:, [c]], np.ones((len(itr), 1), np.float32), seed=args.seed)
    ss = apply_head(hs, X[ite])[:, 0]
    gg = [rows[i]["group"] for i in ite]
    ms, ps, _ = macro(ss, Y[ite, c], gg)
    thr_s = best_f1_threshold(apply_head(hs, X[itr])[:, 0], Y[itr, c])
    qs = prf(ss, Y[ite, c], thr_s)
    r5 = res["C1_grasp_empty_close"]
    print(f"  {W('헤드', 12)} {'macro':>7s} {'pooled':>7s} {'AUPRC':>7s} {'P':>6s} {'R':>6s} {'F1':>6s}")
    print(f"  {W('단일 헛파지', 12)} {ms:7.3f} {ps:7.3f} {auprc(ss, Y[ite, c]):7.3f} "
          f"{qs['P']:6.2f} {qs['R']:6.2f} {qs['F1']:6.2f}")
    print(f"  {W('다중 5종', 12)} {r5['macro']:7.3f} {r5['pooled']:7.3f} {r5['ap']:7.3f} "
          f"{r5['P']:6.2f} {r5['R']:6.2f} {r5['F1']:6.2f}")
    return h, res, (te, Yte, Mte, Ste)


# ------------------------------------------------------------------ the two heads against each other
def mode_cross(rows, args, T_out, D_out):
    hD, resD, (te_d, Yte, Mte, Ste) = D_out
    # Restricted to the balanced base collection on purpose. The extra holdout episodes exist to give the
    # trigger table resolution; pooling them here would let four tasks outvote the other sixteen and turn a
    # population statement into a statement about those four.
    base = Path(args.data).name
    rows_b = [r for r in rows if r.get("src", base) == base]
    ng = len({r["group"] for r in rows_b})
    eps = {}
    for r in rows_b:
        eps.setdefault(r["ep"], dict(success=r["success"], fires={c: False for c in LM.CONDS}))
    for r in rows_b:
        for c in LM.CONDS:
            if r["active"][c] or r["d_onset"][c] is not None:
                eps[r["ep"]]["fires"][c] = True
    print(f"=== 이벤트와 실제 작업 실패의 관계 ({base}: 에피소드 {len(eps)}개, {ng} 그룹) ===\n")
    print(f"  {W('조건', 14)} {'발생 ep':>7s} {'P(실패|발생)':>12s} {'P(실패|미발생)':>14s} {'차이':>8s}")
    for c in LM.CONDS:
        a = [not e["success"] for e in eps.values() if e["fires"][c]]
        b = [not e["success"] for e in eps.values() if not e["fires"][c]]
        if not a or not b:
            continue
        print(f"  {W(KOR(c), 14)} {len(a):7d} {np.mean(a):12.1%} {np.mean(b):14.1%} {np.mean(a)-np.mean(b):+8.1%}")
    base = np.mean([not e["success"] for e in eps.values()])
    print(f"  (전체 실패율 {base:.1%})\n")

    print("=== Head D 의 위험도를 작업 실패 예측에 쓰면? (노출 맞춤, 홀드아웃) ===")
    key = (f"exposed-{args.expose}", args.feature)
    dT = T_out[key]
    teT = dT["te"]
    pos = {(r["ep"], r["call"]): i for i, r in enumerate(te_d)}
    mx, yT, gT = [], [], []
    for r in teT:
        i = pos.get((r["ep"], r["call"]))
        if i is None:
            continue
        v = Ste[i].copy()
        v[Mte[i] == 0] = -1e9
        mx.append(float(v.max()))
        yT.append(float(not r["success"]))
        gT.append(r["group"])
    mD, pD, _ = macro(np.array(mx), np.array(yT), gT)
    print(f"  Head D 최대 위험 logit  macro {mD:.3f}  pooled {pD:.3f}  AUPRC {auprc(mx, yT):.3f}")
    print(f"  Head T 직접 학습        macro {dT['macro']:.3f}  pooled {dT['pooled']:.3f}  AUPRC {dT['ap']:.3f}\n")

    print("=== Recovery 트리거로서 쓸 만한가 — 에피소드 단위 ===")
    print("  '유용하다'는 세 가지를 동시에 만족해야 한다:")
    print("   (1) 실패하는 에피소드에서 울리고  (2) 성공하는 에피소드에서는 안 울리고")
    print("   (3) 아직 손쓸 시간이 남은 시점에 울린다\n")
    # when the first physical failure event actually happens in each episode -- the deadline a recovery
    # has to beat. Episode end is NOT that deadline: a failed rollout keeps running to the step cap long
    # after the object is on the floor, which would flatter any lead time by a couple of hundred steps.
    # Two deadlines, because C1 is not one. The gripper closing on nothing happens in 137 of 200 episodes,
    # routinely during approach, and a rollout recovers from it constantly -- treating it as "the failure
    # has happened" makes every lead time negative by construction. The second deadline drops it and keeps
    # the mishaps an episode does not shrug off: a dropped object, a bystander hit, a toppled object, a
    # joint at its stop.
    def first_onset(conds):
        out = {}
        for r in rows:
            best = None
            for c in conds:
                d = r["d_onset"][c]
                if d is not None:
                    best = r["call_step"] + d if best is None else min(best, r["call_step"] + d)
            if best is not None:
                out[r["ep"]] = min(out.get(r["ep"], 10 ** 9), best)
        return out
    DL = {"전체": first_onset(LM.CONDS),
          "낙하·충돌·넘어짐·관절": first_onset([c for c in LM.CONDS
                                       if c != "C1_grasp_empty_close"])}

    def trigger(scores, rws, thr, kmin=0):
        byep = collections.defaultdict(list)
        for r, s in zip(rws, scores):
            if r["call"] >= kmin:
                byep[r["ep"]].append((r["call"], r["call_step"], r["steps_left"], s))
        tp = fp = n_f = n_s = 0
        kfirst = []
        lead = {k: [] for k in DL}; before = {k: [] for k in DL}
        for ep, v in byep.items():
            v.sort()
            fail = not next(r for r in rws if r["ep"] == ep)["success"]
            n_f += fail; n_s += not fail
            hit = [x for x in v if x[3] >= thr]
            if hit:
                tp += fail; fp += not fail
                if fail:
                    kfirst.append(hit[0][0])
                    for k, dl in DL.items():
                        if ep in dl:
                            lead[k].append(dl[ep] - hit[0][1])
                            before[k].append(dl[ep] > hit[0][1])
        md = lambda v: float(np.median(v)) if v else float("nan")
        mn = lambda v: float(np.mean(v)) if v else float("nan")
        return dict(det=tp / max(n_f, 1), far=fp / max(n_s, 1), n_f=n_f, n_s=n_s,
                    lead={k: md(v) for k, v in lead.items()},
                    before={k: mn(v) for k, v in before.items()},
                    k=md(kfirst))
    hdr = (f"  {W('트리거', 22)} {W('실패 ep 포착 [95% CI]', 21)} {W('성공 ep 오경보 [95% CI]', 22)} "
           f"{W('여유', 9)} {W('사건 전', 10)} {W('경보 k', 6)} {W('Fisher p', 8)}")
    def show(label, t):
        a, b = int(round(t["det"] * t["n_f"])), int(round(t["far"] * t["n_s"]))
        pv = fisher(a, t["n_f"] - a, b, t["n_s"] - b)
        l1, h1 = wilson(a, t["n_f"]); l2, h2 = wilson(b, t["n_s"])
        print(f"  {W(label, 22)} {a:3d}/{t['n_f']:<3d}[{l1:.2f},{h1:.2f}] {b:3d}/{t['n_s']:<3d}"
              f"[{l2:.2f},{h2:.2f}] {t['lead']['낙하·충돌·넘어짐·관절']:9.1f} "
              f"{t['before']['낙하·충돌·넘어짐·관절']:10.1%} {t['k']:6.1f} {pv:8.3f}")
    last = None
    for kmin in (0, args.kmin):
        print(f"\n  [호출 k >= {kmin} 부터만 경보 허용]")
        print(hdr)
        last = trigger(dT["scores"], teT, dT["thr"], kmin)
        show("Head T (F1 최적)", last)
        for q in (0.5, 0.7, 0.9):
            thr = float(np.quantile(dT["scores"], q))
            show(f"Head T (상위 {1-q:.0%})", trigger(dT["scores"], teT, thr, kmin))
        show("항상 경보 (하한)", trigger(np.ones(len(teT)), teT, 0.5, kmin))
    t = last
    print(f"\n  홀드아웃: 실패 {t['n_f']} ep / 성공 {t['n_s']} ep. "
          f"'항상 경보'는 100%/100% 이므로, 유용하려면 오경보가 그보다 뚜렷이 낮아야 한다.")


# ------------------------------------------------------------------ requirement 8: the recovery interface
class FailureMonitor:
    """Test-time read-out. π0.5 is untouched; this only consumes the hidden state it already produces.

        mon = FailureMonitor("results/failure_heads.pt")
        out = mon(suf_mean)          # suf_mean: (1024,) from reward_guidance.tap.SuffixBatchTap.pop

    `out` carries the task-failure logit, one risk logit per failure type, and which types are over their
    own threshold -- the hook a per-type recovery policy attaches to. Horizon is fixed at 10 environment
    steps, one chunk's execution interval, so an alarm refers to the chunk about to be executed.
    """

    def __init__(self, path):
        d = torch.load(path, map_location="cpu", weights_only=False)
        self.T, self.D, self.thr = d["T"], d["D"], d["thr"]
        self.conds, self.meta = d["conds"], d["meta"]
        self.horizon = d["meta"]["H"]

    def __call__(self, suf_mean):
        x = np.atleast_2d(np.asarray(suf_mean, np.float32))
        t = float(apply_head(self.T, x)[0, 0])
        d = apply_head(self.D, x)[0]
        risk = {c: float(v) for c, v in zip(self.conds, d)}
        fired = [c for c in self.conds if risk[c] >= self.thr[c]]
        return dict(task_risk=t, task_alarm=t >= self.thr["TASK"], risk=risk, fired=fired,
                    horizon=self.horizon,
                    top=max(risk, key=risk.get) if risk else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "data/cond200"))
    ap.add_argument("--extra", nargs="*", default=[],
                    help="추가 수집 디렉터리 — init 이 겹치지 않아야 한다")
    ap.add_argument("--mode", default="all", choices=["task", "diag", "cross", "equiv", "all"])
    ap.add_argument("--feature", default="suf_mean")
    ap.add_argument("--expose", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kmin", type=int, default=6,
                    help="경보를 허용할 최소 호출 인덱스 — 초반 구간은 신호가 없다")
    ap.add_argument("--save", default=str(HERE / "results/failure_heads.pt"))
    args = ap.parse_args()

    rows = load(Path(args.data), args.extra)
    tr, te = split(rows)
    print(f"호출 {len(rows)}   학습 그룹 {20-len(EVAL_GROUPS)} ({len(tr)} 호출)   "
          f"홀드아웃 {len(EVAL_GROUPS)} ({len(te)} 호출)")
    print(f"홀드아웃 그룹: {', '.join(EVAL_GROUPS)}\n")

    T_out = D_out = None
    if args.mode in ("task", "all", "cross"):
        T_out = mode_task(rows, args); print()
    if args.mode in ("diag", "all", "cross"):
        D_out = mode_diag(rows, args); print()
    if args.mode in ("cross", "all"):
        mode_cross(rows, args, T_out, D_out); print()

    if args.mode == "all":
        hT, _, _, _, _, _, _ = head_T(rows, args.feature, args.expose, args.seed)
        hD, _, _, _, _ = head_D(rows, args.feature, args.seed)
        thr = {c: (D_out[1][c]["thr"] if D_out[1][c] else 0.0) for c in LM.CONDS}
        thr["TASK"] = T_out[(f"exposed-{args.expose}", args.feature)]["thr"]
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(T=hT, D=hD, thr=thr, conds=list(LM.CONDS),
                        meta=dict(H=H_PRED, expose=args.expose, feature=args.feature,
                                  eval_groups=list(EVAL_GROUPS), data=str(args.data))), args.save)
        print(f"저장: {args.save}")


if __name__ == "__main__":
    main()
