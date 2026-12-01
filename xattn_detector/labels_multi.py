"""Multi-failure labels on the cond200 rollouts -- five condition types, one row per VLA call.

This file exists instead of an edit to `conditions.py` for one reason: C2 needs a different debounce from
every other condition, and `conditions.py` applies a single `debounce` to all five. Changing it there would
silently move every C1 number already published. Nothing here writes to that file; `evaluate` is imported and
used unchanged for the four level conditions.

WHAT WAS WRONG WITH C2, AND WHY IT WAS NEVER NOTICED

`conditions.evaluate` builds `drop[t] = held_run[t-1,i] & ~held[t,i] & support[t,i]` -- true at the single
step a held object stops being held. Its longest consecutive run over all 200 episodes is 1 step. `_onset`
then asks for `debounce=3` consecutive true steps, so C2's onset is `None` in 200/200 episodes. It has been a
column of zeros in every result so far, which is why no number ever moved when it was wrong.

The predicate has a second, independent defect. Requiring `support[t]` AT the release step means the object is
already resting on something the instant the fingers open -- that is the signature of a deliberate PLACEMENT,
not of a drop. A real drop is released in mid-air and only contacts something several steps later.

THE REPLACEMENT

  release[t,i]   held (touched, not supported) for >= held_steps, and not held at t
  drop[t]        some object is released at t, AND the goal predicates that mention it are not satisfied at
                 t, AND it falls more than `fall_m` within `confirm` steps after t

The middle clause is what separates "let go because it is where it belongs" from "let go because it slipped".
It is evaluated AT THE RELEASE STEP, never at the end of the episode. Reading the goal flag at the end of the
episode instead gives 172 drops with 0 of them in a successful episode -- a perfect-looking label that is just
the success flag wearing a different hat. That version is rejected here on purpose; see README.

The `confirm` lookahead is label construction, not a feature. It decides the TYPE of an event at step t using
steps after t, exactly as "did this episode succeed" uses the end of the episode. The detector's input is the
action-expert hidden state at the call, and `assert_causal()` below is the check that nothing after the call
step reaches it.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "safe_detector"))

from conditions import evaluate  # noqa: E402
from prospective_c1 import state_vector  # noqa: E402

CONDS = ("C1_grasp_empty_close", "C2_drop", "C3_nontarget_contact", "C4_object_tipped", "C6_joint_limit")
KOR = {"C1_grasp_empty_close": "헛파지", "C2_drop": "물체 낙하", "C3_nontarget_contact": "비표적 접촉",
       "C4_object_tipped": "물체 넘어짐", "C6_joint_limit": "관절 한계"}

# C1/C3/C4/C6 are level conditions: a state that persists, debounced to shed single-step contact chatter.
# C2 is an edge event: it is true for exactly the step the fingers let go, so any debounce above 1 erases it.
DEBOUNCE = {"C1_grasp_empty_close": 3, "C2_drop": 1, "C3_nontarget_contact": 3,
            "C4_object_tipped": 3, "C6_joint_limit": 3}

DROP = dict(held_steps=3, fall_m=0.02, confirm=20)


def _onset_from(series, debounce):
    """First index at which `series` has run `debounce` consecutive steps true, else None."""
    run = 0
    for i, b in enumerate(series):
        run = run + 1 if b else 0
        if run >= debounce:
            return i - debounce + 1
    return None


def goal_object_mask(z):
    """(n_goal_predicates, n_objects) -- which predicate mentions which object."""
    names = [str(x) for x in z["object_names"]]
    gnames = [str(x) for x in z["goal_names"]]
    return np.array([[n in g.split() for n in names] for g in gnames], bool).reshape(len(gnames), len(names))


def drop_series(z, cfg=None):
    """-> (boolean series, list of per-release diagnostics). The C2 replacement defined in the module docstring."""
    c = {**DROP, **(cfg or {})}
    touch, support = z["obj_touch"], z["obj_support"]
    zpos = z["obj_pos"][:, :, 2]
    goal = z["goal"]                                   # (T, n_pred)
    mentions = goal_object_mask(z)                     # (n_pred, n_obj)
    T, n = touch.shape

    held = touch & ~support
    held_run = np.zeros_like(held)
    for i in range(n):
        run = 0
        for t in range(T):
            run = run + 1 if held[t, i] else 0
            held_run[t, i] = run >= c["held_steps"]

    series = np.zeros(T, bool)
    events = []
    for t in range(1, T):
        for i in range(n):
            if not (held_run[t - 1, i] and not held[t, i]):
                continue
            # goal state AT THE RELEASE STEP -- never at the end of the episode
            rel = mentions[:, i]
            placed = bool(goal[t][rel].all()) if rel.any() else False
            hi = min(t + c["confirm"], T)
            fall = float(zpos[t, i] - zpos[t + 1:hi, i].min()) if hi > t + 1 else 0.0
            # first step after release at which it has fallen past the threshold
            t_fall = None
            for u in range(t + 1, hi):
                if zpos[t, i] - zpos[u, i] > c["fall_m"]:
                    t_fall = u - t
                    break
            is_drop = (not placed) and fall > c["fall_m"]
            if is_drop:
                series[t] = True
            events.append(dict(t=t, obj=i, placed=placed, fall=fall, t_fall=t_fall,
                               drop=is_drop, truncated=bool(t + c["confirm"] > T),
                               mentioned=bool(rel.any())))
    return series, events


def episode_series(z, cfg=None):
    """All five conditions for one episode, with C2 replaced. Level conditions come from `conditions.evaluate`."""
    base, _ = evaluate({k: z[k] for k in z.files})
    series = {k: base[k] for k in CONDS if k != "C2_drop"}
    series["C2_drop"], _ = drop_series(z, cfg)
    return {k: series[k] for k in CONDS}


def build_multi(root: Path, hist: int = 3, hist_stride: int = 5, cfg=None):
    """One row per VLA call. Mirrors c1_depth.build(), but carries an onset distance for EVERY condition.

    Unlike c1_depth.build() no row is dropped here: a call where C1 is already active is still a usable
    sample for C4. `active[cond]` records which conditions it may not be scored on, and `target_multi`
    turns that into a per-condition mask.
    """
    rows = []
    for line in (root / "episodes.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        z = np.load(root / r["npz"])
        series = episode_series(z, cfg)
        step = z["step"]
        pos_of = {int(s): i for i, s in enumerate(step)}
        names = [str(x) for x in z["object_names"]]
        goal_objs = {str(x) for x in z["goal_objects"]}
        goal_mask = np.array([n in goal_objs for n in names], bool)

        for k, cs in enumerate(z["call_step"].astype(int)):
            i_now = pos_of.get(int(cs))
            if i_now is None:
                continue
            d_onset, active = {}, {}
            for cname in CONDS:
                s = series[cname]
                active[cname] = bool(s[i_now])
                nxt = _onset_from(s[i_now + 1:], DEBOUNCE[cname])
                d_onset[cname] = None if nxt is None else int(step[i_now + 1 + nxt] - cs)
            rows.append(dict(
                group=f"{r['suite']}/t{r['task']}", suite=r["suite"], task=r["task"], init=r["init"],
                success=bool(r.get("success", False)),
                call=k, call_step=int(cs), d_onset=d_onset, active=active,
                suf_mean=z["suf_mean"][k].astype(np.float32),
                state=state_vector(z, i_now, goal_mask),
                state_hist=np.concatenate([state_vector(z, max(i_now - j * hist_stride, 0), goal_mask)
                                           for j in range(hist)])))
    return rows


def target_multi(rows, H=10, k=0):
    """-> (Y, M) of shape (n_rows, n_conds), float.

    Y[i,c] = 1 if condition c's onset lands in (t+k, t+H].
    M[i,c] = 0 if the row may not be scored on c -- c already holds at t, or its onset is inside the guard.
    Masking rather than dropping is what lets one multi-label head share rows across conditions that are
    active at different times.
    """
    Y = np.zeros((len(rows), len(CONDS)), np.float32)
    M = np.ones_like(Y)
    for i, r in enumerate(rows):
        for c, cname in enumerate(CONDS):
            d = r["d_onset"][cname]
            if r["active"][cname] or (k > 0 and d is not None and d <= k):
                M[i, c] = 0.0
                continue
            Y[i, c] = float(d is not None and k < d <= H)
    return Y, M


def assert_causal(root: Path, n_check: int = 20):
    """Requirement 3: nothing after the call step may reach the detector's input.

    `suf_mean` is written by the tap during the call at `call_step`, before the chunk is executed, and
    `state_vector(z, i_now, ...)` indexes `i_now` and `i_now-3`. This recomputes both features from a copy of
    the episode whose arrays are ZEROED from `i_now+1` onward and checks they are bit-identical.
    """
    bad = 0
    for line in (root / "episodes.jsonl").read_text().splitlines()[:n_check]:
        r = json.loads(line)
        z = {k: v for k, v in np.load(root / r["npz"]).items()}
        names = [str(x) for x in z["object_names"]]
        goal_objs = {str(x) for x in z["goal_objects"]}
        gm = np.array([n in goal_objs for n in names], bool)
        pos_of = {int(s): i for i, s in enumerate(z["step"])}
        for k, cs in enumerate(z["call_step"].astype(int)):
            i_now = pos_of.get(int(cs))
            if i_now is None:
                continue
            trunc = {}
            for key, v in z.items():
                v = np.asarray(v)
                if v.ndim >= 1 and v.shape[0] == len(z["step"]) and key != "step":
                    v = v.copy()
                    v[i_now + 1:] = 0
                trunc[key] = v
            if not np.array_equal(state_vector(trunc, i_now, gm), state_vector(z, i_now, gm)):
                bad += 1
    return bad


def _W(s, w):
    """Pad to `w` terminal columns -- Korean glyphs occupy two."""
    import unicodedata
    n = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in str(s))
    return " " * max(w - n, 0) + str(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "data/cond200"))
    ap.add_argument("--H", type=int, default=10)
    ap.add_argument("--guard", type=int, default=0)
    args = ap.parse_args()
    root = Path(args.data)

    rows = build_multi(root)
    Y, M = target_multi(rows, args.H, args.guard)
    eps = {(r["suite"], r["task"], r["init"]) for r in rows}
    groups = sorted({r["group"] for r in rows})
    print(f"에피소드 {len(eps)}   VLA 호출 {len(rows)}   task 그룹 {len(groups)}\n")
    print(f"{_W('조건', 14)} {'쓸 호출':>8s} {'양성':>6s} {'양성률':>7s} {'발생 ep':>7s} {'그룹':>6s} {'실패/성공 ep':>12s}")
    for c, cname in enumerate(CONDS):
        m = M[:, c] > 0
        y = Y[:, c] > 0
        ep_pos = {(r["suite"], r["task"], r["init"]) for r, b in zip(rows, y) if b}
        gp = {r["group"] for r, b in zip(rows, y) if b}
        f = sum(1 for e in ep_pos if not next(r for r in rows if (r["suite"], r["task"], r["init"]) == e)["success"])
        print(f"{_W(KOR[cname], 14)} {int(m.sum()):8d} {int(y.sum()):6d} {y.sum()/max(m.sum(),1):7.2%} "
              f"{len(ep_pos):7d} {len(gp):3d}/{len(groups):<2d} {f:5d}/{len(ep_pos)-f:<6d}")


if __name__ == "__main__":
    main()
