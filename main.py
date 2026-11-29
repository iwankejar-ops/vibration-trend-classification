#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line per case: {"timestamps": [...], "values": [...]}
(elapsed days, strictly increasing; positive amplitudes) and writes one
JSON line {"label": ..., "onset_time": ...} per case.

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.  Onset is the time the baseline first departs; null
when there is no change.

Method (standard library only):
  * work in log10 amplitude, so multiplicative changes are additive;
  * split off low "floor" readings logged during inactive periods by the
    largest well-separated gap in the sorted log values;
  * drop isolated sensor glitches by a neighbour-median test;
  * robust noise from successive differences (immune to level shifts);
  * median smoothing, then recursive binary segmentation (t-test on
    segment means) to find level regimes;
  * baseline = first long segment; a lasting departure, a spike, or a
    tail-only departure is then classified against the brief's rules,
    including the insufficient-data rules A, B and C and the confirmed-
    change requirements (enough readings before and after onset).
"""

import json
import math
import os
import sys
from pathlib import Path


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def _mad(xs, med):
    return median([abs(x - med) for x in xs])


def _floor_split(lg, t):
    """Return the log threshold separating low floor readings, or None.

    The floor cluster (inactive-period readings) sits below the active
    mass.  Among gaps in the sorted log values whose low side holds at
    most 60% of the readings, take the largest one that also satisfies:
    the low side's median is at most 0.35x the high side's median, and
    the low readings are interleaved in time with the active ones (a
    step's low side is all early, so it is not a floor).  The gap need
    only be 0.15 in log10: a floor can sit close under a low baseline
    (dev-7: gap 0.19, ratio 0.22).
    """
    n = len(lg)
    s = sorted(lg)
    order = sorted(range(n), key=lambda i: lg[i])
    tspan = t[-1] - t[0] if n > 1 else 0.0
    best = None
    for k in range(n - 1):
        if k + 1 > 0.6 * n:
            break
        gap = s[k + 1] - s[k]
        if gap < 0.15:
            continue
        lo_med = median(s[:k + 1])
        hi_med = median(s[k + 1:])
        if lo_med - hi_med > math.log10(0.35):
            continue
        lo_t = [t[i] for i in order[:k + 1]]
        up_t = [t[i] for i in order[k + 1:]]
        if max(lo_t) <= min(up_t) + 0.15 * tspan:
            continue
        if best is None or gap > best[0]:
            best = (gap, k)
    if best is not None:
        return s[best[1]]
    # Second pass: a very large gap (>= 0.70 dex, i.e. a >= 5x jump)
    # whose low side is all early is accepted as a floor split ONLY
    # when the high side is already insufficient on its own (fewer
    # than 15 readings or spanning under 14 days): an end-of-series
    # jump with too little post-jump evidence is insufficient_data
    # either way, and this keeps the short active tail from being
    # read as a confirmed change.  A step/spike with a long enough
    # high side is NOT split, so its own classification is untouched.
    best = None
    for k in range(n - 1):
        if k + 1 > 0.6 * n:
            break
        gap = s[k + 1] - s[k]
        if gap < 0.70:
            continue
        lo_med = median(s[:k + 1])
        hi_med = median(s[k + 1:])
        if lo_med - hi_med > math.log10(0.35):
            continue
        up_t = [t[i] for i in order[k + 1:]]
        n_hi = len(up_t)
        span_hi = max(up_t) - min(up_t) if n_hi > 1 else 0.0
        if n_hi >= 15 and span_hi >= 14:
            continue
        if best is None or gap > best[0]:
            best = (gap, k)
    if best is None:
        return None
    return s[best[1]]


def _smooth(gy, win=3):
    m = len(gy)
    out = []
    for j in range(m):
        a = max(0, j - win)
        b = min(m, j + win + 1)
        out.append(median(gy[a:b]))
    return out


def _segment(sm):
    """Recursive binary segmentation on the smoothed log series.

    Returns a list of segments {"a", "b", "lvl", "t0", "t1"} over the
    index range of sm (times are filled in by the caller).
    """
    m = len(sm)
    pref = [0.0]
    pref2 = [0.0]
    for s in sm:
        pref.append(pref[-1] + s)
        pref2.append(pref2[-1] + s * s)

    def stats(a, b):
        cnt = b - a
        mean = (pref[b] - pref[a]) / cnt
        var = max((pref2[b] - pref2[a]) / cnt - mean * mean, 1e-12)
        return mean, var

    def best_split(a, b):
        best = None
        for k in range(a + 6, b - 5):
            nl, nr = k - a, b - k
            ml, vl = stats(a, k)
            mr, vr = stats(k, b)
            d = abs(mr - ml)
            if d < 0.06:
                continue
            se = math.sqrt(vl / nl + vr / nr)
            if d / max(se, 1e-9) < 8:
                continue
            score = d * math.sqrt(nl * nr / (nl + nr))
            if best is None or score > best[0]:
                best = (score, k)
        return best[1] if best else None

    splits = []

    def recurse(a, b, depth):
        if depth >= 12 or b - a < 12:
            return
        k = best_split(a, b)
        if k is None:
            return
        splits.append(k)
        recurse(a, k, depth + 1)
        recurse(k, b, depth + 1)

    recurse(0, m, 0)
    bounds = [0] + sorted(splits) + [m]
    segs = []
    for x in range(len(bounds) - 1):
        a, b = bounds[x], bounds[x + 1]
        segs.append({"a": a, "b": b, "lvl": median(sm[a:b])})
    return segs


def classify(t, v, _debug=False):
    """Return (label, onset_time or None) for one series."""
    n = len(t)
    lg = [math.log10(x) for x in v]

    # ---- floor readings (inactive periods) ----
    thr = _floor_split(lg, t)
    floor = [lg[i] <= thr for i in range(n)] if thr is not None else [False] * n
    active = [i for i in range(n) if not floor[i]]
    na = len(active)
    # Rule A: fewer than 15 active readings.
    if na < 15:
        return "insufficient_data", None
    # Rule B: active span under 14 days.
    span_a = t[active[-1]] - t[active[0]]
    if span_a < 14:
        return "insufficient_data", None

    # ---- glitches: isolated spikes against a calm neighbourhood ----
    ay = [lg[i] for i in active]
    glitch = [False] * na
    for j in range(na):
        nb = []
        for d in (1, 2, 3):
            if j - d >= 0:
                nb.append(ay[j - d])
            if j + d < na:
                nb.append(ay[j + d])
        if len(nb) < 2:
            continue
        if max(nb) - min(nb) < 0.35 and abs(ay[j] - median(nb)) > 0.45:
            glitch[j] = True
    gidx = [active[j] for j in range(na) if not glitch[j]]
    gt = [t[i] for i in gidx]
    gy = [lg[i] for i in gidx]
    m = len(gt)

    # ---- robust noise from successive differences (level-shift immune) ----
    diffs = [gy[j + 1] - gy[j] for j in range(m - 1)]
    dmed = median(diffs) if diffs else 0.0
    noise = 1.4826 * _mad(diffs, dmed) / math.sqrt(2.0) if diffs else 0.04
    noise = min(max(noise, 0.04), 0.35)
    # fast (measurement) noise: used for onset/spike thresholds, where a
    # slow baseline wander must not raise the bar for a fast departure
    noise_fast = noise

    sm = _smooth(gy)
    segs = _segment(sm)
    for s in segs:
        s["t0"] = gt[s["a"]]
        s["t1"] = gt[s["b"] - 1]

    # ---- baseline: first segment with >=6 readings spanning >=10 days ----
    base_seg = segs[0]
    for s in segs:
        if (s["b"] - s["a"]) >= 6 and (s["t1"] - s["t0"]) >= 10:
            base_seg = s
            break
    L0 = base_seg["lvl"]
    base_sm = sm[base_seg["a"]:base_seg["b"]]
    noise = max(noise, 3 * _mad(base_sm, L0)) if base_sm else noise
    noise = min(noise, 0.35)
    L_last = segs[-1]["lvl"]
    L_max = max(s["lvl"] for s in segs)
    if _debug:
        print(f"  floor_thr={thr} na={na} span={span_a:.1f} noise={noise:.3f}")
        print(f"  L0={10 ** L0:.3f} L_last={10 ** L_last:.3f} "
              f"L_max={10 ** L_max:.3f} nseg={len(segs)}")
        print("  segs=" + str([(round(s['t0'], 1), round(s['t1'], 1),
                                round(10 ** s['lvl'], 3), s['b'] - s['a'])
                               for s in segs]))

    def confirmed(onset):
        """Confirmed-change gates: enough readings before and after onset."""
        pre = [i for i in active if t[i] < onset]
        post = [i for i in active if t[i] >= onset]
        if len(pre) < 6 or (t[pre[-1]] - t[pre[0]]) < 10 if pre else True:
            return False
        if len(post) < 7 or (t[post[-1]] - onset) < 14:
            return False
        return True

    # (Rule C is checked after the lasting/spike search below: an earlier
    # confirmed change wins over a tail-only departure, per the brief.)

    def walk_back(on):
        """Walk back from index `on` while the smoothed series stays
        above baseline + max(0.06, 2*fast-noise), tolerating single
        dips (two consecutive readings below the threshold stop it).
        A sharp drop of >0.40 in log10 between two smoothed readings
        while walking back is a regime boundary (a jump/step edge, or
        the end of a slow creep before a jump): the departure starts at
        the reading above the drop, not earlier."""
        # The threshold also rises 15% of the total excursion above the
        # baseline: a small pre-rise step/plateau (dev-1: 8.79 -> 11.1,
        # 11% of the excursion, before the real rise at 42.09) must not
        # be mistaken for the departure itself.
        thr_wb = L0 + max(0.06, 2 * noise_fast, 0.15 * (L_last - L0))
        last_above = on
        dips = 0
        j = on
        while j > 0:
            if sm[j - 1] > thr_wb:
                if sm[j] - sm[j - 1] > 0.40:
                    return j
                last_above = j - 1
                dips = 0
            else:
                dips += 1
                if dips >= 2:
                    break
            j -= 1
        return last_above

    def refine_onset(on):
        """For a roughly linear rise, extrapolate the early post-onset
        trend back to the baseline in LINEAR amplitude: a slow linear
        rise crosses the detection threshold days after it really starts.
        Only used when the early and mid post-onset slopes agree in
        linear space (a linear shape); a step, an accelerating or a
        decelerating rise keeps the walk-back onset."""
        t_wb = gt[on]
        span_post = gt[-1] - t_wb
        if span_post < 10:
            return t_wb
        lin = [10 ** s for s in sm]
        l0_lin = 10 ** L0

        def slope(t0, t1):
            a = [lin[j] for j in range(m) if t0 <= gt[j] < t1]
            if len(a) < 3:
                return None
            h = max(1, len(a) // 3)
            return (median(a[-h:]) - median(a[:h])) / max(t1 - t0, 1e-9)

        s_a = slope(t_wb, t_wb + 0.25 * span_post)
        s_b = slope(t_wb + 0.25 * span_post, t_wb + 0.5 * span_post)
        if s_a is None or s_b is None or s_a <= 0.01 * l0_lin:
            return t_wb
        if not (0.8 < s_a / max(s_b, 1e-9) < 1.25):
            return t_wb
        ref = [lin[j] for j in range(m)
               if t_wb <= gt[j] < t_wb + 0.25 * span_post]
        if not ref:
            return t_wb
        t_ref = t_wb + 0.125 * span_post
        t_ex = t_ref - (median(ref) - l0_lin) / s_a
        return min(max(t_ex, t_wb - 0.5 * span_post), t_wb)

    # ---- lasting change: end level stays well above baseline ----
    if (L_last - L0) >= 0.06 and (L_last - L0) >= 1.5 * noise \
            and (L_max - L_last) < 0.5 * max(L_max - L0, 1e-9):
        # Walk back from the first reading of the last (elevated)
        # segment: starting from a segment boundary is wrong, because
        # the segment straddling the onset has a mixed (intermediate)
        # level and its first reading can sit well before the onset.
        on = walk_back(segs[-1]["a"])
        onset = refine_onset(on)
        if not confirmed(onset):
            if sm[-1] <= L0 + noise and sm[-2] <= L0 + noise:
                return "no_change", None
            return "insufficient_data", None
        span_post = gt[-1] - onset
        early = [sm[j] for j in range(m) if onset <= gt[j] <= onset + 0.3 * span_post]
        late = [sm[j] for j in range(m) if gt[j] >= onset + 0.7 * span_post]
        lev_e = median(early) if early else L_last
        lev_l = median(late) if late else L_last
        # rise if the late level keeps climbing well past the early one,
        # relative to the total rise; a step flattens out instead.
        lab = "sustained_rise" if (lev_l - lev_e) > 0.35 * (lev_l - L0) \
            else "step_stable"
        return lab, onset

    # ---- spike: a multi-reading, multi-day elevation that recovers ----
    # Runs are read on the raw de-glitched values: median smoothing
    # would dilute a short spike.  Recovery is judged generously: the
    # series ends near baseline (a step/rise never reaches this block),
    # or several readings right after the run are back near baseline.
    spike_thr = L0 + max(0.15, 3 * noise_fast)
    rec_thr = L0 + max(0.15, 3 * noise_fast)
    recovered_end = L_last <= rec_thr
    best_run = None
    j = 0
    while j < m:
        if gy[j] > spike_thr:
            k = j
            while k < m and gy[k] > spike_thr:
                k += 1
            run = list(range(j, k))
            if len(run) >= 4 and (gt[run[-1]] - gt[run[0]]) >= 2:
                med_run = median([gy[q] for q in run])
                after = [gy[q] for q in range(k, min(m, k + 6))]
                rec = sum(1 for y in after if y <= rec_thr)
                if med_run >= L0 + max(0.18, 3 * noise_fast) \
                        and (recovered_end or rec >= 3):
                    if best_run is None or med_run > best_run[0]:
                        best_run = (med_run, run)
            j = k
        else:
            j += 1
    if best_run is not None:
        run = best_run[1]
        onset = gt[run[0]]
        if confirmed(onset):
            return "spike_recovery", onset

    # ---- Rule C: a clear upward departure ONLY at the very end, with
    # 2-5 elevated active readings, inside the last 7 days.  Read on the
    # raw de-glitched values: median smoothing hides a 2-5 reading tail.
    # A restart transient (decays back) or a return to an earlier high
    # regime does not trigger C; an earlier confirmed change was already
    # returned above. ----
    raw_thr = L0 + max(0.15, 3 * noise_fast)
    last_base = -1
    for j in range(m):
        if gy[j] <= raw_thr:
            last_base = j
    if last_base >= 0 and last_base < m - 1:
        elev = [j for j in range(last_base + 1, m) if gy[j] > raw_thr]
        if 2 <= len(elev) <= 5:
            tail_med = median([gy[j] for j in elev])
            decayed = sm[-1] <= L0 + noise and sm[-2] <= L0 + noise
            known_high = any(
                abs(s["lvl"] - tail_med) < max(0.10, 2 * noise)
                for s in segs[:-1]
            )
            if not decayed and not known_high:
                # midpoint uses full active timestamps (glitches included)
                t_first = gt[elev[0]]
                pre_act = [t[i] for i in active if t[i] < t_first]
                if pre_act:
                    mid = 0.5 * (pre_act[-1] + t_first)
                    if t[active[-1]] - mid < 7:
                        return "insufficient_data", None

    # ---- tail departure that never confirmed ----
    if (L_last - L0) >= 0.06:
        if sm[-1] <= L0 + noise and sm[-2] <= L0 + noise:
            return "no_change", None
        return "insufficient_data", None
    return "no_change", None


def main():
    in_dir = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    out_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(in_dir.glob("*.in")):
        try:
            case = json.loads(path.read_text(encoding="utf-8"))
            label, onset = classify(case["timestamps"], case["values"])
        except Exception as exc:  # a crash loses the case; fall back safe
            print(f"error on {path.name}: {exc}", file=sys.stderr)
            label, onset = "no_change", None
        out = {"label": label, "onset_time": onset}
        (out_dir / (path.stem + ".out")).write_text(
            json.dumps(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
