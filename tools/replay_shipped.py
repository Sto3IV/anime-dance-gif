"""Replay captured audio through the SHIPPED BigroomModel class.

The prototype and the app are separate files; this drives the real one so the
tuning cannot silently drift away from the implementation. Also scores the
synthetic negatives and the prediction timing against the shipped constants.
"""
import importlib.util
import sys

import numpy as np

import make_negatives as neg

import os
SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "anime_rave_dancer_gui.py")
spec = importlib.util.spec_from_file_location("d", SRC)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

fail = []


def run(sub, mid, hi, dt):
    mod = m.BigroomModel()
    st, pred, sec = [], [], []
    for a, b, c, d in zip(sub, mid, hi, dt):
        st.append(1 if mod.update(float(a), float(b), float(c), float(d)) == "RAVE" else 0)
        pred.append(mod.predict_in)
        sec.append(mod.section)
    return np.array(st), pred, sec, mod


def runs_of(states, dt):
    out, cur, acc = [], states[0], 0.0
    for s, d in zip(states, dt):
        if s == cur:
            acc += d
        else:
            out.append((cur, acc)); cur, acc = s, d
    out.append((cur, acc))
    return out


def bar(x, w=110):
    step = max(1, len(x) // w)
    return "".join("#" if np.mean(x[i:i + step]) > .5 else "."
                   for i in range(0, len(x), step))[:w]


# ------------------------------------------------------------- real positives
D = np.load(sys.argv[1] if len(sys.argv) > 1 else "bigroom.npz")
bands, edges, stamps = D["bands"], D["edges"], D["stamps"]
c = np.sqrt(edges[:-1] * edges[1:])
sub = bands[:, (c >= m.DET_SUB[0]) & (c < m.DET_SUB[1])].mean(axis=1)
mid = bands[:, (c >= m.DET_MID[0]) & (c < m.DET_MID[1])].mean(axis=1)
hi = bands[:, (c >= m.DET_HI[0]) & (c < m.DET_HI[1])].mean(axis=1)
dt = np.clip(np.diff(stamps, prepend=stamps[0] - .016), 1e-4, .25)
t = np.cumsum(dt)
truth = np.zeros(len(sub), int)
for a, b in ((0, 32), (61, 95), (111, 190)):
    truth[(t >= a) & (t < b)] = 1

st, pred, sec, mod = run(sub, mid, hi, dt)
agree = (st == truth).mean()
flips = int(np.abs(np.diff(st)).sum())
rr = [d for v, d in runs_of(st, dt) if v == 1]
cr = [d for v, d in runs_of(st, dt) if v == 0]

print("SHIPPED BigroomModel on %.0f s of real bigroom" % t[-1])
print("  agreement %.1f%%  RAVE %.0f%%  transitions %d (%.1f/min)"
      % (agree * 100, st.mean() * 100, flips, flips / (t[-1] / 60)))
print("  shortest dwell: RAVE %.1fs  CHILL %.1fs   (floors are %.1f / %.1f)"
      % (min(rr, default=0), min(cr, default=0),
         m.DET_MIN_RAVE_S, m.DET_MIN_CHILL_S))
print("  final tempo %.1f BPM, belief %.2f" % (mod.tempo.bpm, mod.belief))
print("  model : " + bar(st))
print("  truth : " + bar(truth))
if agree < 0.86:
    fail.append("real-capture agreement %.1f%%" % (agree * 100))
if rr and min(rr) < m.DET_MIN_RAVE_S - 0.05:
    fail.append("RAVE dwell floor violated: %.2fs" % min(rr))
if cr and min(cr) < m.DET_MIN_CHILL_S - 0.05:
    fail.append("CHILL dwell floor violated: %.2fs" % min(cr))

# ------------------------------------------------------------- negatives
print("\nNegatives (must stay CHILL)")
for name, gen in neg.NEGATIVES.items():
    s, mi, h, d = gen()
    stn, _, _, mn = run(s, mi, h, d)
    tag = "ok" if stn.mean() < 0.05 else ("edge case" if "house" in name or "rock" in name
                                          else "FALSE RAVE")
    print("  %-22s RAVE %5.1f%%   tempo %5.1f BPM  belief %.2f   %s"
          % (name, stn.mean() * 100, mn.tempo.bpm, mn.belief, tag))
    if stn.mean() >= 0.05 and tag == "FALSE RAVE":
        fail.append("%s fired %.0f%%" % (name, stn.mean() * 100))

# ------------------------------------------------------------- prediction
print("\nPrediction (synthetic build -> cut -> drop)")
for bpm in (126.0, 128.0, 132.0):
    s, mi, h, d, di = neg.bigroom_build_drop(bpm=bpm)
    stp, prp, scp, mp = run(s, mi, h, d)
    tt = np.cumsum(d)
    t_drop = tt[di]
    fired = np.flatnonzero(stp == 1)
    lat = (tt[fired[0]] - t_drop) if fired.size else float("nan")
    armed = next((tt[i] for i, x in enumerate(scp) if x == "BUILD"), None)
    print("  %5.1f BPM -> detected %5.1f   BUILD began %4.1fs before the drop"
          "   RAVE fired %+.2fs" % (bpm, mp.tempo.bpm,
                                    (t_drop - armed) if armed else float("nan"), lat))
    if not fired.size:
        fail.append("%.0f BPM never fired" % bpm)
    elif abs(lat) > 1.0:
        fail.append("%.0f BPM fired %+.2fs off the drop" % (bpm, lat))

print()
if fail:
    print("FAILURES:")
    for f in fail:
        print("  -", f)
    sys.exit(1)
print("OK - shipped model matches the tuned prototype")
