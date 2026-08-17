"""End-to-end check against REAL WASAPI loopback, generating its own audio.

Synthesises a bigroom-shaped signal (breakdown -> build -> drop) out the default
output device, so the loopback path, the spectrum and the drop detector are all
exercised without depending on a music player being open.

Also verifies the silence path: audio is stopped partway, and the detector must
fall back to CHILL with the bars dropping away.
"""
import importlib.util
import threading
import time

import numpy as np
import sounddevice as sd

import os
SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "anime_rave_dancer_gui.py")
spec = importlib.util.spec_from_file_location("d", SRC)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

RATE = 48000
BPM = 128.0
BEAT = 60.0 / BPM

state = {"phase": "quiet", "t0": time.perf_counter()}


def synth(outdata, frames, _time_info, _status):
    t = (np.arange(frames) + synth.n) / RATE
    synth.n += frames
    phase = state["phase"]
    if phase in ("stop", "cut"):
        # The cut is not digital silence -- a little room tone remains, which is
        # what the detector must cope with.
        outdata[:] = 0.0 if phase == "stop" else 0.004 * np.sin(
            2 * np.pi * 180.0 * t).reshape(-1, 1) * np.ones((1, 2))
        return

    sig = np.zeros(frames)
    if phase == "build":
        # Riser: energy sweeping upward with the sub deliberately absent -- the
        # arrangement the predictor keys on. Built from high partials rather
        # than white noise: white noise fills 30-110 Hz too, which keeps sub/hi
        # above the build threshold and hides the riser from the detector.
        prog = min(1.0, (time.perf_counter() - state["t0"]) / 8.0)
        sweep = 2000.0 + 9000.0 * prog ** 1.5
        for k in range(1, 7):
            sig += (0.11 / k) * prog * np.sin(2 * np.pi * sweep * k * 0.37 * t)
        # Snare roll: amplitude modulation that doubles in rate as it climbs.
        roll = 4.0 * (1.0 + 3.0 * prog)
        sig *= 0.55 + 0.45 * np.abs(np.sin(np.pi * roll * t))
        outdata[:] = np.clip(sig, -1, 1).reshape(-1, 1) * np.ones((1, 2))
        return
    if phase in ("breakdown", "drop"):
        # Pad chord: mids only, no sub -- what a breakdown looks like to the
        # 30-110 Hz detector band.
        for f in (220.0, 277.2, 330.0):
            sig += 0.10 * np.sin(2 * np.pi * f * t)
    if phase == "drop":
        # Four-on-the-floor kick: 55 Hz body with a fast decay envelope.
        beat_pos = np.mod(t, BEAT)
        env = np.exp(-beat_pos * 26.0)
        sig += 0.85 * env * np.sin(2 * np.pi * 55.0 * t)
        sig += 0.30 * np.sin(2 * np.pi * 110.0 * t) * env
        # Saw lead so the upper bars have something to show.
        for k, f in enumerate((440.0, 660.0, 880.0, 1320.0, 2640.0)):
            sig += 0.10 / (k + 1) * np.sin(2 * np.pi * f * t)
    outdata[:] = np.clip(sig, -1.0, 1.0).reshape(-1, 1) * np.ones((1, 2))


synth.n = 0

beat = m.Beat()
worker = threading.Thread(target=m.audio_worker, args=(beat, 62), daemon=True)
worker.start()

eq = m.Equalizer(748, 239, 2.0)
log = []

stream = sd.OutputStream(samplerate=RATE, channels=2, callback=synth,
                         blocksize=1024)
stream.start()
print("output stream started on:", sd.query_devices(sd.default.device[1])["name"])

# Riser then a one-beat cut before each drop -- the arrangement bigroom
# actually uses, and what the predictor keys on.
script = [("drop", 10.0), ("breakdown", 5.0), ("build", 8.0), ("cut", 0.5),
          ("drop", 12.0), ("breakdown", 4.0), ("build", 7.0), ("cut", 0.5),
          ("drop", 10.0), ("stop", 5.0)]
t_start = time.perf_counter()
for phase, dur in script:
    state["phase"] = phase
    state["t0"] = time.perf_counter()
    p0 = time.perf_counter()
    while time.perf_counter() - p0 < dur:
        time.sleep(1 / 45.0)
        now = time.perf_counter()
        silent = now - beat.last_audio > m.SILENCE_S
        eq.update(None if silent else beat.bands, 1 / 45.0)
        log.append((now - t_start, phase,
                    "CHILL" if silent else beat.state,
                    beat.drive, float(eq.levels.mean()),
                    float(eq.levels.max()), silent, beat.section,
                    beat.bpm, beat.predict_in))
stream.stop()
stream.close()
beat.stop = True

print("\n%-6s %-10s %-6s %-6s %6s %7s %6s %8s"
      % ("t", "playing", "state", "sect", "drive", "eq.mean", "bpm", "predict"))
for i in range(0, len(log), 14):
    t, ph, st, dr, mn, mx, si, sec, bpm, pr = log[i]
    print("%5.1f  %-10s %-6s %-6s %6.2f %7.2f %6.0f %8s%s"
          % (t, ph, st, sec, dr, mn, bpm, ("%.1f" % pr) if pr else "-",
             "  <- silent" if si else ""))

# --- assertions ---------------------------------------------------------
fail = []


def window(phase_name, occurrence, skip=2.0):
    """Samples inside the Nth run of a phase, skipping its first `skip` s."""
    runs, cur = [], None
    for row in log:
        if row[1] != cur:
            cur = row[1]
            runs.append([])
        runs[-1].append(row)
    hits = [r for r in runs if r and r[0][1] == phase_name]
    if len(hits) <= occurrence:
        return []
    run = hits[occurrence]
    t0 = run[0][0]
    return [r for r in run if r[0] - t0 >= skip]


if beat.error:
    fail.append("audio worker error: %s" % beat.error)

drop2 = window("drop", 1)
brk1 = window("breakdown", 0, skip=0.0)
brk2 = window("breakdown", 1)
stopw = window("stop", 0, skip=1.5)

# Cold start: the peak hold has no reference yet, so without the warm-up guard
# the opening breakdown reads as full drive and latches a false RAVE.
if brk1:
    early = [r for r in brk1 if r[0] < m.DET_WARMUP_S]
    rave_early = sum(1 for r in early if r[2] == "RAVE")
    print("\ncold start: %d/%d samples in the first %.0fs were RAVE"
          % (rave_early, len(early), m.DET_WARMUP_S))
    if rave_early:
        fail.append("false RAVE during warm-up (%d samples)" % rave_early)

if drop2:
    rave_frac = sum(1 for r in drop2 if r[2] == "RAVE") / len(drop2)
    print("\ndrop  #2: RAVE %.0f%% of samples, eq.mean %.2f"
          % (rave_frac * 100, np.mean([r[4] for r in drop2])))
    if rave_frac < 0.8:
        fail.append("detector did not hold RAVE through the drop (%.0f%%)" % (rave_frac * 100))
    if np.mean([r[4] for r in drop2]) < 0.05:
        fail.append("spectrum flat during the drop -- bars not responding")
if brk2:
    rave_frac = sum(1 for r in brk2 if r[2] == "RAVE") / len(brk2)
    print("break #2: RAVE %.0f%% of samples, eq.mean %.2f"
          % (rave_frac * 100, np.mean([r[4] for r in brk2])))
    if rave_frac > 0.35:
        fail.append("detector latched RAVE during the breakdown (%.0f%%)" % (rave_frac * 100))
if stopw:
    # Two distinct silences reach this code by different routes, and the
    # contract is the same for both, so assert the outcome not the mechanism:
    #   * endpoint idle (no app playing) -- reads block, staleness fires
    #   * an app playing digital zeros   -- reads flow, levels decay to nothing
    # This harness keeps its output stream open, so it exercises the second.
    sil = sum(1 for r in stopw if r[6]) / len(stopw)
    last_eq = stopw[-1][4]
    tail = stopw[len(stopw) // 2:]
    print("stopped : staleness fired on %.0f%% of samples (0%% expected here --"
          " the output stream stays open and feeds zeros)" % (sil * 100))
    print("          final eq.mean %.3f, tail state %s" % (last_eq, tail[-1][2]))
    if last_eq > 0.02:
        fail.append("bars did not fall away during silence (%.3f)" % last_eq)
    if any(r[2] == "RAVE" for r in tail):
        fail.append("state did not return to CHILL after audio stopped")

# --- prediction + flicker, the two things this change is for -----------------
onsets, prev = [], None
for row in log:
    if row[1] == "drop" and prev != "drop":
        onsets.append(row[0])
    prev = row[1]
print("\ndrop-onset timing (scripted onset -> RAVE on screen):")
for k, ot in enumerate(onsets):
    after = [r for r in log if r[0] >= ot - 4.0 and r[2] == "RAVE"]
    if not after:
        fail.append("drop %d at %.1fs: never fired" % (k + 1, ot))
        continue
    lat = after[0][0] - ot
    note = "  <- predicted, ahead of the drop" if lat < -0.05 else ""
    print("   drop %d at %5.1fs -> RAVE at %5.1fs (%+.2fs)%s"
          % (k + 1, ot, after[0][0], lat, note))
    if k > 0 and lat > 2.0:
        fail.append("drop %d: RAVE %.2fs late" % (k + 1, lat))

# Was the model in BUILD, with a countdown, before each drop? This is the whole
# point of the change: without it, firing can only ever be reactive.
builds = [r for r in log if r[7] == "BUILD"]
counted = [r for r in builds if r[9] is not None]
print("BUILD detected in %d samples (%.1fs); countdown ran in %d"
      % (len(builds), len(builds) / 45.0, len(counted)))
if not builds:
    fail.append("riser never recognised -- prediction path is dead")
elif not counted:
    fail.append("BUILD seen but no countdown -- tempo never locked during it")

runs, cur, start = [], log[0][2], log[0][0]
for r in log[1:]:
    if r[2] != cur:
        runs.append((cur, r[0] - start))
        cur, start = r[2], r[0]
runs.append((cur, log[-1][0] - start))
print("picture runs: " + ", ".join("%s %.1fs" % (v, d) for v, d in runs))
short = [(v, d) for v, d in runs[1:-1] if d < 2.4]
if short:
    fail.append("picture flicker: %s" % short)

if fail:
    print("\nFAILED:")
    for f in fail:
        print("  -", f)
    raise SystemExit(1)
print("\nOK - real loopback: drops predicted, breakdowns rejected, no flicker")
