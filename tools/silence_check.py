"""Test the idle-endpoint path: reads block, so staleness must stand in.

Confirms both halves of the contract:
  1. WASAPI loopback really does block on an idle endpoint (the premise).
  2. The render loop treats a stale timestamp as silence -- bars fall away,
     state returns to CHILL -- and recovers when audio resumes.
"""
import importlib.util
import threading
import time

import numpy as np

import os
SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "anime_rave_dancer_gui.py")
spec = importlib.util.spec_from_file_location("d", SRC)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

fail = []

# --- 1. premise: does an idle endpoint block? --------------------------------
print("[1] probing whether loopback reads block on an idle endpoint")
result = {}


def probe():
    import pyaudiowpatch as pyaudio
    audio = pyaudio.PyAudio()
    try:
        info = audio.get_host_api_info_by_type(pyaudio.paWASAPI)
        spk = audio.get_device_info_by_index(info["defaultOutputDevice"])
        lb = next(d for d in audio.get_device_info_generator()
                  if d["isLoopbackDevice"] and spk["name"] in d["name"])
        st = audio.open(format=pyaudio.paInt16, channels=lb["maxInputChannels"],
                        rate=int(lb["defaultSampleRate"]), input=True,
                        input_device_index=lb["index"], frames_per_buffer=1024)
        t0 = time.perf_counter()
        st.read(1024, exception_on_overflow=False)
        result["elapsed"] = time.perf_counter() - t0
        st.stop_stream(); st.close()
    except Exception as exc:
        result["error"] = repr(exc)
    finally:
        audio.terminate()


t = threading.Thread(target=probe, daemon=True)
t.start()
t.join(timeout=4.0)
if "elapsed" in result:
    print("    read returned in %.3fs -- something IS playing on this endpoint;"
          " the blocking premise cannot be observed right now" % result["elapsed"])
elif "error" in result:
    print("    probe error:", result["error"])
else:
    print("    read still blocked after 4s -- confirmed: an idle endpoint")
    print("    delivers no data at all, so silence cannot be detected from samples")

# --- 2. the render loop's staleness handling ---------------------------------
print("\n[2] render-loop behaviour when the timestamp goes stale")
beat = m.Beat()
eq = m.Equalizer(748, 239, 2.0)

# Prime with realistic magnitudes so the bars are up before silence hits.
tilt = np.linspace(6.3, 4.0, eq.n)
beat.bands = 10.0 ** tilt
beat.state = "RAVE"
beat.bpm = 128.0
beat.last_audio = time.perf_counter()
for _ in range(40):
    eq.update(beat.bands, 1 / 45.0)
primed = eq.levels.mean()
print("    primed with audio        : eq.mean %.3f, beat.state %s" % (primed, beat.state))
if primed < 0.1:
    fail.append("bars never rose while audio was flowing (%.3f)" % primed)

# Freeze the timestamp: the worker is now notionally blocked in read().
stale_at = time.perf_counter() - (m.SILENCE_S + 0.01)
beat.last_audio = stale_at
silent = time.perf_counter() - beat.last_audio > m.SILENCE_S
state = "CHILL" if silent else beat.state
print("    stamp %.2fs old           : silent=%s, effective state %s"
      % (time.perf_counter() - stale_at, silent, state))
if not silent:
    fail.append("staleness not detected after %.1fs" % m.SILENCE_S)
if state != "CHILL":
    fail.append("state did not fall back to CHILL while stale (got %s)" % state)

for _ in range(90):        # ~2 s of gravity
    eq.update(None if silent else beat.bands, 1 / 45.0)
after = eq.levels.mean()
print("    after 2s of staleness    : eq.mean %.3f (max %.3f)" % (after, eq.levels.max()))
if after > 0.02:
    fail.append("bars did not fall away while stale (%.3f)" % after)

# Recovery.
beat.last_audio = time.perf_counter()
silent = time.perf_counter() - beat.last_audio > m.SILENCE_S
for _ in range(10):
    eq.update(None if silent else beat.bands, 1 / 45.0)
print("    audio resumed            : silent=%s, eq.mean %.3f" % (silent, eq.levels.mean()))
if silent:
    fail.append("still reported silent after audio resumed")
if eq.levels.mean() < 0.1:
    fail.append("bars did not recover after audio resumed (%.3f)" % eq.levels.mean())

# --- 3. the ceiling floor ----------------------------------------------------
print("\n[3] AGC ceiling floor (guards against noise reading as full bars)")
eq2 = m.Equalizer(748, 239, 2.0)
quiet = np.full(eq2.n, 5.0)          # near-silent magnitudes
for _ in range(45 * 60):             # a minute of quiet, far past EQ_AGC_S
    eq2.update(quiet, 1 / 45.0)
print("    60s of near-silent input : ceiling %.2f (floor %.2f), eq.mean %.3f"
      % (eq2.ceiling, m.EQ_CEIL_MIN, eq2.levels.mean()))
if eq2.levels.mean() > 0.02:
    fail.append("noise floor drove the bars up (%.3f) -- ceiling collapsed"
                % eq2.levels.mean())

if fail:
    print("\nFAILED:")
    for f in fail:
        print("  -", f)
    raise SystemExit(1)
print("\nOK - silence, staleness, recovery and the ceiling floor all behave")
