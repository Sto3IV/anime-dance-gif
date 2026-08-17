"""Smoke test: drive the real Tk render path without audio, then quit.

Modes:
  pace   -- hold CHILL, measure inter-frame accuracy vs chill.gif's 30 ms delays
  switch -- flip CHILL/RAVE to exercise both clips, the HUD and photo rebinding
  hud    -- toggle the HUD mid-run to prove the strip keeps showing the picture

Verifies by screen-grabbing the real window, so a silent compositing failure
(bars not drawn, strip frozen, picture hidden by the HUD toggle) is caught.
"""
import importlib.util
import statistics
import sys
import time

import numpy as np
from PIL import ImageGrab

import os
SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "anime_rave_dancer_gui.py")
MODE = sys.argv[1] if len(sys.argv) > 1 else "pace"
RUN_SECONDS = 6.0

spec = importlib.util.spec_from_file_location("dancer", SRC)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def fake_audio(beat, n_bars):
    """Synthetic spectrum so the bar-rendering path is actually exercised."""
    t0 = time.time()
    rng = np.random.default_rng(7)
    # Magnitudes on the scale measured from the real capture: log10 ceiling
    # ~6.3 with a ~2.4 in-frame spread, tilting down toward the treble.
    tilt = np.linspace(6.3, 4.0, n_bars)
    while not beat.stop:
        t = time.time() - t0
        phase = t % 3.0
        if MODE in ("switch", "hud"):
            beat.state = "RAVE" if phase > 1.5 else "CHILL"
        wobble = 0.9 * np.sin(2 * np.pi * (t * 2.1 + np.arange(n_bars) / 9.0))
        beat.bands = 10.0 ** (tilt + wobble + rng.normal(0, 0.15, n_bars))
        beat.drive = phase / 3.0
        beat.energy = phase / 3.0
        beat.bpm = 128.0
        beat.belief = 1.0
        beat.section = "DROP" if beat.state == "RAVE" else "BREAK"
        # Must be stamped, exactly as the real worker does: the render loop
        # reads staleness as silence and would otherwise zero the bars.
        beat.last_audio = time.perf_counter()
        time.sleep(0.021)          # matches the real WASAPI chunk cadence


mod.audio_worker = fake_audio
mod.apply_dpi_awareness()

canvas, split_y = mod.canvas_for(2.0)

with mod.timer_resolution(1):
    app = mod.Dancer(canvas, 2.0)

    stats = {"pastes": 0, "ticks": 0, "switches": 0, "err": None}
    gaps, strip_ms, shots = [], [], []
    last_paste = [None]
    last_state = [None]
    real_tick = app.tick

    def counting_tick():
        stats["ticks"] += 1
        before = app.frame_index
        if app.state != last_state[0]:
            last_state[0] = app.state
            stats["switches"] += 1
        t0 = time.perf_counter()
        try:
            real_tick()
        except Exception:
            import traceback
            stats["err"] = traceback.format_exc()
            app.close()
            return
        if app.frame_index != before:
            stats["pastes"] += 1
            now = time.perf_counter()
            if last_paste[0] is not None:
                gaps.append((now - last_paste[0]) * 1000.0)
            last_paste[0] = now
        strip_ms.append((time.perf_counter() - t0) * 1000.0)

    app.tick = counting_tick

    def grab(tag):
        app.root.update_idletasks()
        x, y = app.root.winfo_rootx(), app.root.winfo_rooty()
        img = ImageGrab.grab(bbox=(x, y, x + canvas[0], y + canvas[1]))
        shots.append((tag, img))

    started = [None]
    real_start = app.start

    def timed_start():
        real_start()
        started[0] = time.perf_counter()
        app.root.after(1200, lambda: grab("hud_on"))
        if MODE == "hud":
            app.root.after(2000, app.toggle_hud)
            app.root.after(2600, lambda: grab("hud_off"))
            app.root.after(3200, app.toggle_hud)
            app.root.after(3800, lambda: grab("hud_back"))
        app.root.after(int(RUN_SECONDS * 1000), app.close)

    app.start = timed_start
    app.run()

elapsed = (time.perf_counter() - started[0]) if started[0] else 0.0
print("mode        :", MODE)
print("ticks       : %d  frames drawn: %d  state flips: %d"
      % (stats["ticks"], stats["pastes"], stats["switches"]))
print("elapsed     : %.2fs" % elapsed)
if elapsed:
    print("effective   : %.1f fps drawn, %.0f Hz polled"
          % (stats["pastes"] / elapsed, stats["ticks"] / elapsed))
if len(gaps) > 2:
    gaps.sort()
    print("frame gap   : min %.1f  p50 %.1f  p95 %.1f  max %.1f ms (stdev %.2f)"
          % (gaps[0], statistics.median(gaps), gaps[int(len(gaps) * 0.95)],
             gaps[-1], statistics.pstdev(gaps)))
if strip_ms:
    strip_ms.sort()
    print("tick cost   : p50 %.2f  p95 %.2f  max %.2f ms"
          % (statistics.median(strip_ms), strip_ms[int(len(strip_ms) * .95)],
             strip_ms[-1]))
print("eq          : %d bars, mean height %.2f" % (app.eq.n, app.eq.levels.mean()))

# ---- pixel verification on the real window ----------------------------------
# Bars sit on a fixed 12 px pitch, 8 px wide. Comparing bar columns against gap
# columns detects them structurally, which a whole-strip colour statistic cannot
# -- the picture itself is colourful, so saturation alone proves nothing.
fail = []
eq_h = canvas[1] - split_y
pad = (canvas[0] - (app.eq.n * (app.eq.bar_w + app.eq.gap) - app.eq.gap)) // 2
bar_cols, gap_cols = [], []
for i in range(app.eq.n):
    x0 = pad + i * (app.eq.bar_w + app.eq.gap)
    bar_cols.extend(range(x0, min(canvas[0], x0 + app.eq.bar_w)))
    gap_cols.extend(range(min(canvas[0], x0 + app.eq.bar_w),
                          min(canvas[0], x0 + app.eq.bar_w + app.eq.gap)))

measured = {}
for tag, img in shots:
    a = np.asarray(img.convert("RGB")).astype(int)
    top, strip = a[:split_y], a[split_y:]
    bottom = strip[-max(4, eq_h // 10):]
    colmean = bottom.mean(axis=(0, 2))
    striping = abs(colmean[bar_cols].mean() - colmean[gap_cols].mean())
    measured[tag] = striping
    print("%-9s top mean %5.1f  strip mean %5.1f  bar-vs-gap contrast %5.1f"
          % (tag, top.mean(), strip.mean(), striping))
    if top.mean() < 8:
        fail.append("%s: top half is blank" % tag)
    if strip.mean() < 8:
        fail.append("%s: strip is blank -- picture lost" % tag)

if app.eq.levels.mean() < 0.05:
    fail.append("bars never rose (mean %.3f) -- rendering path not exercised"
                % app.eq.levels.mean())
if "hud_on" in measured and measured["hud_on"] < 8:
    fail.append("hud_on: no bar striping (%.1f) -- bars not drawn"
                % measured["hud_on"])
if "hud_off" in measured:
    # The differential is the real proof: the same window, same picture, with
    # and without bars.
    if measured["hud_off"] > measured["hud_on"] * 0.5:
        fail.append("hud_off: striping %.1f vs %.1f on -- bars not cleared"
                    % (measured["hud_off"], measured["hud_on"]))
    if measured.get("hud_back", 0) < 8:
        fail.append("hud_back: bars did not return (%.1f)" % measured["hud_back"])

if stats["err"]:
    print("\nEXCEPTION IN TICK:\n" + stats["err"])
    sys.exit(1)
if fail:
    print("\nPIXEL CHECKS FAILED:")
    for f in fail:
        print("  -", f)
    sys.exit(1)
print("\nOK")
