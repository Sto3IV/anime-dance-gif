"""Audio-reactive anime dancer -- native borderless window renderer.

Plays chill.gif / rave.gif as actual pictures instead of half-block ANSI art:
true colour, native GIF frame timing, no terminal grid quantisation. Overlays a
cava-style vertical spectrum matching ~/.config/cava/config.

The drop detector is a model of bigroom arrangement rather than a loudness
test -- see BigroomModel. It anticipates drops from the riser that precedes
them, instead of only reacting once one has landed.

Measured against a 210 s capture of the user's playlist, hand-labelled:

    detector                       agreement   transitions   shortest dwell
    original (EMA spike ratio)         66.7%    47 (13/min)          1.4 s
    peak-hold + dynamic gate           94.5%    12 ( 3/min)          2.5 s
    genre model (this one)             88.7%    15 ( 4/min)          3.0 s
    always-RAVE baseline               69.0%     0                     --

The genre model gives up a little agreement against that hand-labelling -- whose
own accuracy is limited, one of its three drop labels proved to be mid-drop
rather than an onset -- and buys three things the previous version could not do:
it predicts drops from the build instead of reacting after the fact, it cannot
flicker (dwell floors both ways), and it declines to fire on material that is
not this genre at all.


Keys: Esc / q / right-click quit, h toggles the HUD, t toggles always-on-top,
drag with the left mouse button.
"""

import argparse
import bisect
import ctypes
import math
import os
import sys
import threading
import time
import tkinter as tk

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageSequence, ImageTk

GIF_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gifs")
CLIP_PATHS = {
    "CHILL": os.path.join(GIF_DIR, "chill.gif"),
    "RAVE": os.path.join(GIF_DIR, "rave.gif"),
}

# Catppuccin Mocha, matching the Windows Terminal scheme.
BASE = "#1E1E2E"
TEXT = "#CDD6F4"
LAVENDER = "#B4BEFE"
RED = "#F38BA8"
PEACH = "#FAB387"
SHADOW = "#11111B"

# Lifted from ~/.config/cava/config so the overlay reads as the same tool:
# 6-stop gradient bottom-to-top, 2:1 bar-to-spacing, gravity falloff.
CAVA_GRADIENT = ("#89b4fa", "#74c7ec", "#a6e3a1", "#f9e2af", "#fab387", "#cba6f7")
EQ_HEIGHT_FRAC = 0.24    # share of the window the spectrum occupies
EQ_ALPHA = 235           # bars are near-opaque but let the picture bleed through
EQ_GRAVITY = 3.2         # normalised height per second^2 on the fall
EQ_F_LO, EQ_F_HI = 50.0, 14000.0
EQ_FFT = 4096            # ~11.7 Hz bins at 48 kHz -- enough for a log low end
EQ_DYN = 2.2             # displayed dynamic range, in log10(magnitude) units
EQ_AGC_S = 6.0           # decay of the running ceiling the bars normalise to
# Backstop on that decay. Real music measures log10 ~5.8-6.7 (p5-p95 over the
# tuning capture); without a floor the ceiling would decay toward 0 during a
# quiet passage and the noise floor would then read as full-height bars.
EQ_CEIL_MIN = 4.0
# WASAPI loopback delivers nothing at all on an idle endpoint -- reads simply
# block -- so "no data" is how silence is observed rather than zero samples.
SILENCE_S = 0.5          # no audio for this long: drop the bars away
# The picture waits longer than the bars do. Bars falling early is invisible;
# the picture flipping on a brief stall (a track change, a seek, a buffer hiccup)
# reads as a glitch, because it switches back a moment later.
PICTURE_SILENCE_S = 2.5
RESYNC_S = 1.0           # past this gap, the musical context is stale

# Drop detector -- see BigroomModel for the design and the measurements.
DET_FFT = 2048           # ~23 Hz bins; enough to separate sub from low mids
DET_SUB = (30.0, 110.0)  # kick fundamental + sub tail
DET_MID = (250.0, 2000.0)
DET_HI = (4000.0, 14000.0)

GRID_FS = 50.0           # analysis grid for tempo; chunks arrive around 47/s
GRID_S = 12.0
N_GRID = int(GRID_FS * GRID_S)

TEMPO_WIN_S = 8.0        # 6 s measurably under-separates; 8 s is the win
TEMPO_EVERY_S = 0.25     # autocorrelation is O(n^2); no need to run per chunk
BPM_SEARCH = (60.0, 200.0)
BPM_LO, BPM_HI = 120.0, 140.0     # bigroom band, after octave folding
TEMPO_CONF = 0.20
# Tempo evidence accumulates rather than being sampled. A bigroom track holds
# one tempo start to finish, so a confident in-band reading is evidence about
# the whole track -- it has to survive the breakdown, where there is no kick to
# lock onto. Fast to convince, slow to forget.
BELIEF_RISE_S = 3.0
BELIEF_FALL_S = 60.0
BELIEF_MIN = 0.10

SUBMID_DROP = 1.5        # sub/mid marking a sub-dominant passage
DET_ENTER = 0.72
TEMPO_HELP = 0.10        # threshold relief once the pulse says bigroom
DET_EXIT = 0.47
DET_MIN_RAVE_S = 3.0     # dwell floors, both ways: these stop the picture
DET_MIN_CHILL_S = 2.5    # flickering, whatever the audio does
DET_EXIT_DEBOUNCE_S = 1.3
DET_WARMUP_S = 4.0       # the peak hold needs a reference before it can judge
DET_PEAK_DECAY_S = 25.0
DET_ATTACK_S = 0.10      # rides over the ~470 ms gap between 128 BPM kicks
DET_RELEASE_S = 0.60

# "The sub has dropped out" is judged on 0.5 s means from the analysis grid,
# not on single chunks. Per chunk the sub/hi ratio is far too noisy -- measured
# across a real riser it satisfied the test in only 57% of samples (p50 0.43 but
# ranging 0.04-4.08), so the build accumulated in fits and took ~7 s to arm, by
# which point the drop had already landed. Comparing against the peak hold
# instead was worse: it holds through every breakdown, not just risers, and so
# armed the predictor almost continuously.
BUILD_RATIO = 0.60
BUILD_MIN_S = 1.6
BUILD_RISE = 1.15        # HF must actually be climbing, not merely present
BUILD_DECAY = 1.5        # risers are intermittent; do not punish a gap harshly
DROP_JUMP = 4.0          # sub jump over the build level that means "landed"
DROP_DRIVE_MIN = 0.45    # ... and it must be loud against the track's own peak
# The prediction itself. Bigroom nearly always cuts to near-silence for a beat
# or two at the top of a riser, immediately before the drop -- so the cut is a
# detectable event with real lead, rather than an extrapolation. (Extrapolating
# from the bar grid needs downbeat tracking; without it "time to the next bar
# line" says nothing about when the build ENDS, which is the quantity wanted.)
BUILD_ARM_S = 3.0        # a riser must be this mature before its cut counts
CUT_FALL = 0.45          # HF collapsing to this fraction of the riser = the cut
PREDICT_HOLD_S = 2.5     # if no drop lands within this, the guess was wrong
TYPICAL_BUILD_BARS = 8   # for the HUD countdown only; builds are 8 or 16 bars

MARGIN = 48              # gap from the screen edge on first placement
HUD_INTERVAL = 1 / 45.0  # the spectrum wants a higher refresh than the GIF
# Ceiling on how long a tick may sleep. Only a floor on responsiveness: the loop
# normally wakes exactly when the next GIF frame or spectrum update is due, so
# this bounds the wait when neither is pending.
MAX_SLEEP_MS = 40


def apply_dpi_awareness():
    """Map window pixels 1:1 to physical pixels.

    Tk 8.6 is DPI-unaware, so without this Windows bitmap-stretches the window
    under any display scaling -- re-introducing the exact blur this renderer
    exists to remove.
    """
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # per-monitor v2
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def timer_resolution(ms=1):
    """Raise the multimedia timer resolution, as media players do.

    Windows' default scheduler tick is ~15.6 ms, and Tk's after() rides on it --
    so after(8) actually fires at ~15.6 ms and 30 ms GIF frames land up to half
    a frame late. Requesting 1 ms restores accurate frame pacing. Must be
    released with timeEndPeriod or the raised rate leaks system-wide.
    """
    class _Period:
        def __enter__(self):
            self.ok = False
            try:
                self.ok = ctypes.windll.winmm.timeBeginPeriod(ms) == 0
            except Exception:
                pass
            return self

        def __exit__(self, *_exc):
            if self.ok:
                try:
                    ctypes.windll.winmm.timeEndPeriod(ms)
                except Exception:
                    pass
            return False

    return _Period()


# --------------------------------------------------------------------------
# Clip decoding
# --------------------------------------------------------------------------

class Clip:
    """One GIF as pre-scaled RGB frames, split at the spectrum's top edge.

    The split exists for performance, not aesthetics: the spectrum overlay
    refreshes faster than the GIF does, and Tk can only paste a whole photo at
    once. Two stacked photos let the overlay rewrite a 239-px strip (1.8 ms)
    instead of the full 996-px frame (4.7 ms) on every spectrum update.
    """

    __slots__ = ("top", "strip", "ends", "total_ms", "size", "split_y")

    def __init__(self, top, strip, ends, size, split_y):
        self.top = top
        self.strip = strip
        self.ends = ends
        self.total_ms = ends[-1]
        self.size = size
        self.split_y = split_y

    def frame_at(self, elapsed_ms):
        """(index, ms_remaining) for a looping timeline.

        Frame i spans [ends[i-1], ends[i]), so bisect_right lands on the frame
        whose end is the next boundary -- ms_remaining is always positive.
        """
        t = elapsed_ms % self.total_ms
        index = min(bisect.bisect_right(self.ends, t), len(self.top) - 1)
        return index, self.ends[index] - t

    @property
    def bytes_resident(self):
        w, h = self.size
        return w * h * 3 * len(self.top)


def scaled_size(path, scale):
    """Read a GIF's geometry without decoding any frames."""
    with Image.open(path) as im:
        w, h = im.size
    return max(1, round(w * scale)), max(1, round(h * scale))


def load_clip(path, scale, canvas, split_y):
    """Decode, scale, letterbox onto the shared canvas size, and split."""
    top = []
    strip = []
    delays = []
    cw, ch = canvas
    with Image.open(path) as im:
        src = im.size
        target = (max(1, round(src[0] * scale)), max(1, round(src[1] * scale)))
        for frame in ImageSequence.Iterator(im):
            duration = frame.info.get("duration", 100)
            # Browser-safety clamp: 0/10 ms delays mean "as fast as possible",
            # which every real player renders as 100 ms.
            delays.append(100 if duration <= 10 else duration)
            # convert() detaches from the shared iterator buffer.
            rgb = frame.convert("RGB")
            if target != src:
                rgb = rgb.resize(target, Image.Resampling.LANCZOS)
            if rgb.size != canvas:
                # Letterbox rather than key photos by size, so a swapped-in GIF
                # of another aspect ratio still shares one pair of photos.
                board = Image.new("RGB", canvas, BASE)
                board.paste(rgb, ((cw - rgb.size[0]) // 2, (ch - rgb.size[1]) // 2))
                rgb = board
            top.append(rgb.crop((0, 0, cw, split_y)))
            strip.append(rgb.crop((0, split_y, cw, ch)))

    if not top:
        raise ValueError("no frames decoded from %s" % path)

    ends = []
    total = 0
    for d in delays:
        total += d
        ends.append(total)
    return Clip(top, strip, ends, canvas, split_y)


# --------------------------------------------------------------------------
# Spectrum overlay
# --------------------------------------------------------------------------

class Equalizer:
    """Cava-style vertical spectrum, drawn as an RGBA overlay over the picture.

    Mirrors ~/.config/cava/config: the 6-stop Catppuccin gradient runs
    bottom-to-top across the strip so a taller bar reveals more of the ramp,
    bars are 2:1 against their gaps, and they snap up then fall under gravity.

    The gradient RGB is computed once at startup; each frame only rewrites an
    L-mode mask and lets PIL composite. Compositing in PIL and handing Tk an
    opaque image is deliberate -- see render().
    """

    def __init__(self, width, height, scale):
        self.w = width
        self.h = height
        self.bar_w = max(2, int(round(4 * scale)))
        self.gap = max(1, self.bar_w // 2)          # cava's 2:1 bar:spacing
        unit = self.bar_w + self.gap
        self.n = max(8, width // unit)
        self.pad = max(0, (width - (self.n * unit - self.gap)) // 2)

        self.levels = np.zeros(self.n)
        self.vel = np.zeros(self.n)
        self.heights = np.zeros(self.n, dtype=int)
        self.ceiling = 0.0
        self.parked = True

        self.gradient = self._gradient()
        self.mask = Image.new("L", (width, height), 0)
        self._draw = ImageDraw.Draw(self.mask)
        self._scratch = Image.new("RGB", (width, height), BASE)

    def _gradient(self):
        stops = [ImageColor.getrgb(c) for c in CAVA_GRADIENT]
        column = Image.new("RGB", (1, self.h))
        px = column.load()
        for y in range(self.h):
            pos = (1.0 - y / max(1, self.h - 1)) * (len(stops) - 1)
            i = min(len(stops) - 2, int(pos))
            t = pos - i
            a, b = stops[i], stops[i + 1]
            px[0, y] = tuple(int(round(a[k] + (b[k] - a[k]) * t)) for k in range(3))
        return column.resize((self.w, self.h), Image.NEAREST)

    def update(self, spectrum, dt):
        """Advance bar heights from a per-bar magnitude vector."""
        if spectrum is None or spectrum.shape[0] != self.n:
            target = np.zeros(self.n)
        else:
            # Absolute magnitudes track system volume, not musical energy, so
            # normalise against a slowly decaying ceiling -- the same reason the
            # drop detector works on a ratio rather than an absolute threshold.
            db = np.log10(spectrum + 1.0)
            self.ceiling = max(float(db.max()), self.ceiling - dt / EQ_AGC_S,
                               EQ_CEIL_MIN)
            target = np.clip((db - (self.ceiling - EQ_DYN)) / EQ_DYN, 0.0, 1.0)

        rising = target > self.levels
        self.levels[rising] = target[rising]
        self.vel[rising] = 0.0
        fall = ~rising
        self.vel[fall] += EQ_GRAVITY * dt
        self.levels[fall] = np.maximum(target[fall],
                                       self.levels[fall] - self.vel[fall] * dt)
        np.clip(self.levels, 0.0, 1.0, out=self.levels)

        # Report whether anything moved by a visible amount, so a parked
        # spectrum costs no repaints at all.
        heights = (self.levels * self.h).astype(int)
        changed = not np.array_equal(heights, self.heights)
        self.heights = heights
        self.parked = not heights.any()
        return changed

    def render(self, photo, background):
        """Composite the bars over `background` and blit the result to `photo`.

        Compositing happens in PIL, and Tk only ever receives opaque pixels.
        That is a 20x difference, measured: Tk's blit of an RGBA photo of this
        size costs ~35 ms because it alpha-blends against the canvas in
        interpreted Tcl-level image code, while the equivalent opaque blit is
        ~0.13 ms. Everything here -- mask clear, bar rectangles, composite --
        together costs ~1.8 ms.
        """
        if self.parked:
            photo.paste(background)     # nothing to composite, ~1.1 ms saved
            return
        self._draw.rectangle((0, 0, self.w, self.h), fill=0)
        unit = self.bar_w + self.gap
        for i, bar_h in enumerate(self.heights):
            if bar_h < 1:
                continue
            x0 = self.pad + i * unit
            self._draw.rectangle((x0, self.h - bar_h, x0 + self.bar_w - 1, self.h - 1),
                                 fill=EQ_ALPHA)
        self._scratch.paste(background)
        self._scratch.paste(self.gradient, (0, 0), self.mask)
        photo.paste(self._scratch)


# --------------------------------------------------------------------------
# WASAPI loopback capture
# --------------------------------------------------------------------------

class Beat:
    """Shared state between the capture thread and the Tk render loop.

    Every field is written by exactly one side and read by the other, and a
    single attribute assignment is atomic under the GIL -- no lock needed.
    """

    def __init__(self):
        self.state = "CHILL"
        self.energy = 0.0
        self.drive = 0.0
        self.bands = None
        self.error = None
        self.stop = False
        self.bpm = 0.0
        self.belief = 0.0
        self.section = "BREAK"
        self.predict_in = None
        # Stamped on every successful read. The render loop treats a stale
        # stamp as silence, because a blocked read is how an idle endpoint
        # presents itself -- there is no "silent samples" case to detect.
        self.last_audio = 0.0


class Grid:
    """Resamples irregularly-arriving chunks onto a fixed rate.

    Accumulates fractional time rather than advancing one slot per chunk.
    Advancing per chunk ties the grid to the arrival rate (~47/s), which is not
    GRID_FS -- that alone biased every tempo estimate 6.5% high, and would
    corrupt the phrase extrapolation that drop prediction depends on.
    """

    def __init__(self, *names):
        self.bufs = {n: np.zeros(N_GRID) for n in names}
        self.debt = 0.0

    def push(self, dt, **values):
        self.debt += dt * GRID_FS
        steps = int(self.debt)
        self.debt -= steps
        if steps <= 0:
            for n, v in values.items():
                self.bufs[n][-1] = v
            return 0
        steps = min(steps, N_GRID)
        for n, v in values.items():
            buf = self.bufs[n]
            prev = buf[-1]
            buf[:-steps] = buf[steps:]
            buf[-steps:] = np.linspace(prev, v, steps)
        return steps

    def __getitem__(self, name):
        return self.bufs[name]


class Tempo:
    """Autocorrelation tempo tracker over the sub-band onset envelope.

    Sub-only beats broadband here, measured (+33pp vs +14pp separation between
    drops and breakdowns): a bigroom drop is defined by its kick, while the mids
    carry melodic material that blurs the pulse. The search runs wide and the
    result is octave-folded, so a 90 BPM track reports 90 rather than being
    forced into the bigroom band by a narrow search window.
    """

    def __init__(self):
        self.bpm = 0.0
        self.conf = 0.0
        self.win = int(TEMPO_WIN_S * GRID_FS)
        self._due = 0.0

    def update(self, flux, dt):
        self._due -= dt
        if self._due > 0:
            return
        self._due = TEMPO_EVERY_S

        x = flux[-self.win:]
        if len(x) < self.win or x.std() < 1e-12:
            self.conf *= 0.9
            return
        x = x - x.mean()
        ac = np.correlate(x, x, mode="full")[len(x) - 1:]
        if ac[0] <= 0:
            return
        ac = ac / ac[0]
        lags = np.arange(len(ac)) / GRID_FS
        m = (lags >= 60.0 / BPM_SEARCH[1]) & (lags <= 60.0 / BPM_SEARCH[0])
        if not m.any():
            return
        idx = np.flatnonzero(m)
        k = idx[np.argmax(ac[idx])]
        # Parabolic interpolation: the grid quantises lag to ~5 BPM near 128,
        # too blunt for extrapolating a bar line.
        if 0 < k < len(ac) - 1:
            y0, y1, y2 = ac[k - 1], ac[k], ac[k + 1]
            den = y0 - 2 * y1 + y2
            sh = 0.5 * (y0 - y2) / den if abs(den) > 1e-12 else 0.0
        else:
            sh = 0.0
        bpm = 60.0 / ((k + max(-1.0, min(1.0, sh))) / GRID_FS)
        while bpm < 95.0:
            bpm *= 2.0
        while bpm > 190.0:
            bpm /= 2.0
        self.bpm, self.conf = bpm, float(ac[k])

    @property
    def in_band(self):
        return self.conf >= TEMPO_CONF and BPM_LO <= self.bpm <= BPM_HI


class BigroomModel:
    """Drop detector plus a build-phase predictor.

    Bigroom is the most formulaic genre in dance music, and each part of the
    formula is a usable prior:

    * one tempo, 126-132 BPM, held for the whole track
    * drops are 4-on-the-floor, so the sub-band onset envelope autocorrelates at
      the beat lag; a breakdown has no kick and that correlation collapses
    * drops are sub-dominant: measured over the tuning capture, sub/mid runs
      p50 6.96 in drops against 0.48 in breakdowns -- a 14x separation
    * a riser sweeps HF upward while the sub drops out
    * arrangement is quantised to bar lines, so a build *ends* on one

    That last point is what makes drops predictable rather than merely
    detectable: detection is inherently late, since the drop must be heard
    before it can be recognised, whereas a riser plus a known tempo turns the
    arrival into a countdown.

    Deliberately NOT used: peak/floor spread. Intuition says a drop stands out
    against the track's range, but measurement says the opposite -- p50 3.1 in
    drops against 36.4 in breakdowns, because a sustained drop lets the floor
    rise to meet the envelope while a breakdown craters the floor under a
    still-held peak. Gating on it would have blocked long drops.

    All time constants are evaluated against wall-clock dt: WASAPI delivers
    reads in bursts (median 16 ms, mean 21 ms), so per-chunk constants would
    give time constants that wobble with buffer jitter.
    """

    def __init__(self):
        self.grid = Grid("sub", "hi")
        self.flux = np.zeros(N_GRID)
        self.tempo = Tempo()
        self.belief = 0.0

        self.env = 0.0
        self.peak = 0.0
        self.drive = 0.0

        self.section = "BREAK"
        self.build_s = 0.0
        self.build_sub = 0.0
        self.build_hi = 0.0
        self.cut_at = None
        self.armed = False
        self.predict_in = None
        self.confidence = 0.0

        self.state = "CHILL"
        self.since = 0.0
        self.below = 0.0
        self.age = 0.0

    def update(self, sub, mid, hi, dt):
        self.age += dt

        # Onset strength must be differenced ON the analysis grid. Computing it
        # per chunk and interpolating it onto the grid smears each kick across
        # the fill, flattening exactly the spikes autocorrelation locks onto.
        if self.grid.push(dt, sub=sub, hi=hi):
            lg = np.log10(self.grid["sub"] + 1.0)
            np.maximum(0.0, np.diff(lg, prepend=lg[0]), out=self.flux)
        self.tempo.update(self.flux, dt)
        step = dt / BELIEF_RISE_S if self.tempo.in_band else -dt / BELIEF_FALL_S
        self.belief = max(0.0, min(1.0, self.belief + step))
        bigroom = self.belief >= BELIEF_MIN

        if sub > self.env:
            self.env += (1.0 - math.exp(-dt / DET_ATTACK_S)) * (sub - self.env)
        else:
            self.env *= math.exp(-dt / DET_RELEASE_S)
        self.peak = max(self.env, self.peak * math.exp(-dt / DET_PEAK_DECAY_S))
        self.drive = self.env / (self.peak + 1e-9)

        submid = sub / (mid + 1.0)

        # --- riser ---------------------------------------------------------
        # Sub gone while HF climbs. Both halves matter: a breakdown also has the
        # sub out, but its HF is not sweeping upward.
        half = int(GRID_FS * 0.5)
        hi_now = self.grid["hi"][-half:].mean()
        hi_past = self.grid["hi"][-int(GRID_FS * 3.0):-int(GRID_FS * 1.0)].mean()
        sub_now = self.grid["sub"][-half:].mean()
        rising = hi_now > hi_past * BUILD_RISE and hi_now > 1.0
        sub_out = sub_now < hi_now * BUILD_RATIO
        if sub_out and rising:
            self.build_s += dt
            self.build_sub = 0.9 * self.build_sub + 0.1 * sub
            self.build_hi = max(self.build_hi, hi_now)
        elif sub_out and self.build_s > 0:
            self.build_s += dt * 0.5      # a riser that plateaus is still one
            self.build_hi = max(self.build_hi, hi_now)
        else:
            self.build_s = max(0.0, self.build_s - dt * BUILD_DECAY)
            if self.build_s <= 0.0:
                self.build_hi = 0.0

        if self.build_s >= BUILD_MIN_S:
            self.section = "BUILD"
            self.armed = True
            if self.build_sub <= 0:
                self.build_sub = max(sub, 1.0)
            # Informational only: assumes the standard 8-bar riser, so it is a
            # rough estimate of time remaining, not the trigger.
            if bigroom and self.tempo.bpm > 0:
                bar = 4 * 60.0 / self.tempo.bpm
                self.predict_in = max(0.0, TYPICAL_BUILD_BARS * bar - self.build_s)
            else:
                self.predict_in = None
            self.confidence = min(1.0, self.build_s / BUILD_ARM_S) * max(self.belief, 0.4)
        else:
            self.predict_in, self.confidence = None, 0.0
            self.section = ("DROP" if self.drive > 0.5 and submid > SUBMID_DROP
                            else "BREAK")

        # The cut: a mature riser whose HF collapses. That is the last moment
        # before the drop, and catching it is what puts the rave picture on
        # screen *ahead* of the sound rather than a beat behind it.
        if (self.build_s >= BUILD_ARM_S and self.build_hi > 1.0
                and hi_now < self.build_hi * CUT_FALL and sub_out):
            self.cut_at = self.age
        cut = (self.cut_at is not None
               and self.age - self.cut_at < PREDICT_HOLD_S)

        # --- state ---------------------------------------------------------
        self.since += dt
        threshold = DET_ENTER - TEMPO_HELP * min(1.0, self.belief * 1.5)
        # A jump relative to the build alone is not enough: during a breakdown
        # the build level is near zero, so any stray bass note clears 4x it.
        # The landing must also be loud against the track's own peak.
        slammed = (self.armed and sub > self.build_sub * DROP_JUMP
                   and submid > 1.0 and self.drive > DROP_DRIVE_MIN)

        if self.state == "CHILL":
            if self.since < DET_MIN_CHILL_S or self.age < DET_WARMUP_S:
                pass                      # dwell floor: no instant flip back
            elif slammed or cut:
                # Armed by a riser: either its cut (ahead of the drop) or the
                # sub slam (on it). That arrangement is itself the genre
                # evidence, so it must not wait on the tempo prior -- through
                # the breakdown preceding a drop there is no kick to lock onto,
                # and belief is at its lowest exactly when the drop is landing.
                self.state, self.since, self.below = "RAVE", 0.0, 0.0
                self.armed = False
                self.cut_at = None
            elif bigroom and self.drive > threshold and submid > SUBMID_DROP:
                self.state, self.since, self.below = "RAVE", 0.0, 0.0
                self.armed = False
        else:
            quiet = self.drive < DET_EXIT or submid < SUBMID_DROP * 0.4
            self.below = self.below + dt if quiet else 0.0
            if self.since > DET_MIN_RAVE_S and self.below > DET_EXIT_DEBOUNCE_S:
                self.state, self.since = "CHILL", 0.0
        return self.state


def log_band_bins(freqs, n_bands, f_lo, f_hi):
    """Map FFT bins onto n_bands geometrically spaced bands."""
    edges = np.geomspace(f_lo, f_hi, n_bands + 1)
    out = []
    for i in range(n_bands):
        idx = np.where((freqs >= edges[i]) & (freqs < edges[i + 1]))[0]
        # Bands narrower than the bin spacing fall back to the nearest bin, so
        # the bottom bars share bins rather than reading as empty.
        out.append(idx if idx.size else
                   np.array([int(np.argmin(np.abs(freqs - edges[i])))]))
    return out


def audio_worker(beat, n_bars):
    try:
        import pyaudiowpatch as pyaudio
    except Exception as exc:
        beat.error = "pyaudiowpatch unavailable: %s" % exc
        return

    audio = pyaudio.PyAudio()
    try:
        wasapi = audio.get_host_api_info_by_type(pyaudio.paWASAPI)
        speakers = audio.get_device_info_by_index(wasapi["defaultOutputDevice"])
        loopback = next(d for d in audio.get_device_info_generator()
                        if d["isLoopbackDevice"] and speakers["name"] in d["name"])
    except Exception as exc:
        beat.error = "no WASAPI loopback device: %s" % exc
        audio.terminate()
        return

    chunk = 1024
    rate = int(loopback["defaultSampleRate"])
    channels = int(loopback["maxInputChannels"])
    try:
        stream = audio.open(
            format=pyaudio.paInt16, channels=channels, rate=rate, input=True,
            input_device_index=loopback["index"], frames_per_buffer=chunk,
        )
    except Exception as exc:
        beat.error = "cannot open loopback stream: %s" % exc
        audio.terminate()
        return

    # Two framings from one rolling buffer: a long window for the display, whose
    # 11.7 Hz bins a log-spaced low end needs, and the short window the drop
    # thresholds were tuned against.
    ring = np.zeros(EQ_FFT, dtype=np.float32)
    eq_window = np.hanning(EQ_FFT).astype(np.float32)
    det_window = np.hanning(DET_FFT).astype(np.float32)

    eq_freqs = np.fft.rfftfreq(EQ_FFT, 1.0 / rate)
    eq_bins = log_band_bins(eq_freqs, n_bars, EQ_F_LO, EQ_F_HI)
    det_freqs = np.fft.rfftfreq(DET_FFT, 1.0 / rate)

    def det_band(lo, hi):
        m = (det_freqs >= lo) & (det_freqs < hi)
        if not m.any():                   # narrower than one bin: nearest bin
            m = np.zeros_like(det_freqs, dtype=bool)
            m[max(1, int(np.argmin(np.abs(det_freqs - lo))))] = True
        return m

    det_masks = (det_band(*DET_SUB), det_band(*DET_MID), det_band(*DET_HI))

    detector = BigroomModel()
    last = beat.last_audio = time.perf_counter()

    try:
        # stream.read blocks indefinitely while the endpoint is idle, so this
        # loop parks there rather than spinning -- and cannot observe beat.stop
        # until audio resumes. That is why the thread is a daemon: process exit
        # must not wait on it.
        while not beat.stop:
            try:
                data = stream.read(chunk, exception_on_overflow=False)
            except Exception:
                continue

            samples = np.frombuffer(data, dtype=np.int16)
            if samples.size == 0:
                continue
            mono = (samples.reshape(-1, channels).mean(axis=1) if channels > 1
                    else samples.astype(np.float32))

            now = time.perf_counter()
            if now - last > RESYNC_S:
                # Audio resumed after a gap. The old envelopes describe music
                # that is no longer playing, so a stale peak hold would suppress
                # the next drop; start the detector clean instead.
                detector = BigroomModel()
                ring[:] = 0.0
            dt = min(0.25, max(1e-4, now - last))
            last = beat.last_audio = now

            n = min(mono.size, EQ_FFT)
            ring = np.roll(ring, -n)
            ring[EQ_FFT - n:] = mono[-n:]

            eq_spec = np.abs(np.fft.rfft(ring * eq_window))
            beat.bands = np.array([eq_spec[idx].mean() for idx in eq_bins])

            det_spec = np.abs(np.fft.rfft(ring[EQ_FFT - DET_FFT:] * det_window))
            sub, mid, hi = (float(det_spec[m].mean()) for m in det_masks)

            beat.state = detector.update(sub, mid, hi, dt)
            beat.drive = detector.drive
            beat.energy = min(1.0, detector.drive)
            beat.bpm = detector.tempo.bpm
            beat.belief = detector.belief
            beat.section = detector.section
            beat.predict_in = detector.predict_in
    finally:
        try:
            stream.stop_stream()
            stream.close()
        except Exception:
            pass
        audio.terminate()


# --------------------------------------------------------------------------
# Window
# --------------------------------------------------------------------------

class Dancer:
    def __init__(self, canvas_size, scale, hud=True, topmost=True):
        self.scale = scale
        self.hud_visible = hud
        self.topmost = topmost
        self.clips = None
        self.clip = None
        self.beat = Beat()
        self.state = "CHILL"
        self.state_started = 0.0
        self.frame_index = -1
        self.last_hud = 0.0
        self.strip_bg = None
        self.strip_dirty = False
        self.silent = False
        self.closing = False
        self._drag = None

        self.w, self.h = canvas_size
        self.eq_h = max(48, int(self.h * EQ_HEIGHT_FRAC))
        self.split_y = self.h - self.eq_h
        # Font tracks --scale so the label stays the same relative size at 1x
        # and 3x instead of shrinking into the picture.
        self.font = ("JetBrainsMono Nerd Font", max(13, int(round(15 * scale))), "bold")

        self.root = tk.Tk()
        self.root.title("Anime Rave Dancer")
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", topmost)
        self.root.configure(bg=BASE)

        x = self.root.winfo_screenwidth() - self.w - MARGIN
        y = self.root.winfo_screenheight() - self.h - MARGIN
        self.root.geometry("%dx%d+%d+%d" % (self.w, self.h, max(0, x), max(0, y)))

        self.canvas = tk.Canvas(self.root, width=self.w, height=self.h, bg=BASE,
                                highlightthickness=0, bd=0)
        self.canvas.pack()

        # The picture is split across two stacked photos at the spectrum's top
        # edge. paste() blits into the existing Tk image object, so the render
        # loop never allocates -- a fresh PhotoImage per frame would leak into
        # Tk's image table. Splitting lets a spectrum update rewrite only the
        # bottom strip instead of the whole frame.
        self.photo_top = ImageTk.PhotoImage(
            Image.new("RGB", (self.w, self.split_y), BASE))
        self.photo_strip = ImageTk.PhotoImage(
            Image.new("RGB", (self.w, self.eq_h), BASE))
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo_top)
        # Untagged on purpose: this item carries the bottom of the picture, so
        # hiding the HUD must not hide it. The HUD toggle stops compositing
        # bars into it instead.
        self.canvas.create_image(0, self.split_y, anchor="nw", image=self.photo_strip)

        self.eq = Equalizer(self.w, self.eq_h, scale)

        self.loading = self.canvas.create_text(
            self.w // 2, self.h // 2, anchor="center", fill=CAVA_GRADIENT[0],
            font=self.font, justify="center",
            text="Decoding frames at %s...\n%dx%d" % (
                _scale_label(scale), self.w, self.h))

        self._build_hud()
        self._bind_keys()

    # -- construction helpers ------------------------------------------------

    def _build_hud(self):
        # Label sits at the top, clear of the spectrum. Tk canvases have no
        # alpha, so legibility over bright frames comes from a dropped shadow
        # copy rather than a scrim.
        pad = max(14, int(12 * self.scale))
        off = max(2, int(round(self.scale)))
        self.shadow = self.canvas.create_text(pad + off, pad + off, anchor="nw",
                                              text="", fill=SHADOW,
                                              font=self.font, tags="hud")
        self.label = self.canvas.create_text(pad, pad, anchor="nw", text="",
                                             fill=LAVENDER, font=self.font,
                                             tags="hud")
        # Explicit close affordance: an overrideredirect window has no title
        # bar and no taskbar entry, so the keybinds are otherwise the only exit.
        self.canvas.create_text(self.w - pad, pad, anchor="ne", text="✕",
                                fill=TEXT, font=self.font, tags=("hud", "close"))
        self.canvas.tag_bind("close", "<Button-1>", lambda _e: self.close())
        if not self.hud_visible:
            self.canvas.itemconfigure("hud", state="hidden")

    def _bind_keys(self):
        for seq in ("<Escape>", "q", "Q", "<Button-3>"):
            self.root.bind(seq, lambda _e: self.close())
        self.root.bind("h", lambda _e: self.toggle_hud())
        self.root.bind("H", lambda _e: self.toggle_hud())
        self.root.bind("t", lambda _e: self.toggle_topmost())
        self.root.bind("T", lambda _e: self.toggle_topmost())
        self.root.bind("<ButtonPress-1>", self.on_press)
        self.root.bind("<B1-Motion>", self.on_drag)
        self.root.bind("<ButtonRelease-1>", lambda _e: setattr(self, "_drag", None))

    # -- interaction ---------------------------------------------------------

    def on_press(self, event):
        self._drag = (event.x_root - self.root.winfo_x(),
                      event.y_root - self.root.winfo_y())

    def on_drag(self, event):
        if self._drag:
            self.root.geometry("+%d+%d" % (event.x_root - self._drag[0],
                                           event.y_root - self._drag[1]))

    def toggle_hud(self):
        self.hud_visible = not self.hud_visible
        self.canvas.itemconfigure("hud", state="normal" if self.hud_visible else "hidden")
        # Repaint so the bars appear or clear immediately rather than freezing
        # on the last composited strip.
        self.strip_dirty = True

    def toggle_topmost(self):
        self.topmost = not self.topmost
        self.root.attributes("-topmost", self.topmost)

    def close(self):
        if self.closing:
            return
        self.closing = True
        self.beat.stop = True
        try:
            self.root.destroy()
        except tk.TclError:
            pass

    # -- lifecycle -----------------------------------------------------------

    def run(self):
        self.root.update_idletasks()
        self.root.update()
        self.root.after(30, self.start)
        self.root.focus_force()
        self.root.mainloop()

    def start(self):
        try:
            self.clips = {
                name: load_clip(path, self.scale, (self.w, self.h), self.split_y)
                for name, path in CLIP_PATHS.items()
            }
        except Exception as exc:
            self.canvas.itemconfigure(self.loading, fill=RED,
                                      text="%s\n\nEsc to close" % exc)
            return

        self.canvas.delete(self.loading)
        threading.Thread(target=audio_worker, args=(self.beat, self.eq.n),
                         daemon=True).start()
        self.state_started = self.last_hud = time.perf_counter()
        self.tick()

    def tick(self):
        if self.closing:
            return

        now = time.perf_counter()
        # An idle endpoint blocks the reader rather than feeding it silence, so
        # staleness -- not sample content -- is what identifies "nothing is
        # playing". Without this the picture would freeze mid-RAVE when the
        # music stops, and the bars would hold their last heights forever.
        gap = now - self.beat.last_audio
        self.silent = gap > SILENCE_S
        state = "CHILL" if gap > PICTURE_SILENCE_S else self.beat.state
        if state != self.state:
            # Restart the incoming clip from frame 0 so a drop lands on the
            # first rave frame rather than mid-loop.
            self.state = state
            self.state_started = now
            self.frame_index = -1

        clip = self.clips.get(state) or self.clips["CHILL"]
        index, remaining_ms = clip.frame_at((now - self.state_started) * 1000.0)

        if index != self.frame_index or clip is not self.clip:
            self.photo_top.paste(clip.top[index])
            self.strip_bg = clip.strip[index]
            self.strip_dirty = True
            self.clip = clip
            self.frame_index = index

        hud_due = now - self.last_hud
        if hud_due >= HUD_INTERVAL:
            # None makes the bars fall away under gravity rather than freeze.
            moved = self.eq.update(None if self.silent else self.beat.bands,
                                   hud_due)
            self.last_hud = now
            hud_due = 0.0
            # A parked or hidden spectrum marks nothing dirty, so silence costs
            # no repaints beyond the ones the GIF already needs.
            if moved and self.hud_visible:
                self.strip_dirty = True
            if self.hud_visible:
                self.update_label()

        # Coalesced: a spectrum update and a new GIF frame in the same tick
        # cost one strip repaint, not two.
        if self.strip_dirty and self.strip_bg is not None:
            if self.hud_visible:
                self.eq.render(self.photo_strip, self.strip_bg)
            else:
                self.photo_strip.paste(self.strip_bg)
            self.strip_dirty = False

        # Sleep until the next thing is actually due -- the next GIF frame or
        # the next spectrum update -- rather than polling on a fixed interval.
        due_ms = min(remaining_ms, (HUD_INTERVAL - hud_due) * 1000.0)
        self.root.after(int(max(1, min(MAX_SLEEP_MS, due_ms))), self.tick)

    def update_label(self):
        beat = self.beat
        if beat.error:
            text, colour = "AUDIO OFFLINE", RED
        elif self.silent:
            text, colour = "~ SILENT", LAVENDER
        elif self.state == "RAVE":
            # BMP characters only: Tcl 8.6 is UCS-2 and rejects astral code
            # points, so the terminal renderer's U+1F525 would raise here.
            text, colour = "⚡ RAVE DROP", RED
        elif beat.section == "BUILD":
            # Counting down to a predicted drop rather than reporting the past.
            left = beat.predict_in
            text = "↑ BUILD  %.1fs" % left if left is not None else "↑ BUILD"
            colour = PEACH
        else:
            text, colour = "~ CHILL", LAVENDER
        # Only shown once the tempo is actually believed. A riser has no kick,
        # so the tracker will happily lock onto a snare roll and report
        # something like 188 BPM -- true of the roll, useless as a track tempo.
        if beat.belief >= BELIEF_MIN and beat.bpm > 0 and not self.silent:
            text += "   %d BPM" % round(beat.bpm)

        if self.canvas.itemcget(self.label, "text") != text:
            self.canvas.itemconfigure(self.label, text=text, fill=colour)
            self.canvas.itemconfigure(self.shadow, text=text)


# --------------------------------------------------------------------------
# Entry points
# --------------------------------------------------------------------------

def _scale_label(scale):
    return "1:1" if abs(scale - 1.0) < 1e-9 else ("%gx" % scale)


def canvas_for(scale):
    """Shared canvas size and spectrum split, from the largest clip."""
    sizes = [scaled_size(p, scale) for p in CLIP_PATHS.values()]
    w = max(s[0] for s in sizes)
    h = max(s[1] for s in sizes)
    return (w, h), h - max(48, int(h * EQ_HEIGHT_FRAC))


def selftest(scale):
    missing = [p for p in CLIP_PATHS.values() if not os.path.exists(p)]
    if missing:
        print("MISSING:", *missing, sep="\n  ")
        return 1

    canvas, split_y = canvas_for(scale)
    eq = Equalizer(canvas[0], canvas[1] - split_y, scale)
    print("canvas %dx%d, spectrum %d px tall from y=%d, %d bars (%d px wide, %d gap)"
          % (canvas[0], canvas[1], canvas[1] - split_y, split_y, eq.n,
             eq.bar_w, eq.gap))

    total = 0
    for name, path in CLIP_PATHS.items():
        t0 = time.perf_counter()
        clip = load_clip(path, scale, canvas, split_y)
        dt = time.perf_counter() - t0
        total += clip.bytes_resident
        print("%-5s %3d frames  %6d ms  %dx%d  loaded in %.2fs  %6.1f MiB" % (
            name.lower(), len(clip.top), clip.total_ms, clip.size[0],
            clip.size[1], dt, clip.bytes_resident / 1048576))
    print("scale %s -> %.0f MiB resident for frame data" % (
        _scale_label(scale), total / 1048576))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", type=float, default=2.0,
                        help="multiplier on the 374x498 source (default: 2.0)")
    parser.add_argument("--no-hud", action="store_true", help="start with the HUD hidden")
    parser.add_argument("--no-topmost", action="store_true", help="do not stay above other windows")
    parser.add_argument("--selftest", action="store_true",
                        help="decode both clips, print stats, exit (no window, no audio)")
    args = parser.parse_args(argv)

    if args.scale <= 0:
        parser.error("--scale must be positive")

    apply_dpi_awareness()

    if args.selftest:
        return selftest(args.scale)

    missing = [p for p in CLIP_PATHS.values() if not os.path.exists(p)]
    if missing:
        sys.stderr.write("missing GIFs:\n  %s\n" % "\n  ".join(missing))
        return 1

    canvas, _split = canvas_for(args.scale)
    with timer_resolution(1):
        Dancer(canvas, args.scale, hud=not args.no_hud,
               topmost=not args.no_topmost).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
