# anime-dance-gif

The dancing anime girl in your terminal. RAVE!

A borderless always-on-top window that plays one GIF while music is playing and
switches to another when a drop lands — with a cava-style spectrum along the
bottom. It listens to whatever your speakers are playing through WASAPI
loopback; nothing needs to be routed or configured.

The interesting part is the drop detection. It is not a loudness threshold: it
is a small model of how bigroom / rave tracks are *arranged*, which lets it
anticipate a drop from the riser that precedes it rather than reacting a beat
after the fact.

<p align="center">
  <img src="docs/screenshot.png" alt="The dancer mid-drop: the label reads RAVE DROP with the detected tempo, and a Catppuccin-gradient spectrum runs along the bottom of the window" width="374">
</p>

<sub>The anime character above is not mine — see
<a href="NOTICE.md">NOTICE.md</a>. The GIFs are not distributed with this
repository; you supply your own.</sub>

## Requirements

Windows (WASAPI loopback), Python 3.10+, and:

```
pip install -r requirements.txt
```

`tkinter` ships with most Python builds; check with `python -c "import tkinter"`.

Then put `chill.gif` and `rave.gif` in `gifs/` — see [gifs/README.md](gifs/README.md).
They are not included here; the pair this was built around are Tenor clips whose
copyright is not the author's to give away.

## Running it

```powershell
python anime_rave_dancer_gui.py            # 2x by default
python anime_rave_dancer_gui.py --selftest # decode both clips, print stats, exit
```

For a `dance` command, dot-source the launcher from your `$PROFILE`:

```powershell
. "path\to\anime-dance-gif\dance.ps1"
```

| Flag | |
|---|---|
| `-Scale 2` | multiplier on the source size. `1` is 1:1, `3` fills more screen |
| `-NoHud` | start with the label and spectrum hidden |
| `-NoTopmost` | do not keep the window above others |
| `-Ascii` | the original half-block ANSI renderer, inside the terminal |

It launches through `pythonw.exe`, so no console window appears.

| Key | |
|---|---|
| `Esc` / `q` / right-click / `✕` | quit |
| `h` | toggle the label and spectrum |
| `t` | toggle always-on-top |
| drag | move the window |

## How the drop detection works

Bigroom is the most formulaic genre in dance music, and every part of the
formula is a usable prior:

* one tempo, roughly 126–132 BPM, held for a whole track;
* drops are four-on-the-floor, so the sub-band onset envelope autocorrelates
  strongly at the beat lag — and a breakdown, having no kick, collapses it;
* drops are sub-dominant, while breakdowns are carried by mids;
* a riser sweeps high frequencies upward while the sub drops out;
* and the riser ends in a near-silent cut, one or two beats before the drop.

That last point is what makes drops *predictable* rather than merely
detectable. Detection is inherently late — you must hear the drop to recognise
it — but the cut is an event you can catch while it is still quiet.

Measured against a 210-second hand-labelled capture of a bigroom playlist:

| detector | agreement | transitions | shortest dwell |
|---|---|---|---|
| naive short-vs-long EMA | 66.7% | 47 (13/min) | 1.4 s |
| always say RAVE | 69.0% | 0 | — |
| **this model** | **89.9%** | **13 (4/min)** | **4.1 s** |

The naive version scored *below* the always-RAVE baseline — it carried negative
information. It compared a short energy average against a long one, but a
bigroom drop is brick-wall limited and runs 16–32 bars, so the long average
converges to the drop level within seconds and the ratio collapses mid-drop. It
fell out of RAVE and re-fired, 47 times in three and a half minutes.

Firing relative to the drop, on a synthesised build → cut → drop:

| | |
|---|---|
| algorithm, offline | **−0.12 s to −0.16 s** — the picture changes *before* the sound |
| end to end, through real loopback | **+0.20 s** — the rest is capture latency¹ |

¹ The 4096-sample analysis ring alone is ~85 ms at 48 kHz.

Material that is not this genre is refused. On synthetic negatives at 60 s each:

| | fires |
|---|---|
| 90 BPM four-on-the-floor, loud sub | 0% |
| 88 BPM hip-hop, heavy sub | 0% |
| ambient, no pulse | 0% |
| 140 BPM rock, 124 BPM house | still fires — see Limitations |

### Things that turned out to be false

Kept here because each cost real time to discover.

**Peak-to-floor contrast is inverted.** The intuition "a drop stands out against
the track's dynamic range" is backwards: measured, drops sit at p50 **3.1** and
breakdowns at **36.4**. A sustained drop lets the floor rise to meet the
envelope, while a breakdown craters the floor under a still-held peak. Gating on
it blocks long drops.

**A tempo search restricted to the target band proves nothing.** Reporting "100%
of readings landed in 118–155 BPM" was vacuous — the autocorrelation only
searched those lags. Search wide, octave-fold, *then* test the band.

**Absolute magnitude thresholds are meaningless.** They track system volume, not
musical energy. Every threshold here is a ratio against the track's own peak
hold or its own spectrum.

**Onset flux must be differenced on the analysis grid**, not computed per audio
chunk and interpolated onto it — interpolation smears each kick across the fill
and flattens exactly the spikes autocorrelation locks onto.

**Tempo evidence has to accumulate, not be sampled.** One tempo per track, so a
confident reading is evidence about the whole track and must survive the
breakdown where there is no kick at all. Fast to convince, slow to forget.

## Tuning it for your own music

`tools/` holds the harness the numbers above came from.

```powershell
# Record 210 s of whatever is playing, as band magnitudes
python tools/capture_bands.py 210 mymusic.npz

# Score the shipped detector against it
python tools/replay_shipped.py mymusic.npz
```

`replay_shipped.py` also runs the synthetic negatives and the prediction timing
check, so a tuning change that helps one case and quietly breaks another shows
up immediately.

| tool | |
|---|---|
| `capture_bands.py` | record a feature stream for offline replay |
| `replay_shipped.py` | score the real detector: agreement, dwell, prediction |
| `make_negatives.py` | synthesise material that must *not* trigger |
| `smoke_dancer.py` | drive the render loop, verify bars by screen-grab |
| `silence_check.py` | silence, staleness, recovery, AGC floor |
| `live_audio_check.py` | end to end, generating its own bigroom-shaped audio |

The detector constants are the `DET_*`, `BUILD_*`, `TEMPO_*` and `BELIEF_*`
block near the top of `anime_rave_dancer_gui.py`, each with the measurement that
set it.

## Limitations

* **Windows only.** WASAPI loopback has no portable equivalent here.
* **Genuinely ambiguous tempos still fire.** A 140 BPM rock loop and 124 BPM
  house both sit inside the bigroom band, so tempo cannot separate them from the
  real thing. Distinguishing them needs arrangement analysis over a longer
  window than the current 12 s history.
* **The negatives are synthetic.** Real recordings of the false-positive cases
  would tune this far better; `capture_bands.py` exists for exactly that.
* **Memory scales with `scale²`.** Frames are held decoded: ~680 MiB for a
  374×498 pair at `--scale 2`. `--selftest` reports the figure for your GIFs.
* **Cost** at 2× on a 4K display: ~28% of one core, ~970 MiB.

## Platform notes

Two Windows-specific findings that shaped the implementation:

**Tk's RGBA image blit is ~270× slower than its opaque one.** For a 748×239
image: **35 ms** for RGBA, **0.13 ms** for RGB. Tk alpha-blends against the
canvas in interpreted image code. So the spectrum is composited in Pillow and
handed to Tk already opaque, and the picture is split into two stacked photos so
a spectrum update rewrites only the bottom strip. A working RGBA overlay is not
the same as an affordable one.

**WASAPI loopback delivers nothing at all when the endpoint is idle** — `read()`
simply blocks, rather than returning silent samples. Silence therefore cannot be
detected from sample content; the capture thread stamps a timestamp per
successful read and the render loop treats staleness as silence. Without this
the picture freezes mid-RAVE whenever the music stops.

Also: `timeBeginPeriod(1)` is required for smooth playback, since Windows'
default 15.6 ms scheduler tick makes `after(8)` fire at ~15.6 ms and 30 ms GIF
frames land half a frame late. With it, frame intervals hold a 30.0 ms median
against a 30 ms target.

## License

[MIT](LICENSE) — for the software in this repository.

It does **not** cover the anime artwork visible in the screenshot, which came
from a GIF downloaded from a sharing site and belongs to its rights holders.
See [NOTICE.md](NOTICE.md). No GIFs are distributed here; whatever you put in
`gifs/` is your own affair.
