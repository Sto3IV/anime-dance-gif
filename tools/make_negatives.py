"""Synthesise feature streams for music that must NOT trigger RAVE.

The real capture supplies positives; there is no captured negative material, so
these stand in for it. They are feature streams (sub / hi band magnitudes at
realistic scales), not audio -- what the detector actually consumes.

Each is built to defeat a specific naive detector:
  slow_4x4     loud steady sub, but at 90 BPM -- beats a level-only detector
  hiphop       heavy sub, half-time feel, swung -- beats a "sub is loud" test
  rock         busy broadband, 140 BPM but no 4-on-floor sub pulse
  ambient      no pulse at all, slowly swelling -- beats a "rising" test
  house_124    4-on-floor at 124 BPM but never brick-walled: a true edge case
"""

import numpy as np

FS_CHUNK = 47.0          # chunks/s, matching the real capture
LEVEL = 8.0e5            # sub magnitude of a loud passage, from the capture


def _stream(dur, bpm, pattern, sub_lo, sub_hi, hi_lo, hi_hi, mid_level,
            swing=0.0, seed=0, pulse_sharp=26.0):
    rng = np.random.default_rng(seed)
    n = int(dur * FS_CHUNK)
    t = np.arange(n) / FS_CHUNK
    beat = 60.0 / bpm
    sub = np.full(n, sub_lo, dtype=float)
    for k, hit in enumerate(pattern):
        if not hit:
            continue
        off = beat * k + (swing * beat if k % 2 else 0.0)
        period = beat * len(pattern)
        phase = np.mod(t - off, period)
        sub += (sub_hi - sub_lo) * np.exp(-phase * pulse_sharp)
    hi = hi_lo + (hi_hi - hi_lo) * (0.5 + 0.5 * np.sin(2 * np.pi * t * 0.7))
    # Mid band: real music keeps substantial energy here (vocals, leads, chords),
    # which is what makes sub/mid a discriminator rather than a level test.
    mid = mid_level * (0.6 + 0.4 * np.sin(2 * np.pi * t * 0.31 + 0.7))
    sub *= rng.lognormal(0, 0.18, n)
    mid *= rng.lognormal(0, 0.20, n)
    hi *= rng.lognormal(0, 0.25, n)
    dt = np.full(n, 1.0 / FS_CHUNK) * rng.lognormal(0, 0.25, n)
    return sub, mid, hi, np.clip(dt, 1e-3, 0.2)


def slow_4x4():          # 90 BPM four-on-floor, loud sub
    return _stream(60, 90, [1, 1, 1, 1], 0.05 * LEVEL, 1.1 * LEVEL,
                   2e4, 9e4, 2.5e5, seed=1)


def hiphop():            # 88 BPM, kick on 1 and 3, swung hats
    return _stream(60, 88, [1, 0, 1, 0], 0.06 * LEVEL, 1.3 * LEVEL,
                   4e4, 1.4e5, 3.0e5, swing=0.12, seed=2)


def rock():              # 140 BPM but kick only on 1 and 3, busy broadband
    return _stream(60, 140, [1, 0, 1, 0], 0.10 * LEVEL, 0.7 * LEVEL,
                   1.0e5, 3.0e5, 5.0e5, seed=3, pulse_sharp=14.0)


def ambient():           # no pulse, slow swell
    n = int(60 * FS_CHUNK)
    t = np.arange(n) / FS_CHUNK
    rng = np.random.default_rng(4)
    sub = LEVEL * (0.15 + 0.5 * (0.5 + 0.5 * np.sin(2 * np.pi * t / 25.0)))
    mid = 2.0e5 * (0.5 + 0.5 * np.sin(2 * np.pi * t / 21.0))
    hi = 4e4 * (0.5 + 0.5 * np.sin(2 * np.pi * t / 18.0 + 1.0))
    sub *= rng.lognormal(0, 0.10, n)
    mid *= rng.lognormal(0, 0.15, n)
    hi *= rng.lognormal(0, 0.20, n)
    dt = np.clip(np.full(n, 1 / FS_CHUNK) * rng.lognormal(0, 0.25, n), 1e-3, .2)
    return sub, mid, hi, dt


def house_124():         # in-band tempo, real 4-on-floor, but not a bigroom drop
    return _stream(60, 124, [1, 1, 1, 1], 0.25 * LEVEL, 0.75 * LEVEL,
                   6e4, 2.0e5, 3.5e5, seed=5, pulse_sharp=12.0)


def bigroom_build_drop(bpm=128.0, build_s=16.0, drop_s=24.0, seed=9):
    """Positive control: breakdown -> riser -> cut -> drop, phrase aligned.

    Returns the stream plus the exact drop index, so prediction lead time and
    onset latency can be measured rather than eyeballed.
    """
    rng = np.random.default_rng(seed)
    beat = 60.0 / bpm
    pre_s = 8.0
    n_pre, n_build = int(pre_s * FS_CHUNK), int(build_s * FS_CHUNK)
    n_drop = int(drop_s * FS_CHUNK)

    # breakdown: melodic, sub absent
    sub = [np.full(n_pre, 0.02 * LEVEL)]
    hi = [np.full(n_pre, 5e3)]
    # riser: HF sweeps up, sub stays out
    tb = np.arange(n_build) / FS_CHUNK
    sub.append(np.full(n_build, 0.02 * LEVEL))
    hi.append(5e3 * (1.0 + 24.0 * (tb / build_s) ** 2))
    # the cut: one beat of near-silence right before the drop
    n_cut = int(beat * FS_CHUNK)
    sub.append(np.full(n_cut, 0.004 * LEVEL))
    hi.append(np.full(n_cut, 4e2))
    # the drop: 4-on-floor, brick-walled
    td = np.arange(n_drop) / FS_CHUNK
    phase = np.mod(td, beat)
    sub.append(0.12 * LEVEL + 1.5 * LEVEL * np.exp(-phase * 26.0))
    hi.append(np.full(n_drop, 6e4) * (0.6 + 0.4 * np.sin(2 * np.pi * td * 2)))

    sub = np.concatenate(sub) * rng.lognormal(0, 0.15, n_pre + n_build + n_cut + n_drop)
    hi = np.concatenate(hi) * rng.lognormal(0, 0.20, len(sub))
    # Mids: loud melodic breakdown, thinning through the riser, low in the drop
    # (bigroom drops are sub+lead, scooped in the low mids).
    mid = np.concatenate([np.full(n_pre, 6e5), np.full(n_build, 3e5),
                          np.full(n_cut, 2e4), np.full(n_drop, 1.2e5)])
    mid = mid * rng.lognormal(0, 0.18, len(sub))
    dt = np.clip(np.full(len(sub), 1 / FS_CHUNK) * rng.lognormal(0, 0.25, len(sub)),
                 1e-3, 0.2)
    drop_idx = n_pre + n_build + n_cut
    return sub, mid, hi, dt, drop_idx


NEGATIVES = {
    "slow_4x4 (90 BPM)": slow_4x4,
    "hiphop (88 BPM)": hiphop,
    "rock (140, no 4x4)": rock,
    "ambient (no pulse)": ambient,
    "house (124 BPM)": house_124,
}
