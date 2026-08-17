"""Record a WASAPI loopback feature stream for offline detector tuning.

Stores per-chunk log-spaced band magnitudes plus peak amplitude, so detector
variants can be replayed against identical real audio instead of re-listening.

usage: capture_bands.py <seconds> <out.npz>
"""
import sys
import time

import numpy as np
import pyaudiowpatch as pyaudio

SECONDS = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
OUT = sys.argv[2] if len(sys.argv) > 2 else "capture.npz"

CHUNK = 1024
N_BANDS = 64
F_LO, F_HI = 25.0, 16000.0

audio = pyaudio.PyAudio()
info = audio.get_host_api_info_by_type(pyaudio.paWASAPI)
speakers = audio.get_device_info_by_index(info["defaultOutputDevice"])
loopback = next(d for d in audio.get_device_info_generator()
                if d["isLoopbackDevice"] and speakers["name"] in d["name"])
rate = int(loopback["defaultSampleRate"])
channels = loopback["maxInputChannels"]

stream = audio.open(format=pyaudio.paInt16, channels=channels, rate=rate,
                    input=True, input_device_index=loopback["index"],
                    frames_per_buffer=CHUNK)

# Mono-summed FFT over CHUNK frames -- the correct framing, unlike the
# interleaved-buffer FFT the original detector used.
freqs = np.fft.rfftfreq(CHUNK, 1.0 / rate)
edges = np.geomspace(F_LO, F_HI, N_BANDS + 1)
band_idx = [np.where((freqs >= edges[i]) & (freqs < edges[i + 1]))[0]
            for i in range(N_BANDS)]
# Narrow low bands can be empty at this resolution: fall back to nearest bin.
for i, idx in enumerate(band_idx):
    if idx.size == 0:
        band_idx[i] = np.array([int(np.argmin(np.abs(freqs - edges[i])))])

window = np.hanning(CHUNK).astype(np.float32)

rows = []
peaks = []
stamps = []
print("recording %.0fs from %s @ %d Hz, %d ch" % (SECONDS, loopback["name"], rate, channels))
t0 = time.perf_counter()
try:
    while time.perf_counter() - t0 < SECONDS:
        data = stream.read(CHUNK, exception_on_overflow=False)
        s = np.frombuffer(data, dtype=np.int16)
        if s.size == 0:
            continue
        mono = s.reshape(-1, channels).mean(axis=1) if channels > 1 else s.astype(np.float32)
        if mono.size < CHUNK:
            continue
        spec = np.abs(np.fft.rfft(mono[:CHUNK] * window))
        rows.append([float(spec[idx].mean()) for idx in band_idx])
        peaks.append(float(np.abs(mono).max()))
        stamps.append(time.perf_counter() - t0)
finally:
    stream.stop_stream()
    stream.close()
    audio.terminate()

bands = np.asarray(rows, dtype=np.float32)
np.savez_compressed(OUT, bands=bands, peaks=np.asarray(peaks, dtype=np.float32),
                    stamps=np.asarray(stamps, dtype=np.float32),
                    edges=edges, rate=rate, chunk=CHUNK)
print("wrote %s: %d chunks, %.1f chunks/s, %d bands" % (
    OUT, len(rows), len(rows) / SECONDS, N_BANDS))
sub = bands[:, :8].mean(axis=1)
print("sub-bass (25-60 Hz): min %.0f  median %.0f  p95 %.0f  max %.0f" % (
    sub.min(), np.median(sub), np.percentile(sub, 95), sub.max()))
print("silent?" , "YES - nothing is playing" if np.median(sub) < 50 else "no, audio present")
