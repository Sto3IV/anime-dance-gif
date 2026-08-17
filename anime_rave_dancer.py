import sys
import os
import time
import bisect
import numpy as np
import pyaudiowpatch as pyaudio
from PIL import Image, ImageSequence

# Enable ANSI escape sequences in Windows Console
os.system('')

GIF_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gifs")
GIF_CHILL_PATH = os.path.join(GIF_DIR, "chill.gif")
GIF_RAVE_PATH = os.path.join(GIF_DIR, "rave.gif")

TARGET_FPS = 30

def convert_frame_to_ansi(img_frame, target_w, target_h_chars):
    target_h_pixels = target_h_chars * 2
    w, h = img_frame.size
    aspect = w / h
    
    fit_w = target_w
    fit_h = int(fit_w / aspect)
    if fit_h > target_h_pixels:
        fit_h = target_h_pixels
        fit_w = int(fit_h * aspect)
        
    fit_h = (fit_h // 2) * 2
    fit_h = max(2, fit_h)
    fit_w = max(2, fit_w)
    
    resized = img_frame.resize((fit_w, fit_h), Image.Resampling.LANCZOS)
    np_img = np.array(resized)
    
    pad_left = " " * ((target_w - fit_w) // 2)
    lines = []
    for y in range(0, fit_h, 2):
        row_str = pad_left
        prev_fg = ""
        prev_bg = ""
        for x in range(fit_w):
            r1, g1, b1 = np_img[y, x][:3]
            r2, g2, b2 = np_img[y+1, x][:3] if y+1 < fit_h else (0,0,0)
            
            fg = f"\x1b[38;2;{r1};{g1};{b1}m"
            bg = f"\x1b[48;2;{r2};{g2};{b2}m"
            
            if fg != prev_fg:
                row_str += fg
                prev_fg = fg
            if bg != prev_bg:
                row_str += bg
                prev_bg = bg
            row_str += "▀"
        lines.append(row_str + "\x1b[0m")
        
    pad_top = (target_h_chars - len(lines)) // 2
    pad_bottom = target_h_chars - len(lines) - pad_top
    blank_line = " " * target_w
    return [blank_line] * pad_top + lines + [blank_line] * pad_bottom

def load_resampled_gif(gif_path, target_w, target_h_chars, target_fps=TARGET_FPS):
    if not os.path.exists(gif_path):
        return []
        
    raw_frames = []
    delays = []
    with Image.open(gif_path) as im:
        for frame in ImageSequence.Iterator(im):
            d = frame.info.get("duration", 100)
            d = 100 if d <= 10 else d # Browser safety clamp rule
            delays.append(d)
            raw_frames.append(frame.convert("RGB"))

    if not raw_frames:
        return []

    # Calculate cumulative timeline in ms
    ends = []
    t = 0
    for d in delays:
        t += d
        ends.append(t)
    total_duration_ms = ends[-1]

    # Resample onto uniform target_fps grid
    step_ms = 1000.0 / target_fps
    num_output_frames = max(1, int(round(total_duration_ms / step_ms)))

    ansi_frames = []
    for k in range(num_output_frames):
        sample_time_ms = k * step_ms
        idx = min(bisect.bisect_right(ends, sample_time_ms), len(raw_frames) - 1)
        ansi_frames.append(convert_frame_to_ansi(raw_frames[idx], target_w, target_h_chars))

    return ansi_frames

def start_dancer():
    try:
        cols, rows = os.get_terminal_size()
    except OSError:
        cols, rows = 100, 30

    cols = max(40, cols - 1)
    rows = max(15, rows)
    anim_h_chars = max(10, rows - 3)
    anim_w_chars = cols

    print(f"\x1b[38;2;137;180;250mNormalizing GIF frame rates & pre-rendering at canonical {TARGET_FPS} FPS...\x1b[0m")
    chill_frames = load_resampled_gif(GIF_CHILL_PATH, anim_w_chars, anim_h_chars, TARGET_FPS)
    rave_frames = load_resampled_gif(GIF_RAVE_PATH, anim_w_chars, anim_h_chars, TARGET_FPS)

    p = pyaudio.PyAudio()
    try:
        wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
        default_speakers = p.get_device_info_by_index(wasapi_info['defaultOutputDevice'])
        loopback_device = [d for d in p.get_device_info_generator() if d['isLoopbackDevice'] and default_speakers['name'] in d['name']][0]
    except Exception as e:
        print("WASAPI Loopback error:", e)
        sys.exit(1)

    CHUNK = 1024
    FORMAT = pyaudio.paInt16
    CHANNELS = loopback_device['maxInputChannels']
    RATE = int(loopback_device['defaultSampleRate'])
    
    stream = p.open(
        format=FORMAT,
        channels=CHANNELS,
        rate=RATE,
        input=True,
        input_device_index=loopback_device['index'],
        frames_per_buffer=CHUNK
    )

    state = "CHILL"
    last_drop_time = 0
    short_term_energy = 200.0
    long_term_energy = 500.0

    sys.stdout.write("\x1b[2J\x1b[?25l") # Clear & hide cursor

    t_start = time.perf_counter()

    try:
        while True:
            try:
                data = stream.read(CHUNK, exception_on_overflow=False)
            except Exception:
                continue

            audio_data = np.frombuffer(data, dtype=np.int16)
            if len(audio_data) == 0:
                continue

            fft = np.abs(np.fft.rfft(audio_data))
            freqs = np.fft.rfftfreq(len(audio_data), 1.0 / RATE)
            bass_mask = (freqs >= 20) & (freqs <= 180)
            bass_energy = np.mean(fft[bass_mask]) if np.any(bass_mask) else np.mean(np.abs(audio_data))

            # DSP Audio Envelope & Spike Ratio Analysis
            # Short-term (300ms smoothing) vs Long-term (4s rolling background)
            short_term_energy = 0.80 * short_term_energy + 0.20 * bass_energy
            long_term_energy = 0.992 * long_term_energy + 0.008 * bass_energy
            
            spike_ratio = short_term_energy / (long_term_energy + 10.0)
            energy_norm = min(1.0, short_term_energy / (long_term_energy * 1.8 + 500.0))

            # Trigger RAVE only on genuine energy spikes / heavy drops (not on steady rhythm)
            is_heavy_drop = (short_term_energy > 1600.0) and (spike_ratio > 1.35)
            
            if is_heavy_drop:
                state = "RAVE"
                last_drop_time = time.time()
            elif time.time() - last_drop_time > 0.8:
                state = "CHILL"



            now = time.perf_counter()
            tick = int((now - t_start) * TARGET_FPS)

            if state == "RAVE" and rave_frames:
                frame_lines = rave_frames[tick % len(rave_frames)]
                status = f"\x1b[38;2;243;139;168m[ 🔥 RAVE DROP DETECTED - SYNCHRONIZED 30 FPS 🔥 ]\x1b[0m"
            elif chill_frames:
                frame_lines = chill_frames[tick % len(chill_frames)]
                status = f"\x1b[38;2;180;190;254m[ ~ CHILL LO-FI ANIME DANCE - SYNCHRONIZED 30 FPS ~ ]\x1b[0m"
            else:
                break

            bar_len = int(energy_norm * 25)
            bar_len = min(25, max(0, bar_len))
            energy_bar = "█" * bar_len + "░" * (25 - bar_len)
            energy_line = f"\x1b[38;2;205;214;244mBASS ENERGY: [\x1b[38;2;137;180;250m{energy_bar}\x1b[38;2;205;214;244m] {int(energy_norm*100)}%\x1b[0m"

            screen = [status[:cols + 30]] + frame_lines + [energy_line[:cols + 50]]
            screen = screen[:rows]

            sys.stdout.write("\x1b[H" + "\n".join(screen))
            sys.stdout.flush()

            time.sleep(1.0 / (TARGET_FPS * 2)) # CPU relief sleep

    except KeyboardInterrupt:
        pass
    finally:
        stream.stop_stream()
        stream.close()
        p.terminate()
        sys.stdout.write("\x1b[?25h\x1b[0m\n")

if __name__ == "__main__":
    start_dancer()
