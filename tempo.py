"""Pitch-preserving time compression (WSOLA) for catching up with continuous dialogue.

In nonstop GTA V cutscene dialogue the Hindi lines (137 s) were as long as the English (132 s) over a 178 s scene, so
each line's ~0.5-1 s pipeline delay accumulated (post-end p50 5 s, max 18 s; evidence/gta5-live-demo-test-20261202).
A line that waits behind the previous one is already fully generated, so it can be played slightly faster without
adding latency. Speeds are capped at 1.25x to keep acting natural.
"""
import numpy as np


def wsola(y, speed, rate=24000, frame_ms=30, tolerance_ms=8):
    """Return y shortened by `speed` (>1) without changing pitch."""
    y = np.asarray(y, dtype=np.float32)
    if speed <= 1.001 or len(y) < rate // 4:
        return y
    n = int(rate * frame_ms / 1000) & ~1
    hop_out = n // 2
    hop_in = int(round(hop_out * speed))
    tol = int(rate * tolerance_ms / 1000)
    window = np.hanning(n).astype(np.float32)
    out_len = int(len(y) / speed) + n
    out = np.zeros(out_len, np.float32)
    norm = np.zeros(out_len, np.float32)
    pos_in, pos_out = 0, 0
    prev_tail = None
    while pos_in + n + tol < len(y) and pos_out + n < out_len:
        if prev_tail is None:
            best = pos_in
        else:
            # Pick the input offset whose start best continues the previous frame's natural continuation.
            lo, hi = max(0, pos_in - tol), min(len(y) - n, pos_in + tol)
            seg = y[lo:hi + hop_out]
            if len(seg) < hop_out + 1:
                break
            corr = np.correlate(seg, prev_tail, mode="valid")
            best = lo + int(np.argmax(corr))
        frame = y[best:best + n]
        out[pos_out:pos_out + n] += frame * window
        norm[pos_out:pos_out + n] += window
        prev_tail = y[best + hop_out:best + hop_out + hop_out]
        if len(prev_tail) < hop_out:
            break
        pos_in += hop_in
        pos_out += hop_out
    end = pos_out + hop_out
    norm[norm < 1e-3] = 1.0
    return (out[:end] / norm[:end]).astype(np.float32)


def catch_up_speed(lag_s):
    """Playback speed for a line whose English ended `lag_s` seconds ago."""
    if lag_s < 1.5:
        return 1.0
    if lag_s < 3.0:
        return 1.12
    return 1.25


if __name__ == "__main__":
    import soundfile as sf
    import sys
    y, sr = sf.read(sys.argv[1], dtype="float32")
    for s in (1.12, 1.25):
        z = wsola(y, s, sr)
        sf.write(sys.argv[1].replace(".wav", f"-x{s}.wav"), z, sr)
        print(s, len(y) / sr, "->", round(len(z) / sr, 3), "s")
