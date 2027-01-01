"""STEP 4: cut into windows and measure band power.   step 3 -> output/4_bands/<serial>.npz

2 s windows, 50% overlap, Hann taper, Fourier transform.
power has one row per window and 95 columns: Fp1 delta, Fp1 theta, ... Pz gamma.
"""
import numpy as np

from helpers import for_everyone, need
from settings import BANDS, OUT, OVERLAP_SECONDS, REJECT_UV, SFREQ, WINDOW_SECONDS
from step3_ica import UNIT


def work(serial, out):
    z = need(OUT / "3_clean" / f"{serial}.npz")
    eeg, rest = z["clean"] * UNIT, z["rest"]
    size = int(WINDOW_SECONDS * SFREQ)
    step = size - int(OVERLAP_SECONDS * SFREQ)
    hann = np.hanning(size + 1)[:-1]
    freqs = np.fft.rfftfreq(size, 1 / SFREQ)
    in_band = [(freqs >= lo) & (freqs < hi) for lo, hi in BANDS.values()]

    power, time_s, rejected = [], [], 0
    for s in range(0, eeg.shape[1] - size + 1, step):
        if not rest[s:s + size].all():
            continue
        w = eeg[:, s:s + size]
        if np.ptp(w, axis=1).max() > REJECT_UV * 1e-6:
            rejected += 1
            continue
        spectrum = np.abs(np.fft.rfft((w - w.mean(1, keepdims=True)) * hann, axis=1)) ** 2
        power.append(np.stack([spectrum[:, b].mean(1) for b in in_band], axis=1).ravel())
        time_s.append(s / SFREQ)
    if not power:
        raise ValueError("every window was rejected as artifact")
    np.savez_compressed(out, power=np.array(power), time_s=np.array(time_s), rejected=rejected,
                        removed=z["removed"])


if __name__ == "__main__":
    for_everyone(work, OUT / "4_bands")
