"""STEP 5: turn power into -1/+1 with a thermometer code.   step 4 -> output/5_binary/<serial>.npz

Each of the 95 powers becomes BITS values, so 95 x 5 = 475 per window.
Bit j is +1 when the level is at least j/(BITS+1), otherwise -1.
"""
import numpy as np

from helpers import for_everyone, need
from settings import BITS, OUT, SCALE


def thermometer(power):
    if SCALE == "max":                           # % of this person's maximum
        level = power / power.max(0)
    elif SCALE == "log":                         # log power, 0-100% from the 2.5th to 97.5th percentile
        p = np.log10(power)
        lo, hi = np.percentile(p, [2.5, 97.5], axis=0)
        level = (p - lo) / np.maximum(hi - lo, 1e-12)
    else:
        raise ValueError('SCALE must be "log" or "max"')
    cuts = np.arange(1, BITS + 1) / (BITS + 1)
    return np.where(level[:, :, None] >= cuts, 1, -1).reshape(len(power), -1).astype(np.int8)


def work(serial, out):
    z = need(OUT / "4_bands" / f"{serial}.npz")
    np.savez_compressed(out, bits=thermometer(z["power"]), time_s=z["time_s"])


if __name__ == "__main__":
    for_everyone(work, OUT / "5_binary")
