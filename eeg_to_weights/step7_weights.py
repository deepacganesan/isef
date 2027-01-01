"""STEP 7: saliency and the input-driven weight matrix.   steps 5 + 6 -> output/7_weights/

    alpha_m(u) = gain * (xi_m . u) / N          how well window u matches memory m
    W(u)       = (1/N) * sum_m alpha_m(u) * xi_m xi_m^T          (Betteti et al. 2025, eq. 8)

W is a new 475 x 475 matrix for every window. Saving them all would take hundreds of GB, so the files
hold memories and alpha, and weight_matrix() builds any W from them in a few milliseconds:

    python step7_weights.py                 # everyone, plus summary.csv
    python step7_weights.py 01239 10        # save W for window 10 of person 01239
"""
import csv
import sys

import numpy as np

from helpers import read_people
from settings import HEALTHY_ALPHA, OUT, SEED

FOLDER = OUT / "7_weights"


def match(memories, u):
    return u @ memories.T.astype(float) / memories.shape[1]


def weight_matrix(memories, alpha):
    """W(u) for one window, from that window's alpha."""
    m = memories.astype(np.float32)
    return (m.T * alpha.astype(np.float32)) @ m / m.shape[1]


def settle(memories, alpha, x, steps=600, dt=0.1):
    """Run dx/dt = -x + W(u) tanh(x) until the network settles. One row per window."""
    m, x = memories.astype(float), x.astype(float)
    for _ in range(steps):
        x = x + dt * (-x + (alpha * (np.tanh(x) @ m.T) / m.shape[1]) @ m)
    return x


def checks(m, alpha):
    """Basic health checks, from 100 windows. recall = how often a random start settles on the
    memory with the largest alpha. memory_overlap should be small, the IDP theory assumes 0."""
    pick = np.sort(np.random.default_rng(SEED).permutation(len(alpha))[:100])
    a = alpha[pick]
    x = settle(m, a, np.random.default_rng(SEED).normal(size=(len(a), m.shape[1])))
    agree = np.abs((np.sign(x) * m[a.argmax(1)]).mean(1))
    alive = a.max(1) > 1
    off = ~np.eye(len(m), dtype=bool)
    return dict(windows=len(alpha), top_alpha=round(float(np.median(alpha.max(1))), 3),
                windows_with_memory=round(float((alpha.max(1) > 1).mean()), 3),
                memory_overlap=round(float(np.abs(m.astype(float) @ m.T / m.shape[1])[off].mean()), 3),
                recall=round(float((agree[alive] > 0.9).mean()), 3) if alive.any() else "")


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    for f in FOLDER.glob("*.npz"):
        f.unlink()
    hc = np.load(OUT / "6_memories" / "HC.npz")
    raw = match(hc["memories"], hc["pooled"] - hc["reference"])
    gain = HEALTHY_ALPHA / np.median(raw.max(1))             # one gain for everybody
    np.savez_compressed(FOLDER / "HC.npz", memories=hc["memories"], alpha=gain * raw, gain=gain)
    rows = [dict(serial="HC", group="HC pooled", age="", **checks(hc["memories"], gain * raw))]
    for serial, group, age in read_people():
        f = OUT / "6_memories" / f"{serial}.npz"
        if not f.exists():
            continue
        mem, b = np.load(f), np.load(OUT / "5_binary" / f"{serial}.npz")
        alpha = gain * match(mem["memories"], b["bits"] - mem["reference"])      # windows x K
        np.savez_compressed(FOLDER / f"{serial}.npz", memories=mem["memories"], alpha=alpha,
                            time_s=b["time_s"], gain=gain, group=group)
        rows.append(dict(serial=serial, group=group, age=age, **checks(mem["memories"], alpha)))
    with open(FOLDER / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {len(rows) - 1} people and the pooled healthy model in {FOLDER}")
    for g in ("HC", "MCI", "AD"):
        r = [x["recall"] for x in rows[1:] if x["group"] == g and x["recall"] != ""]
        if r:
            print(f"  {g}: {len(r)} people, average recall {np.mean(r):.2f}")


def export(serial, window):
    z = np.load(FOLDER / f"{serial}.npz")
    w = weight_matrix(z["memories"], z["alpha"][window])
    name = FOLDER / f"W_{serial}_window{window}.csv"
    np.savetxt(name, w, delimiter=",", fmt="%.6g")
    print(f"Saved {w.shape[0]} x {w.shape[1]} matrix in {name}. alpha = {np.round(z['alpha'][window], 2)}")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        export(sys.argv[1], int(sys.argv[2]))
    else:
        main()
