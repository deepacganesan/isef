"""STEP 2: find the resting state.   EDF + event log -> output/2_rest/<serial>.npz

rest[i] is True where sample i can be used: no flashing light, no dead signal, no pause join.
"""
import json

import numpy as np

from helpers import for_everyone, read_edf
from settings import DATA, EYES, MARGIN, OUT, SFREQ


def signal_time(events):
    """The event log's clock keeps running while a recording is paused, but the EEG skips the pause.
    Moves the events onto the EEG's clock, and returns where the pauses were cut out."""
    fixed, joins, lost, paused, paused_at = [], [], 0, None, 0
    for t, name in sorted(events, key=lambda e: e[0]):
        low = str(name).lower()
        if low.startswith(("recording resumed", "patient connected")) and paused is not None:
            lost += t - paused
            joins.append(int(paused_at))
            paused = None
        if low.startswith(("paused", "patient disconnected")) and paused is None:
            paused, paused_at = t, t - lost
        fixed.append([paused_at if paused is not None else t - lost, low])
    return fixed, joins


def photic_on(photic, events):
    """True while the light is flashing. Uses the photic channel, or the log if that channel is flat."""
    n = len(photic)
    size = np.abs(photic - np.median(photic))
    if size.max() > 20 * max(np.median(size), 1e-12):
        return size > 0.1 * size.max()
    on, start = np.zeros(n, bool), None
    for t, name in events:
        if name.startswith("photic on") and start is None:
            start = int(t)
        elif name.startswith("photic off") and start is not None:
            on[start:int(t)] = True
            start = None
    if start is not None:
        on[start:] = True
    return on


def widen(mask, samples):
    """Also mark everything within `samples` of a True."""
    idx = np.flatnonzero(mask)
    edge = np.zeros(len(mask) + 1, int)
    np.add.at(edge, np.maximum(idx - samples, 0), 1)
    np.add.at(edge, np.minimum(idx + samples + 1, len(mask)), -1)
    return np.cumsum(edge)[:-1] > 0


def eyes_closed(n, events):
    closed, state, last = np.zeros(n, bool), False, 0
    for t, name in events:
        if name.startswith("eyes"):
            closed[last:int(t)] = state
            state, last = "closed" in name, int(t)
    closed[last:] = state
    return closed


def work(serial, out):
    eeg, _, photic = read_edf(serial)
    n = eeg.shape[1]
    log = next(DATA.rglob(f"event/{serial}.json"), None)
    events, joins = signal_time(json.loads(log.read_text(encoding="utf-8"))) if log else ([], [])

    rest = ~widen(photic_on(photic, events), int(MARGIN * SFREQ))
    if EYES == "closed":
        rest &= eyes_closed(n, events)
    for j in joins:
        rest[max(j - SFREQ, 0):j + SFREQ] = False
    for s in range(0, n, SFREQ):                 # a perfectly constant second is padding, not EEG
        if (np.ptp(eeg[:, s:s + SFREQ], axis=1) == 0).any():
            rest[s:s + SFREQ] = False
    if rest.sum() < 60 * SFREQ:
        raise ValueError(f"only {rest.sum() / SFREQ:.0f} s of rest")
    np.savez_compressed(out, rest=rest)


if __name__ == "__main__":
    for_everyone(work, OUT / "2_rest")
