"""Small shared functions: reading files and looping over people."""
import csv

import numpy as np
from joblib import Parallel, delayed

from settings import CHANNELS, DATA, JOBS, OUT, SFREQ


def read_people():
    """[(serial, group, age)] from step 1."""
    with open(OUT / "1_people.csv", newline="") as f:
        return [(r["serial"].zfill(5), r["group"], r["age"]) for r in csv.DictReader(f)]


def read_edf(serial):
    """19 EEG channels in volts, plus the EKG and photic channels."""
    import mne
    mne.set_log_level("ERROR")
    raw = mne.io.read_raw_edf(next(DATA.rglob(f"{serial}.edf")), preload=True, infer_types=False)
    if abs(raw.info["sfreq"] - SFREQ) > 1e-6:
        raise ValueError(f"expected {SFREQ} Hz, found {raw.info['sfreq']}")
    names = {c.lower().split("-")[0].strip(): c for c in raw.ch_names}
    get = lambda c: raw.get_data([names[c.lower()]])[0]
    return np.array([get(c) for c in CHANNELS]), get("EKG"), get("Photic")


def for_everyone(work, folder, keep_old=False):
    """Run work(serial, output_file) for each person whose earlier steps succeeded."""
    folder.mkdir(parents=True, exist_ok=True)
    if not keep_old:
        for f in folder.glob("*.npz"):
            f.unlink()
    people = [s for s, _, _ in read_people()]

    def one(serial):
        try:
            return serial, work(serial, folder / f"{serial}.npz"), None
        except Exception as e:
            (folder / f"{serial}.npz").unlink(missing_ok=True)
            return serial, None, f"{type(e).__name__}: {e}"

    results = Parallel(JOBS, verbose=5)(delayed(one)(s) for s in people)
    bad = [(s, why) for s, _, why in results if why]
    for s, why in bad:
        print(f"  skipped {s}: {why}")
    print(f"Done: {len(results) - len(bad)} of {len(results)} people, saved in {folder}")


def need(path):
    """Load an earlier step's file, with a clear message if that step skipped this person."""
    if not path.exists():
        raise FileNotFoundError(f"no {path.parent.name} result for this person")
    return np.load(path)
