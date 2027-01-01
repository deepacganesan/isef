"""STEP 3: remove eye, muscle and heartbeat noise with ICA.   EDF + step 2 -> output/3_clean/<serial>.npz

The slow step. People already done are skipped, so you can stop it and start it again.
Cleaned EEG is saved as whole numbers in units of 0.02 microvolts to save disk space.
"""
import warnings

import numpy as np

from helpers import for_everyone, need, read_edf
from settings import CHANNELS, OUT, SEED, SFREQ

UNIT = 0.02e-6


def work(serial, out):
    import mne
    from mne.preprocessing import ICA
    mne.set_log_level("ERROR")
    warnings.filterwarnings("ignore")

    rest = need(OUT / "2_rest" / f"{serial}.npz")["rest"]
    if out.exists() and np.array_equal(np.load(out)["rest"], rest):
        return                                   # already cleaned with this same resting state
    eeg, ekg, _ = read_edf(serial)
    raw = mne.io.RawArray(eeg, mne.create_info(CHANNELS, SFREQ, "eeg"))
    raw.set_montage("standard_1020", match_case=False)
    raw.set_eeg_reference("average")
    raw.filter(0.5, 45)

    # learn the components from resting data only
    fit = mne.io.RawArray(raw.copy().filter(1, None).get_data()[:, rest], raw.info)
    ica = ICA(n_components=0.999, method="fastica", max_iter=1000, random_state=SEED)
    ica.fit(fit, reject=dict(eeg=500e-6), tstep=1.0)

    eye = ica.find_bads_eog(fit, ch_name=["Fp1", "Fp2"], measure="correlation", threshold=0.7)[0]
    muscle = ica.find_bads_muscle(fit, threshold=0.7)[0]
    heart = []
    if np.ptp(ekg[rest]) > 0:
        parts = ica.get_sources(fit).get_data()
        heart = [i for i, p in enumerate(parts) if abs(np.corrcoef(p, ekg[rest])[0, 1]) > 0.5]
    ica.exclude = sorted({int(i) for i in [*eye, *muscle, *heart]})

    clean = ica.apply(raw.copy()).get_data() / UNIT
    np.savez_compressed(out, clean=np.clip(np.round(clean), -32767, 32767).astype(np.int16),
                        rest=rest, removed=len(ica.exclude))


if __name__ == "__main__":
    for_everyone(work, OUT / "3_clean", keep_old=True)
