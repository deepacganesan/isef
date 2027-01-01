# CAUEEG to IDP weight matrices, step by step

1. `pip install mne scikit-learn joblib`
2. Open `settings.py` and set `DATA` to your unzipped `caueeg-dataset` folder.
3. If you already have your list of people, set `PEOPLE_FILE` to it (a CSV with a `serial` column). Otherwise step 1 draws the matched controls at random, which will not reproduce an existing list.
4. Set `LIMIT = 5` for a first try, then `LIMIT = None` for everyone.
5. Run the steps in order from this folder, or `python run_all.py` for all of them.

| File | Does | Writes to `output/` |
|---|---|---|
| `step1_people.py` | Picks healthy, MCI and AD people, ages 62-78 | `1_people.csv` |
| `step2_rest.py` | Finds resting state (no flashing light) | `2_rest/` |
| `step3_ica.py` | Removes eye, muscle and heartbeat noise | `3_clean/` |
| `step4_bands.py` | 2 s windows, Fourier transform, 95 band powers | `4_bands/` |
| `step5_binary.py` | Thermometer code, 475 values of -1/+1 | `5_binary/` |
| `step6_memories.py` | Healthy mean, k-means, 5 memories each | `6_memories/` |
| `step7_weights.py` | Saliency and W for every window | `7_weights/` and `summary.csv` |

`output/` and the CAUEEG files are patient data. `.gitignore` keeps them out of Git, so please leave it in place.

If you change a setting, rerun from the step that uses it onwards. `settings.py` lists them by step.

To save one W as a CSV: `python step7_weights.py 01239 10` (person 01239, window 10).

## How this differs from `eeg_pipeline/`

`eeg_pipeline/` also goes from CAUEEG to input-driven weights, and is the version used for `analysis/`.
The main differences here: memories come from each person's own windows (`eeg_pipeline/idp_weights.py`
uses the healthy memories for everyone), the thermometer is scaled to each person's own range rather
than to healthy thresholds, and rest includes eyes-open periods. Don't mix results from the two.
