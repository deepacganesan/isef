"""All the settings in one place. Edit DATA, then run the steps in order."""
from pathlib import Path

DATA = Path(r"C:\path\to\caueeg-dataset")   # the unzipped folder holding annotation.json, event, signal
OUT = Path("output")                        # every step writes its results in here

# Step 1: who to use
PEOPLE_FILE = None          # your chosen list, e.g. Path("people.csv"): a CSV with a "serial" column.
                            # The ages and groups come from annotation.json. None = pick by the rules below
MIN_AGE, MAX_AGE = 62, 78
LIMIT = None                # e.g. 5 = only 5 people per group, for a quick first try

# Step 2: resting state
MARGIN = 2                  # seconds dropped before and after each photic period
EYES = "any"                # "any" or "closed"

# Step 4: windows
WINDOW_SECONDS = 2
OVERLAP_SECONDS = 1         # 50%
REJECT_UV = 300             # drop windows with a larger peak-to-peak than this (microvolts)

# Step 5: thermometer
BITS = 5
SCALE = "log"               # "log", or "max" for % of each person's maximum (research plan)

# Step 6: memories
K = 5                       # memories per person
RESTARTS = 50               # k-means tries, the best one is kept
WINDOWS = 200               # windows each control gives to the healthy mean and the pooled model.
                            # People with fewer than this are skipped

# Step 7: saliency
HEALTHY_ALPHA = 2.75        # the median healthy window's strongest alpha is scaled to this

SEED = 0                    # makes every run give the same answer
JOBS = 4                    # recordings processed at once in steps 2-4

# Facts about CAUEEG, no need to change
SFREQ = 200
CHANNELS = ["Fp1", "F3", "C3", "P3", "O1", "Fp2", "F4", "C4", "P4", "O2",
            "F7", "T3", "T5", "F8", "T4", "T6", "Fz", "Cz", "Pz"]
BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}
