"""STEP 1: choose the people.   annotation.json -> output/1_people.csv

Ages 62-78. AD = Alzheimer's without vascular dementia. MCI = amnestic MCI.
Healthy controls are matched: as many of each age as there are AD recordings of that age.
"""
import csv
import json

import numpy as np

from settings import DATA, LIMIT, MAX_AGE, MIN_AGE, OUT, SEED


def group_of(tags):
    if "normal" in tags:
        return "HC"
    if "ad" in tags and not any("vd" in t for t in tags):
        return "AD"
    if "mci_amnestic" in tags:
        return "MCI"
    return None                                 # Parkinson's, vascular dementia, ...


def main():
    files = list(DATA.rglob("annotation.json"))
    if not files:
        raise SystemExit(f"No annotation.json inside {DATA}. Check DATA in settings.py.")
    rows = []
    for d in json.loads(files[0].read_text(encoding="utf-8"))["data"]:
        group = group_of(d["symptom"])
        if group and MIN_AGE <= d["age"] <= MAX_AGE:
            rows.append((d["serial"], group, d["age"]))

    rng = np.random.default_rng(SEED)
    people = [r for r in rows if r[1] != "HC"]
    for age in sorted({r[2] for r in rows}):
        healthy = [r for r in rows if r[1] == "HC" and r[2] == age]
        n_ad = sum(r[1] == "AD" and r[2] == age for r in rows)
        people += [healthy[i] for i in sorted(rng.permutation(len(healthy))[:n_ad])]

    have = {p.stem for p in DATA.rglob("*.edf")}
    missing = [r for r in people if r[0] not in have]
    if missing:
        print(f"{len(missing)} chosen people have no EDF file and are left out.")
    people = sorted(r for r in people if r[0] in have)
    if LIMIT:
        people = [r for g in ("HC", "MCI", "AD") for r in [p for p in people if p[1] == g][:LIMIT]]

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "1_people.csv", "w", newline="") as f:
        csv.writer(f).writerows([("serial", "group", "age"), *people])
    print("Chosen:", {g: sum(r[1] == g for r in people) for g in ("HC", "MCI", "AD")})


if __name__ == "__main__":
    main()
