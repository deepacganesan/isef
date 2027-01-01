"""STEP 1: choose the people.   annotation.json -> output/1_people.csv

If PEOPLE_FILE is set in settings.py, those exact people are used and nothing is picked.
Otherwise: ages 62-78. AD = Alzheimer's without vascular dementia. MCI = amnestic MCI.
Healthy controls are matched: as many of each age as there are AD recordings of that age. Where an age
has more controls than that, they are drawn at random, so this is NOT the same as an existing list.
"""
import csv
import json

import numpy as np

from settings import DATA, LIMIT, MAX_AGE, MIN_AGE, OUT, PEOPLE_FILE, SEED


def group_of(tags):
    if "normal" in tags:
        return "HC"
    if "ad" in tags and not any("vd" in t for t in tags):
        return "AD"
    if "mci_amnestic" in tags:
        return "MCI"
    return None                                 # Parkinson's, vascular dementia, ...


def from_file(data):
    """Exactly the people listed in PEOPLE_FILE."""
    with open(PEOPLE_FILE, newline="", encoding="utf-8-sig") as f:
        wanted = [r["serial"].strip().zfill(5) for r in csv.DictReader(f) if r["serial"].strip()]
    info = {d["serial"]: d for d in data}
    unknown = [s for s in wanted if s not in info]
    no_group = [s for s in wanted if s in info and not group_of(info[s]["symptom"])]
    if unknown or no_group or len(set(wanted)) < len(wanted):
        raise SystemExit(f"Problem in {PEOPLE_FILE}: not in annotation.json {unknown}, "
                         f"not healthy/MCI/AD {no_group}, listed twice {len(wanted) - len(set(wanted))}")
    return [(s, group_of(info[s]["symptom"]), info[s]["age"]) for s in wanted]


def pick(data):
    """Choose people by the research plan's rules."""
    rows = []
    for d in data:
        group = group_of(d["symptom"])
        if group and MIN_AGE <= d["age"] <= MAX_AGE:
            rows.append((d["serial"], group, d["age"]))

    rng = np.random.default_rng(SEED)
    people = [r for r in rows if r[1] != "HC"]
    for age in sorted({r[2] for r in rows}):
        healthy = [r for r in rows if r[1] == "HC" and r[2] == age]
        n_ad = sum(r[1] == "AD" and r[2] == age for r in rows)
        people += [healthy[i] for i in sorted(rng.permutation(len(healthy))[:n_ad])]
    return people


def main():
    files = list(DATA.rglob("annotation.json"))
    if not files:
        raise SystemExit(f"No annotation.json inside {DATA}. Check DATA in settings.py.")
    data = json.loads(files[0].read_text(encoding="utf-8"))["data"]
    people = from_file(data) if PEOPLE_FILE else pick(data)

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
