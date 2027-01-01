"""STEP 6: find the memories.   step 5 -> output/6_memories/HC.npz and <serial>.npz

Healthy mean: average window over all controls, WINDOWS windows from each so nobody dominates.
Each person's own memories use ALL their windows: with a random 200, the memories changed noticeably
depending on which 200 were drawn.
Memories: subtract that mean, group a person's windows with k-means, take the sign of each centre.
HC.npz is the pooled healthy model. Controls also get a model each, using a mean that leaves them out.
"""
import numpy as np
from sklearn.cluster import KMeans

from helpers import read_people
from settings import K, OUT, RESTARTS, SEED, WINDOWS


def make_memories(centred):
    centres = KMeans(K, n_init=RESTARTS, random_state=SEED).fit(centred).cluster_centers_
    return np.where(centres > 0, 1, -1).astype(np.int8)      # K x 475


def main():
    folder = OUT / "6_memories"
    folder.mkdir(parents=True, exist_ok=True)
    for f in folder.glob("*.npz"):
        f.unlink()
    rng = np.random.default_rng(SEED)
    everything, sample, group = {}, {}, {}
    for serial, g, _ in read_people():
        f = OUT / "5_binary" / f"{serial}.npz"
        if not f.exists():
            continue
        bits = np.load(f)["bits"]
        if len(bits) < WINDOWS:
            print(f"  skipped {serial} ({g}): only {len(bits)} windows, need {WINDOWS}")
            continue
        sample[serial] = bits[np.sort(rng.permutation(len(bits))[:WINDOWS])].astype(float)
        everything[serial], group[serial] = bits, g

    controls = [s for s in sample if group[s] == "HC"]
    if len(controls) < 2:
        raise SystemExit("Need at least 2 usable healthy controls.")
    pooled = np.concatenate([sample[s] for s in controls])
    mean = pooled.mean(0)
    np.savez_compressed(folder / "HC.npz", memories=make_memories(pooled - mean), reference=mean,
                        pooled=pooled.astype(np.int8), group="HC pooled")

    for i, (s, x) in enumerate(everything.items(), 1):
        ref = np.concatenate([sample[c] for c in controls if c != s]).mean(0) if group[s] == "HC" else mean
        np.savez_compressed(folder / f"{s}.npz", memories=make_memories(x - ref), reference=ref, group=group[s])
        if i % 50 == 0:
            print(f"  {i} of {len(sample)}")
    print("Memories made for", {g: sum(v == g for v in group.values()) for g in ("HC", "MCI", "AD")})


if __name__ == "__main__":
    main()
