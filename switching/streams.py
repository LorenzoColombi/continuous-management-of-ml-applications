"""Use pilot validation people for policy training and pilot test people for evaluation."""
import numpy as np
from experiments.data import OUT, load_data, retrain

PAIR = ("BRIDGEPORT CC", "MANSON YI")


def pools(include_accuracy=False):
    data, train = load_data()
    cache = OUT / "pred_1.0.npz"
    if not cache.exists():
        variance, pred = retrain(data, train, 1.)
        np.savez_compressed(cache, variance=variance, pred=pred)
    held = data[data.split != "train"].reset_index(drop=True)
    with np.load(cache) as archive:
        y = archive["variance"] < 200
        if include_accuracy:
            correct = archive["pred"] == held["BOND AMOUNT"].to_numpy()[:, None]
            y = np.concatenate((y, correct), axis=1)
    if y.shape != (len(held), 8 if include_accuracy else 4):
        raise ValueError("Incompatible pilot cache")
    valid = held.split == "valid"
    return (held[valid].reset_index(drop=True), y[valid]), (held[~valid].reset_index(drop=True), y[~valid])


def training_source(frame, y):
    regimes = [y[frame.FACILITY == facility] for facility in PAIR]

    def sample(rng):
        size = 2000
        mode = rng.integers(6)
        start = rng.integers(2)
        time = np.arange(size)
        if mode == 0:
            stream = y[rng.choice(len(y), size, replace=False)]
        else:
            if mode == 1:
                mask = np.zeros(size, dtype=bool)
            elif mode == 2:
                mask = time >= rng.integers(200, 1800)
            elif mode == 3:
                mask = rng.random(size) < time / size
            elif mode == 4:
                onset = rng.integers(200, 1500)
                mask = (time >= onset) & (time < onset + rng.integers(50, 400))
            else:
                mask = (time // rng.integers(100, 800)) % 2 == 1
            stream = np.empty((size, y.shape[1]), dtype=bool)
            for i, selected in enumerate((~mask, mask)):
                pool = regimes[i ^ start]
                stream[selected] = pool[rng.choice(len(pool), selected.sum(), replace=False)]
        return stream, int(rng.integers(4))

    return sample
