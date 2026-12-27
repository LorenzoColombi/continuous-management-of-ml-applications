"""Offline diagnostic for monitoring and switching. Run from repository root."""

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB

OUT = Path("output/pilot_bc")
OUT.mkdir(parents=True, exist_ok=True)
CATS = ["OFFENSE", "FACILITY", "DETAINER", "RACE", "GENDER"]
SEED = 42


def load_data():
    with zipfile.ZipFile("data/data.zip") as archive:
        data = pd.concat([pd.read_csv(archive.open(name)) for name in sorted(archive.namelist())],
                         ignore_index=True).dropna().reset_index(drop=True)
    for name in ["DOWNLOAD DATE", "LATEST ADMISSION DATE"]:
        data[name] = pd.to_datetime(data[name], format="%m/%d/%Y")
    ids = np.random.default_rng(SEED).permutation(data.IDENTIFIER.unique())
    train, valid, test = np.split(ids, [int(.6 * len(ids)), int(.8 * len(ids))])
    data["split"] = np.select([data.IDENTIFIER.isin(train), data.IDENTIFIER.isin(valid)],
                              ["train", "valid"], default="test")
    print(data.groupby("split").IDENTIFIER.agg(["size", "nunique"]))
    return data, train


def features(data):
    train = data.split == "train"
    numeric = data[["AGE"]].astype(float)
    numeric["day"] = (data["LATEST ADMISSION DATE"] - pd.Timestamp("2010-01-01")).dt.days
    numeric = (numeric - numeric[train].mean()) / numeric[train].std()
    arrays = [numeric.to_numpy()]
    for name in CATS:
        categories = sorted(data.loc[train, name].unique())
        arrays.append(pd.get_dummies(pd.Categorical(data[name], categories=categories),
                                     dtype=float).to_numpy())
    return np.column_stack(arrays), len(categories)


def evaluate(model, x, genders):
    # For GaussianNB the log joint splits into fixed and protected contributions.
    # Split the one-hot terms to avoid expanding the full dataset tenfold.
    groups = np.array([np.r_[race, gender] for race in np.eye(5) for gender in np.eye(genders)])
    fixed, inverse = np.unique(x[:, :-7], axis=0, return_inverse=True)
    mu, var = model.theta_, model.var_
    constant = np.log(model.class_prior_) - .5 * np.log(2 * np.pi * var).sum(1)
    constant -= .5 * (mu[:, 2:-7] ** 2 / var[:, 2:-7]).sum(1)
    weights = ((mu[:, 2:-7] - .5) / var[:, 2:-7]).T
    offsets = -.5 * (((groups[:, None] - mu[:, -7:]) ** 2) / var[:, -7:]).sum(2)
    predictions = []
    for start in range(0, len(fixed), 512):
        batch = fixed[start:start + 512]
        score = batch[:, 2:] @ weights + constant
        for k in range(2):
            score -= .5 * (batch[:, k, None] - mu[:, k]) ** 2 / var[:, k]
        predictions.append(np.column_stack([model.classes_[(score + offset).argmax(1)]
                                            for offset in offsets]))
    pred = np.vstack(predictions)[inverse.ravel()]
    actual = x[:, -7:-2].argmax(1) * genders + x[:, -2:].argmax(1)
    factual = pred[np.arange(len(x)), actual]
    sample = np.random.default_rng(SEED).choice(len(x), 100, replace=False)
    assert np.array_equal(model.predict(x[sample]), factual[sample])
    variants = np.c_[np.repeat(x[sample[:10], :-7], 10, axis=0), np.tile(groups, (10, 1))]
    assert np.array_equal(model.predict(variants), pred[sample[:10]].ravel())
    return pred.var(1), factual


def retrain(data, train, smoothing, seed=SEED):
    x, genders = features(data)
    holdout = data.split != "train"
    y = data["BOND AMOUNT"].to_numpy()
    scores, predictions = [], []
    for i in range(4):
        subset = np.random.default_rng(100 + (seed - SEED) * 1000 + SEED + i).choice(train, int(.75 * len(train)), replace=False)
        use = data.IDENTIFIER.isin(subset)
        model = GaussianNB(var_smoothing=smoothing)
        model.partial_fit(x[use], y[use], classes=np.unique(y[use]))
        variance, factual = evaluate(model, x[holdout], genders)
        scores.append(variance)
        predictions.append(factual)
    return np.column_stack(scores), np.column_stack(predictions)


def main():
    data, train = load_data()
    held = data[data.split != "train"].reset_index(drop=True)
    for smoothing in [.01, .1, 1.]:
        variance, pred = retrain(data, train, smoothing)
        valid = held.split == "valid"
        print(smoothing, 'valid', (variance[valid]<200).mean(0),
              (pred[valid]==held.loc[valid,'BOND AMOUNT'].to_numpy()[:,None]).mean(0))
        v = pd.DataFrame(variance[valid]<200)
        print(v.groupby(held.loc[valid,'FACILITY'].to_numpy()).mean().loc[
            held.loc[valid,'FACILITY'].value_counts().head(9).index].round(3))
        np.savez_compressed(OUT / f"pred_{smoothing}.npz", variance=variance, pred=pred)


    for seed in [43, 44]:
        variance, pred = retrain(data, train, 1., seed)
        np.savez_compressed(OUT / f"replica_{seed}.npz", variance=variance, pred=pred)


if __name__ == "__main__":
    main()
