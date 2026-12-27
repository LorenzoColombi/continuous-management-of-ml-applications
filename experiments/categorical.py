"""Categorical Naive Bayes pilot on the original bail amounts."""
from itertools import product

import numpy as np
import pandas as pd
from sklearn.naive_bayes import CategoricalNB

from pilot_bc import CATS, OUT, SEED, load_data


def fit_candidates(data, train):
    train_rows = data.split == "train"
    features = data[CATS].copy()
    features["AGE"] = data.AGE // 5
    features["quarter"] = data["LATEST ADMISSION DATE"].dt.to_period("Q")
    encoded = []
    for key in ["AGE", "quarter", *CATS]:
        categories = sorted(features.loc[train_rows, key].unique())
        encoded.append(pd.Categorical(features[key], categories=categories).codes.astype(int) + 1)
    x = np.column_stack(encoded)
    y = data["BOND AMOUNT"].to_numpy()
    held = x[~train_rows]
    assert np.all(held[:, -2:] > 0)
    fixed, index = np.unique(held[:, :-2], axis=0, return_inverse=True)
    groups = list(product(range(1, 6), range(1, 3)))
    results = []
    for i in range(4):
        subset = np.random.default_rng(SEED + 100 + i).choice(train, int(.75 * len(train)), replace=False)
        use = data.IDENTIFIER.isin(subset)
        model = CategoricalNB(min_categories=x[train_rows].max(0) + 1)
        # Sufficient statistics with Laplace smoothing, avoiding a dense one-hot target.
        model.classes_, labels = np.unique(y[use], return_inverse=True)
        counts = np.bincount(labels)
        model.class_count_ = counts
        model.class_log_prior_ = np.log(counts) - np.log(counts.sum())
        model.n_features_in_ = x.shape[1]
        model.feature_log_prob_ = []
        for col, width in zip(x[use].T, model.min_categories):
            frequency = np.bincount(labels * width + col, minlength=len(counts) * width)
            smoothed = frequency.reshape(len(counts), width) + 1
            model.feature_log_prob_.append(np.log(smoothed) - np.log(smoothed.sum(1, keepdims=True)))
        logp = model.feature_log_prob_
        offsets = [logp[-2][:, race] + logp[-1][:, gender] for race, gender in groups]
        batches = []
        for start in range(0, len(fixed), 512):
            batch = fixed[start:start + 512]
            score = sum(logp[k][:, col].T for k, col in enumerate(batch.T))
            score += model.class_log_prior_
            batches.append(np.column_stack([model.classes_[(score + offset).argmax(1)]
                                            for offset in offsets]))
        pred = np.vstack(batches)[index.ravel()]
        actual = (held[:, -2] - 1) * 2 + held[:, -1] - 1
        factual = pred[np.arange(len(held)), actual]
        sample = np.random.default_rng(SEED).choice(len(held), 200, replace=False)
        variants = np.c_[np.repeat(held[sample, :-2], 10, axis=0), np.tile(groups, (len(sample), 1))]
        direct = model.predict(variants).reshape(-1, 10)
        assert np.array_equal(direct, pred[sample])
        results.append((pred.var(1), factual))
    variance, pred = map(np.column_stack, zip(*results))
    np.savez_compressed(OUT / "categorical.npz", variance=variance, pred=pred)


if __name__ == "__main__":
    dataset, people = load_data()
    fit_candidates(dataset, people)
