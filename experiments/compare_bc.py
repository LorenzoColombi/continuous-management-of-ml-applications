"""Diagnostic baselines. All policy decisions precede the current test."""
import json

import numpy as np
import pandas as pd

from pilot_bc import OUT, load_data
from scenarios import scenarios


def replay(outcomes, initial, period=200):
    active = initial
    deployed = np.empty(len(outcomes), dtype=int)
    tests = changes = 0
    for start in range(0, len(outcomes), period):
        block = outcomes[start:start+period]
        deployed[start:start+len(block)] = active
        # Test one arm per step in rotation for 80 steps, then switch or keep.
        if len(block) <= 80:
            continue
        scores = block[np.arange(80), np.arange(80) % 4].reshape(20, 4).mean(0)
        tests += 80
        best = scores.argmax()
        if scores[best] - scores[active] > .1:
            active = best
            changes += 1
            deployed[start+80:start+len(block)] = active
    return deployed, tests, changes


def compare(frame, name):
    archive = np.load(OUT / (name + ".npz"))
    passed = archive["variance"] < 200
    correct = archive["pred"] == frame["BOND AMOUNT"].to_numpy()[:,None]
    valid = frame.split == "valid"
    for split in [valid, ~valid]:
        print(name, frame.split[split].iloc[0], passed[split].mean(0), correct[split].mean(0),
              "disagree", np.mean(np.ptp(passed[split].astype(int), axis=1)>0))
    facilities = frame.FACILITY[valid]
    means = pd.DataFrame(passed[valid]).groupby(facilities.to_numpy()).mean()
    means = means.loc[facilities.value_counts().loc[lambda s: s >= 5000].index]
    print("validation",means)
    pairs = [(a,b) for a in means.index for b in means.index if a < b]
    def gain(pair):
        rates = means.loc[list(pair)]
        return rates.max(axis=1).mean() - rates.mean().max()
    pair = max(pairs, key=gain)
    if name != "pred_1.0":
        # Hold the validation-selected reference pair fixed across retrainings.
        pair = ("BRIDGEPORT CC", "MANSON YI")
    print("selected", pair)
    test = frame[~valid].reset_index(drop=True)
    y, acc = passed[~valid], correct[~valid]
    print("test",pd.DataFrame(y).groupby(test.FACILITY.to_numpy()).mean().loc[list(pair)])
    summary = {
        "facilities": list(pair),
        "test_fairness": y.mean(0).tolist(),
        "test_accuracy": acc.mean(0).tolist(),
        "validation_fairness": passed[valid].mean(0).tolist(),
        "validation_accuracy": correct[valid].mean(0).tolist(),
        "facility_fairness": {
            facility: y[test.FACILITY == facility].mean(0).tolist() for facility in pair
        },
        "test_disagreement": float(np.mean(y.any(1) != y.all(1))),
    }
    records = []
    for seed in range(20):
        for scenario, idx in scenarios(test, pair, seed):
            if seed and scenario.startswith("B"):
                continue
            initial = passed[valid].mean(0).argmax() if scenario.startswith("B") else means.loc[list(pair)].mean().argmax()
            outcomes = y[idx]
            chosen, tests, changes = replay(outcomes,initial)
            rate = outcomes[np.arange(len(idx)), chosen].mean()
            records.append(dict(scenario=scenario,seed=seed,n=len(idx),static=outcomes.mean(0).max(),
                                fixed=outcomes[:,initial].mean(),oracle=outcomes.any(1).mean(),policy=rate,
                                net=rate-(.01*tests+.1*changes)/len(idx), switches=changes, tests=tests,
                                accuracy=acc[idx,chosen].mean(),fixed_accuracy=acc[idx,initial].mean()))
    metrics = pd.DataFrame(records)
    metrics["gain"] = metrics.net - metrics.static
    print(metrics.groupby("scenario").mean().round(5).to_string())
    print(metrics.groupby("scenario").gain.agg(["min","max"]))
    summary["scenarios"] = metrics.groupby("scenario").mean().drop(columns="seed").to_dict("index")
    summary["gain_range"] = metrics.groupby("scenario").gain.agg(["min", "max"]).to_dict("index")
    (OUT / (name + "_summary.json")).write_text(json.dumps(summary, indent=2))
    metrics.to_json(OUT / (name + "_metrics.json"), orient="records", indent=2)


if __name__ == "__main__":
    data, train = load_data()
    print("mode", (data.loc[data.split=="test","BOND AMOUNT"] ==
                   data.loc[data.split=="train","BOND AMOUNT"].mode().iloc[0]).mean())
    for name in ["pred_1.0", "categorical", "replica_43", "replica_44"]:
        if (OUT / (name + ".npz")).exists():
            compare(data[data.split!="train"].reset_index(drop=True),name)
