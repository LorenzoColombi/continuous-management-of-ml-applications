"""Summarize the cost sweep, giving each scenario and training seed equal weight."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .environment import SWITCH_COST, TEST_COST
from .sweep import SEEDS, VARIANTS

METRICS = ["fairness", "test_rate", "switches_per_1000", "net"]
RESULTS = Path("results/campaign")


def read_run(variant, seed, reference, directory=RESULTS):
    run = json.loads((directory / f"{variant}_{seed}.json").read_text())
    rows = pd.DataFrame(run["records"])
    if run["seed"] != seed or run["steps"] != 2_007_040 or run["gamma"] != .99:
        raise ValueError(f"Unexpected checkpoint for {variant}, seed {seed}")
    if rows.duplicated(["mode", "scenario", "stream_seed"]).any():
        raise ValueError("Duplicated measurements")
    modes = ["deterministic", "shuffled_feedback", "stochastic", "stochastic_shuffled_feedback"]
    expected_cases = {(mode, row.scenario, row.stream_seed) for row in reference.itertuples()
                      for mode in modes if mode == "deterministic" or row.scenario.startswith("C_")}
    if set(zip(rows["mode"], rows.scenario, rows.stream_seed)) != expected_cases:
        raise ValueError(f"Incomplete evaluation for {variant}, seed {seed}")
    np.testing.assert_allclose(rows.test_rate, rows.tests / rows.n)
    np.testing.assert_allclose(rows.switches_per_1000, 1000 * rows.changes / rows.n)
    paired = rows.merge(reference, on=["scenario", "stream_seed", "n"], validate="many_to_one")
    if len(rows) != 98 or len(paired) != len(rows) or (paired.net > paired.oracle + 1e-10).any():
        raise ValueError("Invalid pairing or oracle bound")
    for field, test, switch in [("net", TEST_COST, SWITCH_COST),
                                ("net_training_cost", run["training_test_cost"], run["training_switch_cost"])]:
        expected = rows.fairness - (test * rows.tests + switch * rows.changes) / rows.n
        np.testing.assert_allclose(rows[field], expected, atol=1e-12)
    return rows.assign(variant=variant, seed=seed)


def main():
    baseline = pd.DataFrame(json.loads(Path("results/comparison_42.json").read_text())["records"])
    oracle = baseline.loc[baseline.method == "Oracle", ["scenario", "stream_seed", "n", "net"]]
    cases = [read_run(v, s, oracle.rename(columns={"net": "oracle"})) for v in VARIANTS for s in SEEDS]
    data = pd.concat(cases, ignore_index=True)
    primary = data[data.scenario.str.startswith("C_")]
    means = primary.groupby(["variant", "mode", "seed"])[METRICS].mean()
    controls = baseline[baseline.scenario.str.startswith("C_")].groupby("method")[METRICS].mean()
    b = data[data.scenario.str.startswith("B_")]
    summary = {"baseline": controls.to_dict("index"), "variants": {},
               "B_deterministic": {}, "paired_net_differences": {}}
    ref = means.loc["long"].loc["stochastic", "net"]
    dm = controls.loc["DMVW-Mem", "net"]
    for variant in VARIANTS:
        values = means.loc[variant]
        by_mode = {}
        for mode, subset in values.groupby(level="mode"):
            by_mode[mode] = dict(mean=subset.mean().to_dict(), sd=subset.std().to_dict(),
                                 seeds=subset.droplevel("mode").to_dict("index"))
        summary["variants"][variant] = by_mode
        summary["B_deterministic"][variant] = (
            b[b.variant == variant].groupby("scenario")[METRICS].mean().to_dict("index"))
        net = values.loc["stochastic", "net"]
        differences = {"vs_long": net - ref, "vs_dmvw": net - dm,
                       "vs_shuffled": net - values.loc["stochastic_shuffled_feedback", "net"]}
        summary["paired_net_differences"][variant] = {
            key: dict(mean=float(delta.mean()), seeds=delta.to_dict())
            for key, delta in differences.items()
        }
    print(means.loc[(slice(None), "stochastic", slice(None)), :].round(5).to_string())
    print(means.groupby(level=[0, 1]).mean().round(5).to_string())
    print(controls.round(5).to_string())
    (RESULTS / "switch_cost_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
