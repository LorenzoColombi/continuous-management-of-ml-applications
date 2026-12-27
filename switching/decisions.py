"""Inspect evaluation trajectories or aggregate campaigns four and five."""
import argparse
import json

import numpy as np
import pandas as pd

from .fourth import ROOT, VARIANTS, SEEDS, locations
from .fifth import VARIANTS as FIFTH
from .summarize import METRICS, read_run
from .windows import WIDTH, SHORT, HISTORY, ProbeWindows


def events(trace, facility, targets, outcomes, initial, scenario):
    active = trace["active"]
    old = np.r_[initial, active[:-1]].astype(int)
    tests = trace["feedback"] >= 0
    switches = np.flatnonzero(active != old)
    changes, shifts = [], []
    for t, start, end in zip(switches, np.r_[0, switches[:-1]], np.r_[switches[1:], len(active)]):
        # Compare with keeping the previous model for exactly the same tenure.
        gain = int(outcomes[t:end, active[t]].sum()) - int(outcomes[t:end, old[t]].sum())
        window = slice(max(0, t-20), t)
        changes.append(dict(step=int(t), before=int(old[t]), after=int(active[t]),
                            tenure=int(end-t), tests_since_switch=int(tests[start:t].sum()),
                            tests_last20=int(tests[window].sum()),
                            candidate_last20=int((trace["action"][window] == active[t]+1).sum()),
                            gain=gain, probability=float(trace["chosen"][t] if isinstance(trace, dict)
                                                        else trace["probabilities"][t, active[t]+5])))
    if scenario not in ("C_gradual", "C_shuffled"):
        boundaries = np.flatnonzero(np.diff(facility)) + 1
        for t, end in zip(boundaries, np.r_[boundaries[1:], len(active)]):
            target = targets[facility[t]]
            matches = active[t:end] == target
            hits = np.flatnonzero(matches)
            # First start of an uninterrupted 50-request deployment.
            edges = np.flatnonzero(np.diff(np.r_[False, matches, False]))
            runs = edges[::2][np.diff(edges.reshape(-1, 2), axis=1).ravel() >= 50]
            shifts.append(dict(step=int(t), target=int(target), already=bool(old[t] == target),
                               sustained=int(runs[0]) if runs.size else None,
                               delay=int(hits[0]) if hits.size else None, duration=int(end-t),
                               coverage=float((active[t:end] == target).mean()),
                               tests_before=float(tests[t-50:t].mean()),
                               tests_after=float(tests[t:t+50].mean())))
    return changes, shifts


def validate(trace, row, initial, outcomes, feedback):
    action, active = trace["action"], trace["active"]
    previous = np.r_[initial, active[:-1]]
    tested = (action > 0) & (action <= 4)
    assert len(trace) == row.n and action.max() <= 8
    np.testing.assert_array_equal(active, np.where(action >= 5, action.astype(int)-5, previous))
    np.testing.assert_array_equal(trace["success"], outcomes[np.arange(row.n), active])
    np.testing.assert_array_equal(trace["feedback"][tested], feedback[tested, action[tested]-1])
    assert (trace["feedback"][~tested] == -1).all()
    assert tested.sum() == row.tests and (previous != active).sum() == row.changes
    np.testing.assert_allclose(trace["success"].mean(), row.fairness)
    if row.mode == "stochastic":
        p = trace["probabilities"]
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
        assert (p[np.arange(row.n), action] > 0).all()


def inspect_run(variant, seed, oracle):
    name = f"{variant}_{seed}"
    root, traces = locations(variant)
    run = json.loads((root / f"{name}.json").read_text())
    rows = read_run(variant, seed, oracle, root)
    if variant in FIFTH:
        assert run["observation"] == dict(mode=variant, size=21+4*WIDTH[variant],
                                          recent=SHORT, history=HISTORY)
        assert (run["training_test_cost"], run["training_switch_cost"]) == (.01, 2.)
        assert (run["common_test_cost"], run["common_switch_cost"]) == (.01, .1)
        ref_root, ref_traces = locations("switch_20")
        ref = json.loads((ref_root / f"switch_20_{seed}.json").read_text())
        for field in ("cases", "initial_model_zero_based", "training_test_cost", "training_switch_cost",
                      "common_test_cost", "common_switch_cost"):
            assert run[field] == ref[field]
        with np.load(ref_traces / f"switch_20_{seed}.npz") as baseline, np.load(traces / f"{name}.npz") as trial:
            for key in baseline.files:
                if key.startswith(("outcomes_", "facility_", "targets")):
                    np.testing.assert_array_equal(baseline[key], trial[key])
    if variant == "switch_20":
        prior = json.loads((ROOT.parent / "campaign" / f"{name}.json").read_text())
        assert prior["records"] == run["records"]
    with np.load(traces / f"{name}.npz") as archive:
        changes, shifts = [], []
        rng = np.random.default_rng(2026)
        for i, key in enumerate(run["cases"]):
            scenario = key["scenario"]
            initial = run["initial_model_zero_based"][scenario[0]]
            outcomes = archive[f"outcomes_{i}"]
            shuffled = rng.permutation(outcomes) if scenario.startswith("C_") else None
            subset = rows[(rows.scenario == scenario) & (rows.stream_seed == key["stream_seed"])]
            for row in subset.itertuples():
                trace = archive[f"{row.mode}_{i}"]
                feedback = shuffled if row.mode.endswith("shuffled_feedback") else outcomes
                validate(trace, row, initial, outcomes, feedback)
                if row.mode == "stochastic":
                    c, s = events(trace, archive[f"facility_{i}"], archive["targets"], outcomes,
                                  initial, scenario)
                    rows.loc[row.Index, "nonpositive_per_1000"] = 1000 * sum(x["gain"] <= 0 for x in c) / row.n
                    rows.loc[row.Index, "negative_per_1000"] = 1000 * sum(x["gain"] < 0 for x in c) / row.n
                    changes.extend(dict(case=i, scenario=scenario, seed=seed, **x) for x in c)
                    shifts.extend(dict(case=i, scenario=scenario, seed=seed, **x) for x in s)
    return rows, changes, shifts


def shift_summary(frame):
    needed = frame[~frame.already]
    hits = needed.delay.dropna()
    return dict(boundaries=len(frame), already=int(frame.already.sum()), reached=len(hits),
                missed=len(needed)-len(hits), median_delay=float(hits.median()) if len(hits) else None,
                coverage=frame.coverage.mean(), tests_before=frame.tests_before.mean(),
                tests_after=frame.tests_after.mean())


def monitoring(variant, seed):
    name = f"{variant}_{seed}"
    root, traces = locations(variant)
    run = json.loads((root / f"{name}.json").read_text())
    counts = np.zeros(4, dtype=int)
    current = 0
    with np.load(traces / f"{name}.npz") as archive:
        for i, key in enumerate(run["cases"]):
            if key["scenario"].startswith("C_"):
                trace = archive[f"stochastic_{i}"]
                tested = trace["feedback"] >= 0
                candidate = trace["action"][tested] - 1
                counts += np.bincount(candidate, minlength=4)
                current += int((candidate == trace["active"][tested]).sum())
    return dict(test_counts=counts.tolist(), on_active=current)


def switch_stats(changes):
    if changes.empty:
        return dict(count=0)
    return dict(count=len(changes), median_tests=changes.tests_since_switch.median(),
                any_test_last20=(changes.tests_last20 > 0).mean(),
                tested_destination_last20=(changes.candidate_last20 > 0).mean(),
                positive_gain=(changes.gain > 0).mean(), zero_gain=(changes.gain == 0).mean(),
                negative_gain=(changes.gain < 0).mean(), median_tenure=changes.tenure.median())


def diagnostics(primary, changes, shifts):
    real = primary[primary["mode"] == "stochastic"]
    stalls = real.groupby("seed")[["nonpositive_per_1000", "negative_per_1000"]].mean()
    long = shifts[shifts.scenario.isin(["C_abrupt", "C_recurring", "C_abrupt_jitter",
                                         "C_recurring_jitter"])]
    short = shifts[shifts.scenario == "C_short"]
    need = long[~long.already]
    sustained = need.sustained.dropna()
    return dict(sustained_delay=float(sustained.median()) if len(sustained) else None,
                sustained_missed=len(need)-len(sustained),
                mean=stalls.mean().to_dict(), by_seed=stalls.to_dict("index"),
                nonpositive_count=sum(x["gain"] <= 0 for x in changes),
                negative_count=sum(x["gain"] < 0 for x in changes),
                short_by_seed={int(k): shift_summary(g) for k, g in short.groupby("seed")},
                # Include failures and already-active cases with the same denominator.
                within_100=float((long.delay.fillna(100) < 100).mean()))


def summarize(fifth=False):
    baseline = pd.DataFrame(json.loads((ROOT.parent / "comparison_42.json").read_text())["records"])
    oracle = baseline.loc[baseline.method == "Oracle", ["scenario", "stream_seed", "n", "net"]]
    oracle = oracle.rename(columns={"net": "oracle"})
    controls = baseline[baseline.scenario.str.startswith("C_")].groupby("method")[METRICS].mean()
    summary = {"baseline": controls.to_dict("index"), "variants": {}}
    total = 0
    variants = ("switch_20", *FIFTH) if fifth else VARIANTS
    for variant in variants:
        runs = [inspect_run(variant, seed, oracle) for seed in SEEDS]
        data = pd.concat([r for r, _, _ in runs], ignore_index=True)
        total += int(data.n.sum())
        primary = data[data.scenario.str.startswith("C_")]
        means = primary.groupby(["mode", "seed"])[METRICS].mean()
        real = means.loc["stochastic"]
        print(variant, real.round(5).to_string(), sep="\n")
        changes = pd.DataFrame([x for _, c, _ in runs for x in c])
        shifts = pd.DataFrame([x for _, _, s in runs for x in s])
        assert len(changes) == primary[primary["mode"] == "stochastic"].changes.sum()
        stable = shifts[shifts.scenario.isin(["C_abrupt", "C_recurring", "C_abrupt_jitter",
                                              "C_recurring_jitter"])]
        detail = switch_stats(changes)
        behavior = {seed: dict(monitoring=monitoring(variant, seed),
                               switches=switch_stats(pd.DataFrame(c)),
                               long_shifts=shift_summary(stable[stable.seed == seed]))
                    for seed, (_, c, _) in zip(SEEDS, runs)}
        root, _ = locations(variant)
        config = json.loads((root / f"{variant}_42.json").read_text())
        result = dict(training_test_cost=config["training_test_cost"],
                      training_switch_cost=config["training_switch_cost"],
                      mean=real.mean().to_dict(), sd=real.std().to_dict(), seeds=real.to_dict("index"),
                      modes=means.groupby(level="mode").mean().to_dict("index"),
                      B=data[data.scenario.str.startswith("B_")].groupby("scenario")[METRICS].mean().to_dict("index"),
                      scenarios=primary[primary["mode"] == "stochastic"].groupby("scenario")[METRICS].mean().to_dict("index"),
                      behavior_by_seed=behavior, switches=detail, long_shifts=shift_summary(stable),
                      shifts={k: shift_summary(g) for k, g in shifts.groupby("scenario")})
        if fifth:
            result["observation"] = config.get("observation", dict(mode="base", size=21))
            result["diagnostics"] = diagnostics(primary, [x for _, c, _ in runs for x in c], shifts)
        summary["variants"][variant] = result
        print(result["mean"], detail, result["long_shifts"])
    summary["decisions"] = total
    output = locations(variants[-1])[0]
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print("Validated decisions", total)


def show(args):
    name = f"{args.variant}_{args.seed}"
    root, traces = locations(args.variant)
    run = json.loads((root / f"{name}.json").read_text())
    idx = next(i for i, key in enumerate(run["cases"])
               if key["scenario"] == args.scenario and key["stream_seed"] == args.stream_seed)
    with np.load(traces / f"{name}.npz") as archive:
        trace = archive[f"{args.mode}_{idx}"]
        frame = pd.DataFrame({k: trace[k] for k in ("action", "active", "feedback", "success")})
        frame["facility"] = archive[f"facility_{idx}"]
        previous = np.r_[run["initial_model_zero_based"][args.scenario[0]], trace["active"][:-1]]
        frame["before"] = previous
        frame["changed"] = previous != trace["active"]
        if args.mode == "stochastic":
            probs = trace["probabilities"]
            frame["p_test"] = probs[:, 1:5].sum(1)
            frame["p_change"] = probs[:, 5:].sum(1) - probs[np.arange(len(frame)), 5+previous]
    if args.arm is not None:
        if args.variant not in FIFTH:
            raise ValueError("Window statistics are available only for fifth-campaign variants")
        windows = ProbeWindows(args.variant)
        # Reconstruct the information available before each action, never after it.
        extra = np.empty((len(frame), windows.width))
        for t, (a, f) in enumerate(zip(trace["action"], trace["feedback"])):
            extra[t] = windows.features[args.arm]
            windows.advance(t + 1, (int(a)-1, int(f)) if f >= 0 else None)
        extra[:, 2] = np.rint(extra[:, 2]*SHORT)
        if windows.width >= 4:
            extra[:, 3] = 2*extra[:, 3] - 1
        frame[["recent", "past", "n_recent", "delta", "drift"][:windows.width]] = extra
    if args.switches:
        frame = frame[frame.changed]
    print(frame.loc[args.start:args.start+args.length-1].round(5).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=VARIANTS + FIFTH)
    parser.add_argument("--fifth", action="store_true")
    parser.add_argument("--seed", type=int, default=42, choices=SEEDS)
    parser.add_argument("--scenario", default="C_abrupt")
    parser.add_argument("--stream-seed", type=int, default=0)
    parser.add_argument("--mode", default="stochastic")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--length", type=int, default=30)
    parser.add_argument("--arm", type=int, choices=range(4))
    parser.add_argument("--switches", action="store_true")
    args = parser.parse_args()
    if args.variant:
        show(args)
    else:
        summarize(args.fifth)
