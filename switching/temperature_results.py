"""Reconstruct deployment paths for temperature or selective penalty sweeps."""
import argparse
import json

import numpy as np
import pandas as pd

from .decisions import events, shift_summary
from .environment import TEST_COST, SWITCH_COST
from . import sixth, seventh, eighth
from .fourth import locations, SEEDS

METRICS = ["fairness", "test_rate", "switches_per_1000", "net", "nonpositive", "negative"]
LONG = {"C_abrupt", "C_recurring", "C_abrupt_jitter", "C_recurring_jitter"}


def reconstruct(actions, initial, y, chosen):
    n = len(y)
    if actions.shape != (n,) or not np.isin(actions, np.arange(9)).all():
        raise ValueError("Invalid actions")
    if chosen.shape != (n,) or not ((chosen > 0) & (chosen <= 1)).all():
        raise ValueError("Invalid action probabilities")
    steps = np.arange(n)
    last = np.maximum.accumulate(np.where(actions >= 5, steps + 1, 0))
    active = np.r_[initial, actions.astype(int)-5][last]
    tested = (actions > 0) & (actions <= 4)
    feedback = np.full(n, -1, dtype=np.int8)
    feedback[tested] = y[tested, actions[tested]-1]
    return dict(action=actions, active=active, feedback=feedback, chosen=chosen)


def score_case(trace, y, initial, facility, targets, scenario):
    changes, shifts = events(trace, facility, targets, y, initial, scenario)
    n = len(y)
    fairness = float(y[np.arange(n), trace["active"]].mean())
    tests = int((trace["feedback"] >= 0).sum())
    bad = sum(x["gain"] <= 0 for x in changes)
    worse = sum(x["gain"] < 0 for x in changes)
    metrics = dict(tests=tests, changes=len(changes), fairness=fairness, test_rate=tests/n,
                   switches_per_1000=1000*len(changes)/n, nonpositive=1000*bad/n,
                   negative=1000*worse/n, nonpositive_count=bad, negative_count=worse,
                   net=fairness-(TEST_COST*tests+SWITCH_COST*len(changes))/n)
    return metrics, shifts


def evaluate_seed(policy, seed, oracle, reference, grid=sixth):
    root, traces = locations(policy)
    prior = json.loads((root / f"{policy}_{seed}.json").read_text())
    initial = prior["initial_model_zero_based"]["C"]
    prior_rows = {(r["scenario"], r["stream_seed"], r["mode"]): r for r in prior["records"]}
    records, shifts = [], []
    with np.load(traces / f"{policy}_{seed}.npz") as archive:
        cases = {i: (key, archive[f"outcomes_{i}"], archive[f"facility_{i}"])
                 for i, key in enumerate(prior["cases"]) if key["scenario"].startswith("C_")}
        targets = archive["targets"]
        assert len(cases) == 24 and initial == reference["initial"]
        np.testing.assert_array_equal(targets, reference["targets"])
        for i, (key, y, facility) in cases.items():
            np.testing.assert_array_equal(y, reference[f"outcomes_{i}"])
            np.testing.assert_array_equal(facility, reference[f"facility_{i}"])
            assert key == reference["cases"][i] and len(y) == key["n"]
    for value, draw in grid.runs(seed):
        t, penalty = grid.parameters(value)
        meta = dict(policy=policy, seed=seed, temperature=t, draw=draw)
        if grid is not sixth:
            meta["penalty"] = penalty
        if grid is eighth:
            meta["config"] = value
        with np.load(grid.TRACES / (grid.filename(policy, seed, value, draw) + ".npz")) as batch:
            for i, (key, y, facility) in cases.items():
                actions = batch[f"action_{i}"]
                probability = batch[f"p_{i}"] if t else np.ones(len(y))
                trace = reconstruct(actions, initial, y, probability)
                metrics, boundaries = score_case(trace, y, initial, facility, targets, key["scenario"])
                pair = key["scenario"], key["stream_seed"]
                if t == 0 or (t == 1 and draw == seed and not meta.get("penalty")):
                    row = prior_rows[(*pair, "stochastic" if t else "deterministic")]
                    for field in ("tests", "changes", *METRICS[:4]):
                        np.testing.assert_allclose(metrics[field], row[field], atol=1e-12, rtol=0)
                assert metrics["net"] <= oracle[pair] + 1e-10
                records.append(dict(**meta, **key, **metrics))
                shifts.extend(dict(**meta, **key, **event) for event in boundaries)
    return records, shifts


def describe(rows, shifts):
    long = shifts[shifts.scenario.isin(LONG)]
    short = shifts[shifts.scenario == "C_short"]
    needed = long[~long.already]
    stable = needed.sustained.dropna()
    return dict(**rows[METRICS].mean().to_dict(), long=shift_summary(long), short=shift_summary(short),
                sustained_delay=float(stable.median()) if len(stable) else None,
                sustained_missed=len(needed)-len(stable))


def criteria(result, dm_net):
    long = result["long"]
    required = long["missed"] + long["reached"]
    rate = long["missed"] / required if required else None
    tests = dict(fairness=result["fairness"] >= .67, monitoring=result["test_rate"] < .30,
                 switches=result["switches_per_1000"] < 2, reward=result["net"] > dm_net,
                 misses=rate is not None and rate < .01)
    return dict(miss_rate=rate, checks=tests, passed=sum(tests.values()), all_pass=all(tests.values()))


def main(grid=sixth):
    axis, levels = {sixth: ("temperature", sixth.TEMPERATURES),
                    seventh: ("penalty", seventh.PENALTIES),
                    eighth: ("config", eighth.CONFIGS)}[grid]
    grid.ROOT.mkdir(parents=True, exist_ok=True)
    base = pd.DataFrame(json.loads((grid.ROOT.parent / "comparison_42.json").read_text())["records"])
    base = base[base.scenario.str.startswith("C_")]
    oracle = base[base.method == "Oracle"].set_index(["scenario", "stream_seed"]).net.to_dict()
    summary = dict(baseline=base.groupby("method")[METRICS[:4]].mean().to_dict("index"), policies={})
    root, traces = locations("switch_20")
    prior = json.loads((root / "switch_20_42.json").read_text())
    with np.load(traces / "switch_20_42.npz") as archive:
        reference = {k: archive[k] for k in archive.files if k.startswith(("facility_", "outcomes_", "targets"))}
    reference.update(cases=prior["cases"], initial=prior["initial_model_zero_based"]["C"])
    total = 0
    for policy in grid.POLICIES:
        experiments = [evaluate_seed(policy, s, oracle, reference, grid) for s in SEEDS]
        records = [r for rows, _ in experiments for r in rows]
        df = pd.DataFrame(records)
        shifts = pd.DataFrame([x for _, events_ in experiments for x in events_])
        assert not df.duplicated(["seed", axis, "draw", "scenario", "stream_seed"]).any()
        assert len(df) == len(SEEDS)*24*len(list(grid.runs(SEEDS[0])))
        total += int(df.n.sum())
        (grid.ROOT / f"{policy}.json").write_text(json.dumps(records, allow_nan=False, indent=2)+"\n")
        summary["policies"][policy] = {}
        if grid is seventh:
            previous = pd.DataFrame(json.loads((sixth.ROOT / f"{policy}.json").read_text()))
            keys = ["seed", "draw", "scenario", "stream_seed"]
            original = previous[previous.temperature == 1].astype({"draw": int}).set_index(keys).sort_index()
            current = df[df.penalty == 0].set_index(keys).sort_index()
            pd.testing.assert_frame_equal(original, current[original.columns], check_exact=True, check_dtype=False)
        if grid is eighth:
            previous = pd.DataFrame(json.loads((seventh.ROOT / f"{policy}.json").read_text()))
            keys = ["seed", "draw", "scenario", "stream_seed"]
            original = previous[previous.penalty == 1.5].set_index(keys).sort_index()
            current = df[df.config == "ref"].set_index(keys).sort_index()
            pd.testing.assert_frame_equal(original, current[original.columns], check_exact=True)
            assert len(shifts) == len(df) // 24 * 291
        for t in levels:
            rows, bounds = df[df[axis] == t], shifts[shifts[axis] == t]
            result = describe(rows, bounds)
            result["by_seed"] = {s: describe(rows[rows.seed == s], bounds[bounds.seed == s]) for s in SEEDS}
            if grid is eighth:
                dm_net = summary["baseline"]["DMVW-Mem"]["net"]
                temperature, penalty = grid.parameters(t)
                result.update(temperature=temperature, penalty=penalty, **criteria(result, dm_net))
                for seed_row in result["by_seed"].values():
                    seed_row.update(criteria(seed_row, dm_net))
                result["all_seeds_pass"] = all(row["all_pass"] for row in result["by_seed"].values())
                result["replicates_passed"] = 0
                for (seed, draw), group in rows.groupby(["seed", "draw"]):
                    subset = bounds[(bounds.seed == seed) & (bounds.draw == draw)]
                    assert len(group) == 24 and len(subset) == 291
                    result["replicates_passed"] += int(criteria(describe(group, subset), dm_net)["all_pass"])
            if grid in (seventh, eighth):
                paired = rows.groupby(["seed", "draw"])[METRICS].mean()
                baseline = df[df[axis] == ("ref" if grid is eighth else 0)].groupby(["seed", "draw"])[METRICS].mean()
                diff = paired - baseline
                dm = summary["baseline"]["DMVW-Mem"]
                result["paired"] = dict(
                    replicates=len(diff), mean_delta=diff.mean().to_dict(),
                    lower=(diff < 0).sum().to_dict(),
                    higher=(diff > 0).sum().to_dict(),
                    net_above_dm=int((paired.net > dm["net"]).sum()),
                    by_seed=diff.groupby(level="seed").mean().to_dict("index"))
            result["sd"] = rows.groupby("seed")[METRICS].mean().std().to_dict()
            result["scenarios"] = rows.groupby("scenario")[METRICS].mean().to_dict("index")
            summary["policies"][policy][str(t)] = result
            print(policy, t, rows[METRICS].mean().round(5).tolist(), result["long"]["median_delay"],
                  result["long"]["missed"], result["long"]["coverage"])
    summary["decisions"] = total
    (grid.ROOT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    print("Validated decisions", total)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--seventh", action="store_true")
    group.add_argument("--eighth", action="store_true")
    args = parser.parse_args()
    main(eighth if args.eighth else seventh if args.seventh else sixth)
