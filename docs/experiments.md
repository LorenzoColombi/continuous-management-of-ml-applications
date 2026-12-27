# Reproducing the eight PPO campaigns

Start with the [installation instructions](../README.md#quick-start). Run all commands from the repository root in order. The full sequence trains multiple policies on CPU. Reduce `--workers` to fit available memory. Direct training commands replace the named checkpoint. The sweep launchers reuse local artifacts, so use a fresh checkout to reproduce the runs after changing training or evaluation code.

## 1. Pilot and baselines

```sh
.venv/bin/python -m switching.train --seed 42 --steps 262144
.venv/bin/python -m switching.evaluate --seed 42 --repeats 3
```

This creates the candidate prediction cache, the pilot checkpoint and `results/comparison_42.json`. The latter contains deterministic PPO, Keep, DMVW-Mem and Oracle scores. Later campaigns use these baseline records on the same sequences. The optional preliminary study runs with `.venv/bin/python experiments/run_pilot.py` and also fits alternative candidate sets.

## 2. Training duration, discount and test cost

Run each variant from the repository root. Each training command starts from scratch and writes its own checkpoint under `output/ppo/<variant>/`.

```sh
for variant in long gamma low_cost free_test
do
    .venv/bin/python -m switching.train --variant "$variant"
    .venv/bin/python -m switching.campaign "$variant"
done
```

All variants request 2,000,000 steps and complete 2,007,040. SB3 completes the last rollout of 8,192 transitions. Long uses gamma 0.99 and the others use 0.999. The training probe cost is 0.01 for long and gamma, 0.001 for low_cost and zero for free_test. All runs use seed 42 by default. The paired baseline records are in `results/comparison_42.json`.

Each file in `results/campaign/` records the deterministic evaluation on B and C, plus three diagnostics on C. The shuffled-feedback control permutes the rows available to probes while scoring service on the original sequence. Stochastic evaluation samples actions from the policy with the same seed for real and shuffled feedback. The field `net` uses a common probe cost of 0.01 across policies. The field `net_training_cost` applies the respective training cost.

## 3. Switch cost across three seeds

```sh
.venv/bin/python -m switching.sweep --workers 4
.venv/bin/python -m switching.summarize
```

This sweep uses seeds 42, 43 and 44 with gamma 0.99. The reference (`long`) uses test cost 0.01 and switch cost 0.1. The variants `switch_05`, `switch_10` and `switch_20` increase the training switch cost to 0.5, 1 and 2. At switch cost 0.1, `low_test` and `free_99` use test costs 0.001 and 0 respectively. The launcher reuses checkpoints and completed evaluations in their existing folders.

`results/campaign/switch_cost_summary.json` averages three stream draws for each of eight C scenarios, then weights scenarios equally. SD is the sample standard deviation across three training seeds. Each training seed also seeds stochastic inference. For comparisons use `net` (0.01 per test, 0.1 per switch). Each run also reports `net_training_cost` with that variant's own penalties. B controls are evaluated deterministically and logged in individual run files.

## 4. Test and switch costs with decision traces

Run the following from the repository root after preparing the baseline and third campaign. Existing checkpoints and up-to-date traces are reused.

```sh
.venv/bin/python -m switching.fourth --workers 4
.venv/bin/python -m switching.decisions
.venv/bin/python -m switching.decisions --variant switch_20 --seed 42 --scenario C_abrupt --stream-seed 0 --start 4300 --length 20
.venv/bin/python -m switching.timeline switch_20
```

The grid crosses training probe costs 0.01, 0.02 and 0.05 with switch costs 2 and 4, using the same seeds, gamma, duration and evaluation costs as the third sweep. The reference is switch_20. Each stochastic rollout uses its training seed for action sampling. The baseline uses the original three stream draws. Scenario C results are exploratory because previous campaigns used these same streams. B is a deterministic control only.

Per-run metrics and the case index are in `results/fourth/<variant>_<seed>.json`. Evaluation traces are compressed locally in `output/fourth/<variant>_<seed>.npz`. Use the example above to inspect requests or append `--switches` to filter for effective changes. Array keys follow `<mode>_<case index>`. Each row is one decision, indexed from zero. The active model is the deployed model after the action. Feedback is -1 without a test, otherwise 0 or 1. Success scores the real deployed model. The nine action probabilities are saved for stochastic C with real feedback. Facility codes 0 and 1 denote Bridgeport CC and Manson YI, -1 denotes other facilities. Facility, targets and full outcomes are for offline analysis only. The policy sees only the environment observation.

The summary validates each trace against its scores and all three reference runs against the prior campaign. Performance averages weight seeds and C scenarios equally. Behavioral fractions pool individual events. The last 20 requests exclude the switch itself. Gain compares successful requests with the previous model over the same interval until the next switch or end, before penalties. It is a local replay diagnostic and ignores effects on subsequent actions.

Adaptation targets are the training partition's best models per facility. Delay is the zero-based time to first deployment after a boundary, excluding already active targets and reporting misses separately. Coverage averages the fraction of each new segment served by its target. Long shifts pool abrupt and recurring scenarios with and without jitter. Short and transient shifts are separate. Gradual and shuffled streams have no discrete regime boundaries. Test rates before and after each boundary use 50 requests on each side.

## 5. Observation ablation

The fourth campaign's switch_20 checkpoints and traces are the paired reference. Run the following after preparing them.

```sh
.venv/bin/python -m switching.fifth --workers 3
.venv/bin/python -m switching.decisions --fifth
.venv/bin/python -m switching.decisions --variant drift --arm 3 --start 3995 --length 20
.venv/bin/python -m switching.timeline drift
```

All nine new runs use the same PPO settings as switch_20 (training costs 0.01 and 2, evaluation costs 0.01 and 0.1). Seeds are 42–44. The original 21 features remain first. Extra features are grouped by model. Only explicit probes enter the statistics. Windows advance every request, including steps without probes.

| Variant | Inputs | Features added to the previous row for each model |
| --- | ---: | --- |
| switch_20 | 21 | Reference |
| windows | 33 | Recent and historical success estimates, recent test count divided by 100 |
| delta | 37 | Signed difference mapped to [0,1] |
| drift | 41 | Magnitude of difference scaled by posterior uncertainty |

The most recent 100 requests and the preceding 500 are disjoint. Both estimates use Beta(1,1) smoothing, so p = (successes + 1)/(tests + 2). The signed difference d is recent minus historical, set to zero when either window has no tests. The fourth feature is (1+d)/2. The fifth is |d|/(|d|+s), where s is the square root of the sum of both posterior variances p(1-p)/(tests+3). This continuous signal has no calibrated significance threshold. The arm inspector reconstructs these statistics before each action and displays the actual count and signed difference.

Results are in `results/fifth/summary.json` and per-run JSON files. Raw evaluation traces are in `output/fifth/`. The summary checks the outcome arrays, facility sequences, initial models and targets against the fourth campaign. Nonpositive and negative gain rates use equal-weight per-stream rates per 1,000 requests. Gain uses the local counterfactual described above. Long-shift within_100 includes all boundaries and measures whether the target served at least one of the first 100 requests. Median delay excludes misses and previously active targets. A post-hoc check, sustained_delay, requires 50 consecutive requests on the target and reports the start of that run. Sustained misses are counted separately. Use coverage and missed counts alongside it. The streams were used in previous exploratory comparisons. Changing input size also changes first-layer initialization and parameter count.

## 6. Inference temperature

Use the fourth and fifth campaign checkpoints and trace archives for switch_20 and drift. No training is required.

```sh
.venv/bin/python -m switching.sixth --workers 6
.venv/bin/python -m switching.temperature_results
```

On each of the 24 C streams, actions are sampled from softmax(logits / T) for T in {1, 0.9, 0.8, 0.7, 0.5}. For each checkpoint seed s in {42, 43, 44}, five runs use torch seeds s + 1000 j, j = 0,...,4, paired across temperatures. T=1 with j=0 must reproduce the archived action sequence. T=0 reuses the archived deterministic deployment once. Each stochastic rollout updates its own observations from the probes actually selected. Evaluation costs are 0.01 per test and 0.1 per effective switch.

Local archives in `output/sixth/` contain actions and, for positive temperatures, sampled-action probabilities indexed by case from the source campaign. The launcher skips existing archives. `results/sixth/` holds per-stream metrics for each policy and a summary. Test/fairness rates are fractions. Nonpositive counts a switch with zero or negative local gain and negative counts only losses, both per 1,000 requests. The prior campaign definition of gain applies. Means weight each training seed, action replicate and stream equally within a temperature. Standard deviations use three seed means. Pooled boundary statistics use the same definitions as the fifth campaign. Compare failure fractions and coverage alongside successful delays. Sampling replicates do not increase the number of independent training seeds. The same exploratory C scenarios have been reused across campaigns.

## 7. Selective switch penalties

Run after the sixth campaign, including its T=1 action archives and per-stream JSON.

```sh
.venv/bin/python -m switching.seventh --workers 6
.venv/bin/python -m switching.temperature_results --seventh
```

With T=1, subtract λ in {0, 0.25, 0.5, 1, 1.5, 2} from the logits of the three switches to inactive models. The logit of selecting the current model stays unchanged, as do the keep and test logits. Normalization changes their absolute probabilities. For a fixed observation the odds of switching versus all other actions are multiplied by exp(−λ). No penalty is added to the evaluation cost. Policies are modified only at inference. Training checkpoints, streams, paired sampling seeds and metrics match the sixth campaign.

The launcher writes 180 compressed archives under `output/seventh/`. Each archive contains 24 C trajectories with sampled actions and their probabilities. The λ=0 actions must reproduce T=1 exactly. The summary checks the matching scores, counts and oracle bounds. `results/seventh/summary.json` includes seed means and paired differences from λ=0. The comparison unit for paired counts is a checkpoint and sampling seed averaged across all 24 streams. Five draws per checkpoint measure sampling variability and share the same training run. Adaptation statistics pool regime changes across draws. A local gain of zero counts as nonpositive. This is exploratory reuse of the C scenarios, without a prespecified fairness equivalence margin.

## 8. Joint temperature and switch penalties

Run after the seventh campaign. Only the original switch_20 PPO checkpoints are used, with training seeds 42–44 and five paired inference draws per seed. The 24 C streams are the same exploratory evaluation cases as before.

```sh
.venv/bin/python -m switching.eighth --workers 6
.venv/bin/python -m switching.temperature_results --eighth
```

The inference distribution is softmax((z − λ m) / T), where m is 1 only for changes to inactive models. At fixed T, relative to λ=0, the switch odds multiplier is exp(−λ/T). Reward still charges 0.01 per test and 0.1 per effective switch.

| Config | T | λ |
| --- | ---: | --- |
| ref | 1 | 1.5 |
| A, B, C, D | 1 | 2.5, 3, 4, 5 |
| E, F, G | 0.9 | 1, 1.5, 2 |
| H, I, L | 0.8 | 1, 1.5, 2 |

The reference must reproduce the archived seventh-campaign actions and per-stream scores. The launcher skips existing archives in `output/eighth/`. The summary in `results/eighth/summary.json` reports both pooled and per-seed checks using unrounded values. Each trajectory has equal weight for fairness, tests, switch rate and net reward. The required limits are fairness ≥0.67, test rate <0.30, switches per 1,000 <2, net reward above the DMVW-Mem mean on the same streams and missed adaptations <1%. The last metric pools required changes on abrupt and recurring streams with and without jitter. It excludes boundaries where the target is already active. A miss means the target never became active before the next boundary or episode end. Reaching it once suffices for this criterion. The separate sustained measure requires 50 consecutive requests. Replicate counts are descriptive and share the same three trained policies.
