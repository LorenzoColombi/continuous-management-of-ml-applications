# Adaptive model switching under controlled shifts

The current benchmark evaluates whether PPO can decide **when to test a candidate model and when to replace the deployed model** as the mix of requests changes. It uses real requests from Bridgeport CC and Manson YI to construct controlled shifts. The benchmark extends the [original bandit study](paper/README.md).

## Run the benchmark

Use Python 3.12 and run these commands from the repository root.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r switching/requirements.txt
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -m switching.train
.venv/bin/python -m switching.evaluate
```

[Training](switching/train.py) fits three PPO policies on CPU and saves their checkpoints under `output/controlled_shifts/checkpoints/`. Each seed requests two million steps. Stable-Baselines3 completes the last rollout, bringing each run to 2,007,040 steps. The first run builds a prediction cache from the bundled data. [Evaluation](switching/evaluate.py) prints a comparison and writes every per-stream result, along with checkpoint settings, to `output/controlled_shifts/evaluation.json`.

## Configure a run

| Setting | Default | Where to change it |
| --- | --- | --- |
| PPO training seeds | 42, 43, 44 | `--seeds` on both commands |
| Training steps per seed | 2,000,000 requested | `--steps` on training |
| Discount factor | 0.99 | `--gamma` on training |
| Training costs for a test and an effective switch | 0.01 and 2.0 | `--test-cost` and `--switch-cost` on training |
| Evaluation draws per stream pattern | 3 | `--repeats` on evaluation |
| PPO action selection at evaluation | Stochastic, seeded by checkpoint seed | `--deterministic` on evaluation |
| Checkpoint directory | `output/controlled_shifts/checkpoints/` | `--checkpoint-dir` on both commands |
| Evaluation JSON | `output/controlled_shifts/evaluation.json` | `--output` on evaluation |

For a short end-to-end check, use a separate checkpoint directory. Its scores serve as a verification of the pipeline.

```sh
.venv/bin/python -m switching.train --seeds 42 --steps 8192 --checkpoint-dir output/smoke
.venv/bin/python -m switching.evaluate --seeds 42 --repeats 1 --checkpoint-dir output/smoke --output output/smoke/evaluation.json
```

The PPO architecture and rollout settings are in [train.py](switching/train.py). To compare training costs, train each setting to its own checkpoint directory and evaluate both with the same seeds and repeats. The evaluation reward always charges **0.01 per test and 0.1 per effective switch**. The scorer and oracle share these constants. [Reward constants](switching/environment.py) · [Oracle](switching/baselines.py)

## How the benchmark works

1. **Fit candidates and precompute outcomes.** The pipeline reads [data.zip](data/data.zip) and splits by person identifier into 60% for fitting four Gaussian Naive Bayes candidates, 20% for PPO training and 20% for evaluation. Each candidate uses a different subset of the fitting partition and `var_smoothing=1`. A candidate passes the fairness check on a request if the variance of its bond predictions across ten race and gender combinations is strictly below 200. This is a measure of prediction sensitivity to those attributes. [Data processing and fitting](experiments/data.py)
2. **Construct streams.** PPO trains on 2,000-request episodes. Evaluation draws from the held-out people in the two facilities and builds eight patterns including abrupt, gradual, recurring, short, transient and shuffled shifts. Two patterns vary the start position. The default yields 24 streams shared by all methods. [Training sampler and facility pair](switching/streams.py) · [Evaluation patterns](experiments/scenarios.py)
3. **Run one decision per request.** PPO may keep the active model, test one of the four candidates while the active model serves, or switch immediately. A test reveals only the selected candidate's outcome on that request. The 21-feature observation records the active flag, Beta mean and uncertainty, test age and recent test success per candidate, plus time since the last switch. [Gymnasium environment](switching/environment.py)
4. **Compare on the same sequences.** Keep serves the initial model throughout. DMVW-Mem tests once per request and deploys a replacement on the next request. The oracle uses the full future sequence and maximizes net reward with charged switches. All methods start with the candidate that had the highest mean fairness across the two facilities in the PPO training partition. [Baselines](switching/baselines.py) · [Evaluator and metrics](switching/evaluate.py)

## Reference results

Mean results on the 24 evaluation streams. PPO uses stochastic inference with one draw per training seed.

| Policy | Fairness | Requests tested | Switches / 1,000 | Net reward |
| --- | ---: | ---: | ---: | ---: |
| Keep | 63.59% | 0% | 0.00 | 0.63590 |
| DMVW-Mem | 67.76% | 100% | 0.47 | 0.66759 |
| PPO | 67.61% | 32.06% | 4.24 | 0.67248 |
| Oracle | 75.22% | 0% | 74.30 | 0.74480 |

PPO uses 67.94% fewer tests than DMVW-Mem with a 0.15 percentage-point fairness gap and more frequent switches. The results describe controlled replay and an exploratory evaluation with three training seeds. The earlier deterministic pilot on the same streams obtained the same scores as Keep. [Reference records](results/controlled_shifts/reference.json) · [Pilot records](results/controlled_shifts/pilot.json)

## Observation and monitoring ablations

The ablation runner trains three seeds for each variant and evaluates them on the same streams and costs as the reference.

```sh
.venv/bin/python -m switching.ablation --workers 6
```

The `no_uncertainty` variant removes the four Beta standard deviations from the observation. The `monitor_active` variant tests the deployed model on every request after applying any switch and adds the result to its Beta and recent history. An explicit test of a different model incurs a second test. Testing the deployed model explicitly is counted once. The inference policy still chooses from the nine actions. The mandatory test is charged during training and evaluation. Thus its test rate counts tests per request and can exceed 100%.

Checkpoints are stored in `output/ablations/` and per-stream results in `results/ablations/`. The runner reuses existing checkpoints. PPO training and evaluation should be rerun in a fresh directory after changing the implementation.

Both variants use 2,007,040 training steps per seed, gamma 0.99 and training costs of 0.01 per test and 2 per effective switch. The comparison averages the same 24 evaluation streams across seeds 42, 43 and 44. Evaluation charges 0.01 per test and 0.1 per switch.

| Policy | Fairness | Tests per request | Switches / 1,000 | Net reward |
| --- | ---: | ---: | ---: | ---: |
| Keep | 63.59% | 0.000 | 0.00 | 0.63590 |
| DMVW-Mem | 67.76% | 1.000 | 0.47 | 0.66759 |
| PPO reference | 67.61% | 0.321 | 4.24 | 0.67248 |
| PPO without uncertainty | 66.12% | 0.473 | 18.29 | 0.65465 |
| PPO with active monitoring | 67.63% | 1.245 | 4.40 | 0.66344 |
| Oracle | 75.22% | 0.000 | 74.30 | 0.74480 |

The no-uncertainty results vary substantially across training seeds. Fairness is 63.35%, 67.98% and 67.04% for seeds 42, 43 and 44. Each policy has one stochastic evaluation per stream. These exploratory results use the same held-out people and controlled scenarios as the reference. [No-uncertainty records](results/ablations/no_uncertainty.json) · [Active-monitoring records](results/ablations/monitor_active.json)

## Joint fairness and accuracy

The joint PPO agent uses the same base observation and action space. Its training reward averages the deployed model’s binary fairness outcome and exact-match accuracy, then subtracts the monitoring and switch costs. Accuracy is 1 when the predicted bond amount equals the recorded amount using the request’s original features. Only the reward uses accuracy. Monitoring still updates the observation with fairness outcomes.

```sh
.venv/bin/python -m switching.train --accuracy-weight 0.5 --checkpoint-dir output/joint_accuracy
.venv/bin/python -m switching.evaluate --include-accuracy --checkpoint-dir output/joint_accuracy --output results/accuracy/joint_ppo.json
```

Add `--include-accuracy` when evaluating any existing checkpoint to score its deployment decisions on both outcomes. The JSON reports `net` for the original fairness objective and `joint_net` for the equal-weight objective. Both charge 0.01 per test and 0.1 per effective switch. The oracle in this comparison still optimizes the fairness objective. [Per-stream results](results/accuracy/)

| Policy | Fairness | Accuracy | Tests per request | Switches / 1,000 | Fairness net | Joint net |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Keep | 63.59% | 7.80% | 0.000 | 0.00 | 0.63590 | 0.35696 |
| DMVW-Mem | 67.76% | 7.78% | 1.000 | 0.47 | 0.66759 | 0.36768 |
| PPO reference | 67.61% | 7.78% | 0.321 | 4.24 | 0.67248 | 0.37331 |
| PPO without uncertainty | 66.12% | 7.77% | 0.473 | 18.29 | 0.65465 | 0.36292 |
| PPO with active monitoring | 67.63% | 7.79% | 1.245 | 4.40 | 0.66344 | 0.36423 |
| PPO fairness + accuracy | 65.52% | 7.79% | 0.232 | 2.15 | 0.65268 | 0.36403 |
| Fairness oracle | 75.22% | 7.65% | 0.000 | 74.30 | 0.74480 | 0.40696 |

## Original work

This fork builds on *Continuous Management of Machine Learning-Based Application Behavior* by Marco Anisetti, Claudio A. Ardagna, Nicola Bena, Ernesto Damiani and Paolo G. Panero. The original implementation, citation and acknowledgements are preserved with the paper artifacts. [Original implementation and attribution](paper/README.md) · [Paper](https://arxiv.org/abs/2311.12686)

## Ablation figures

The fairness plot uses the saved per-stream results. Dots show training seeds and diamonds show their mean. The training reward plot uses Stable-Baselines3's rolling mean episode return divided by the 2,000 requests per episode. Lines show the mean across seeds and bands show the minimum and maximum. Training reward charges 2 per effective switch, while the evaluation table charges 0.1.

![Production fairness by configuration and training seed](results/ablations/figures/production_fairness.png)

![Training reward by configuration](results/ablations/figures/training_reward.png)

The time-series view shows the abrupt evaluation scenario, which changes from Bridgeport CC to Manson YI at request 4,001. Each line is a trailing 200-request average of binary production fairness outcomes. PPO averages nine runs per configuration (three training seeds and three stream draws). DMVW-Mem and Keep average the same three stream draws. Keep serves the initial model throughout.

![Production fairness over time around the abrupt shift](results/ablations/figures/production_fairness_over_time.png)

The binary outcomes are available in [the per-step archive](results/ablations/figures/production_fairness_per_step.npz), with one row per run and one column per request. Regenerate the plot using the reference and ablation checkpoints.

```sh
.venv/bin/python -m switching.plot_fairness_over_time --baseline-dir output/controlled_shifts/checkpoints
```


Install Matplotlib in the experiment environment and run:

```sh
.venv/bin/python -m pip install matplotlib
.venv/bin/python -m switching.plot_ablations
```

To regenerate the training plot, train each mode with CSV logging in its own directory, then pass the parent directory to the plotter.

```sh
for mode in baseline no_uncertainty monitor_active; do
  .venv/bin/python -m switching.train --mode "$mode" --checkpoint-dir "output/plot_runs/$mode"
done
.venv/bin/python -m switching.plot_ablations --training-root output/plot_runs
```
