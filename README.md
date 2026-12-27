# Learning when to test and switch ML models

This research fork studies how a service can maintain a fairness requirement while paying for monitoring and model changes. A **PPO agent** trained with [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) makes one decision per request in a [Gymnasium environment](switching/environment.py). It can keep the deployed model, test one of four candidates, or deploy a different candidate immediately.

The project extends the [original bandit study](paper/README.md) with offline replay, a common evaluation protocol and eight experimental campaigns. The PPO results below come from this fork.

[Quick start](#quick-start) · [Results](#results) · [Reproduce the campaigns](docs/experiments.md) · [Original paper and citation](paper/README.md#Citation)

## Quick start

Run these commands from the repository root with Python 3.12. The examples use a POSIX shell.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r switching/requirements.txt
.venv/bin/python -m unittest discover -s tests
```

Train a pilot policy and compare it with the three baselines.

```sh
.venv/bin/python -m switching.train --seed 42 --steps 262144
.venv/bin/python -m switching.evaluate --seed 42 --repeats 3
```

The first run reads [the compressed dataset](data/data.zip), fits the candidates and caches their predictions. The commands write a checkpoint to `output/ppo/seed_42.zip` and replace [the pilot comparison](results/comparison_42.json). This pilot uses deterministic inference. The later stochastic experiments require longer training and additional traces.

**To inspect results without training**, open the [joint sweep summary](results/eighth/summary.json). To regenerate the results, follow the [campaign guide](docs/experiments.md) in order. Checkpoints, prediction caches and individual action archives stay local under `output/`.

## What the agent sees and does

For each request, the simulator has precomputed a binary outcome for each candidate. The policy sees the outcomes of explicit tests only. A test updates the next observation. A switch changes which model serves the current request.

| Action | Effect on service | Information revealed |
| --- | --- | --- |
| 0 | Keep the current model | None |
| 1–4 | Keep serving and test model 0–3 | One binary test result |
| 5–8 | Deploy model 0–3 immediately | None |

Selecting the active model again counts as keeping it. The [base observation](switching/environment.py) has 21 features. Each model contributes an active flag, the mean and standard deviation of a Beta posterior, time since its last test and success rate over its last 20 tests. The last feature is time since the last effective switch. [Campaign 5](switching/windows.py) adds statistics from two disjoint time windows.

### Fairness and reward

For each request, the candidate predicts bond amount for ten combinations of race and gender while the other inputs stay fixed. A candidate passes when the variance of these predictions is **strictly below 200**. Reported fairness is the fraction of served requests that pass this check. It measures sensitivity to those input changes. It does not establish group parity or predictive accuracy.

All policies are compared using the same mean net reward.

```text
net = fairness − 0.01 × tests / requests − 0.1 × effective switches / requests
```

Training costs vary across campaigns. The `switch_20` checkpoint uses a training switch cost of 2. Later sweeps change how actions are sampled at inference while keeping the scoring costs fixed.

### Data and baselines

The [data pipeline](experiments/pilot_bc.py) splits people by identifier into 60% for fitting four Gaussian Naive Bayes candidates, 20% for PPO training and 20% for evaluation. Each candidate uses a different subset of the fitting partition. The original paper's serialized models remain in [models/](models/).

- **Scenario C** tests controlled shifts between Bridgeport CC and Manson YI. Eight [stream patterns](experiments/scenarios.py) with three draws each give 24 evaluation streams.
- **Scenario B** replays the evaluation partition in file order and in acquisition-date order as a deterministic control.
- **Keep** always serves the initial model. **DMVW-Mem** tests every request and applies a replacement on the next request. The [ranking-based implementation](switching/baselines.py) uses 25% memory, a 100-request burn-in and 100 posterior draws.
- **Oracle** uses the entire future sequence to maximize net reward with charged switches and no tests. It provides an upper bound for this replay.

## Results

The table compares selected settings on scenario C. PPO uses three training seeds (42, 43 and 44) with five paired inference draws each. Each stream has equal weight. The comparison uses the same DMVW-Mem baseline throughout.

| Policy | Temperature | Switch penalty | Fairness | Requests tested | Switches / 1,000 | Net reward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DMVW-Mem | — | — | 67.76% | 100.00% | 0.47 | 0.66759 |
| [PPO, unmodified sampling](results/sixth/summary.json) | 1.0 | 0 | 67.64% | 32.01% | 4.22 | 0.67273 |
| [PPO, configuration B](results/eighth/summary.json) | 1.0 | 3.0 | 67.21% | 29.88% | 2.36 | 0.66890 |
| [PPO, configuration F](results/eighth/summary.json) | 0.9 | 1.5 | 67.37% | 28.74% | 2.78 | 0.67055 |

**None of the 11 settings in campaign 8 met all five targets on average.** Six met four targets and missed the limit of fewer than two switches per 1,000 requests. Lower switch rates came at the cost of slower adaptation. For example, configuration B reached the target model after a median of 186 requests, compared with 113 for unmodified sampling on the long regimes.

These are exploratory results. The same scenarios informed multiple design decisions. Repeated action draws quantify sampling variability within a checkpoint. Only three independent PPO training seeds were used. The simulated shifts and cost coefficients do not establish deployment performance.

## Explore the experiments

| Campaign | Research question | Results |
| --- | --- | --- |
| 1 | How does deterministic PPO compare with Keep, DMVW-Mem and Oracle? | [Pilot](results/comparison_42.json) |
| 2 | How do training duration, discount and test cost affect behavior? | [Individual runs](results/campaign/) |
| 3 | Can a higher training switch cost reduce substitutions? | [Switch cost sweep](results/campaign/switch_cost_summary.json) |
| 4 | When does PPO test and switch as both costs vary? | [Decision analysis](results/fourth/summary.json) |
| 5 | Do recent and historical test outcomes improve adaptation? | [Observation variants](results/fifth/summary.json) |
| 6 | How does sampling temperature affect monitoring? | [Temperature sweep](results/sixth/summary.json) |
| 7 | What happens when only effective switches are penalized? | [Selective penalties](results/seventh/summary.json) |
| 8 | Can a joint setting meet all five operating targets? | [Joint sweep](results/eighth/summary.json) |

The timeline shows the same abrupt change for three training seeds. The colored bar tracks the deployed candidate and each tick marks a test. The facility changes at request 4,000.

![Deployed models and individual tests around a change of facility](results/fourth/switch_20.svg)

## Original work and attribution

This fork builds on [Continuous Management of Machine Learning-Based Application Behavior](https://arxiv.org/abs/2311.12686) by Marco Anisetti, Claudio A. Ardagna, Nicola Bena, Ernesto Damiani and Paolo G. Panero. Please cite the original publication when using its artifacts.

The [paper directory](paper/) preserves the original bandit scripts, encoders, historical dependencies, [BibTeX entry](paper/README.md#Citation) and [acknowledgements](paper/README.md#Acknowledgements). The original work is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This fork reorganizes those files, updates paths and adds the Gymnasium environment, PPO experiments and analysis.
