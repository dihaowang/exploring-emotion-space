# Beyond emotion labels

When a person uses the same word on two different days, what else repeats? In one daily-life study, reports with matching labels were closer in valence and arousal. For cardiovascular changes, the estimated distance gap was 0.001, with a 95% bootstrap interval from −0.054 to 0.058. [Compare the estimates](results/labels.tsv). The next five notebooks ask how the choice of signal, baseline and observation schedule affects what we can infer.

[Part I · Affective language](../README.md#part-i-affective-language) explores distances between words. Here the unit of analysis changes to people, trials and simulated cohorts. The studies use separate samples.

[Project overview](../README.md) · [Data sources](docs/data_sources.md) · [Reproduce](#reproduce) · [Limitations](docs/limitations.md)

## Six analyses

| Notebook | Question | Evidence |
| --- | --- | --- |
| [01 · Same label, different experiences](notebooks/01_same_label_different_experiences.ipynb) | What repeats across days when the first emotion word matches? | 87 people with repeated words |
| [02 · Identical ERPs](notebooks/02_identical_erps.ipynb) | Can weaker responses and less frequent responses have the same average? | Synthetic trials and an optional interactive demonstration |
| [03 · Neural representations of threat](notebooks/03_neural_representations.ipynb) | Does a context contrast survive a change of cue? | Published intracranial similarity matrices from five regions |
| [04 · Does history matter?](notebooks/04_history_and_prediction.ipynb) | How much does a prediction depend on the baseline? | A workload task and a separate wearable study |
| [05 · Individual dynamics](notebooks/05_individual_dynamics.ipynb) | Does an estimated time scale generalize to another week and other questions? | 189 paired trajectories, 187 in the spread comparison |
| [06 · Model identifiability](notebooks/06_model_identifiability.ipynb) | Can more observations distinguish a stable preference from switching? | Exact enumeration and simulated cohorts |

## What repeats across weeks?

In STECCO, the median gap from the last report in the first measurement week to the first report in the second was 42.7 days. Across 189 participants, individual profiles from the first week scored lower on average than a pooled profile when predicting the second week on different questions. The mean log score difference was **−0.075** (95% bootstrap interval −0.122 to −0.033). Mixing each personal profile equally with the pooled profile yielded a smaller difference of −0.015 (−0.033 to 0.003). [Scoring rules](docs/methods.md) · [Sensitivity analyses](results/external.tsv) · [Identity permutation](results/identity.tsv)

An exploratory follow-up asked whether people with more variable ratings also tended to show greater variability in the second measurement week. Two participants had constant scores on at least one item pair, leaving 187 for the comparison. Across six assignments of nonoverlapping question pairs, the mean cross-week correlation was **0.484** for rating spread and **0.023** for estimated log half-life. The paired difference was 0.462 (95% bootstrap interval 0.327 to 0.604). [Estimates and intervals](results/contrasts.tsv)

![Cross-week correlations for rating spread and two estimates of log half-life](figures/time.png)

The half-life describes the decay of correlations between ratings. The records contain no defined event from which to measure recovery. Short records can make a stable time scale difficult to estimate.

## Reproduce

The notebooks have saved outputs and work from the [aggregate tables](results/). For the simulations and checks, start in this directory with Python 3.12 and a fresh environment.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python run.py
python src/plots.py
```

The commands above verify three simulation tables and redraw the six figures using saved tables. To run notebooks locally, install JupyterLab with `python -m pip install jupyterlab`, then launch `python -m jupyterlab` from this directory. Open each notebook in a fresh kernel so the two parts use their own `src` packages. The optional controls in Chapter 02 need a live widget-enabled kernel. GitHub displays the static example.

To repeat all empirical analyses, first obtain the [five public data releases](docs/data_sources.md) under their respective terms. Put the 53 files in a dedicated directory outside the repository, using the exact names in the [manifest](docs/inputs.json). The command below checks SHA-256 hashes before computing the results. It compares all 14 tables with the saved values. Use the optional `--write` flag with a new directory to save a separate copy.

```sh
python run.py --data /path/to/inputs
```

[Methods](docs/methods.md) · [Limits and provenance](docs/limitations.md) · [File manifest](docs/inputs.json)

Exploratory secondary analyses and simulations. OpenAI Codex assisted with analysis design, code, testing, figures and writing.
