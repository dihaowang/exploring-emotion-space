# Beyond emotion labels

When a person uses the same word on two different days, what else repeats? In one daily-life study, reports with matching labels were closer in valence and arousal. The cardiovascular comparison was much less precise. The next five notebooks ask how the choice of signal, baseline and observation schedule affects what we can infer.

[Part I · Affective language](../README.md) explores distances between words. Here the unit of analysis changes to people, trials and simulated cohorts. Each empirical chapter uses a separate study design.

## Six analyses

| Notebook | Question | Evidence |
| --- | --- | --- |
| [01 · Same label, different experiences](notebooks/01_same_label_different_experiences.ipynb) | What repeats across days when the first emotion word matches? | 87 people with repeated words |
| [02 · Identical ERPs](notebooks/02_identical_erps.ipynb) | Can weaker responses and less frequent responses have the same average? | Synthetic trials and an optional interactive demonstration |
| [03 · Neural representations of threat](notebooks/03_neural_representations.ipynb) | Does a context contrast survive a change of cue? | Intracranial similarity matrices from five regions |
| [04 · Does history matter?](notebooks/04_history_and_prediction.ipynb) | How much does a prediction depend on the baseline? | A workload task and a separate wearable study |
| [05 · Individual dynamics](notebooks/05_individual_dynamics.ipynb) | Does an estimated time scale generalize to another week and other questions? | 189 paired trajectories, 187 in the spread comparison |
| [06 · Model identifiability](notebooks/06_model_identifiability.ipynb) | Can more observations distinguish a stable preference from switching? | Exact enumeration and simulated cohorts |

## A result worth checking

Across two measurement weeks, the observed correlation for rating spread was 0.484. For an estimated time scale it was 0.023. Both calculations used disjoint questions across weeks. Short records can make a stable time scale difficult to estimate. The contrast is exploratory.

![Cross-week correlations for rating spread and two estimates of log half-life](figures/time.png)

The planned comparison within this exploratory reanalysis asked whether a person's first-week time profile predicted their standardized second-week trajectory better than a pooled distribution. The mean log score difference was −0.075 (95% bootstrap interval −0.122 to −0.033). Randomly reassigning personal histories made little difference. [See the scoring rules and assumptions](docs/methods.md).

## Reproduce

The notebooks have saved outputs and work from the [aggregate tables](results/). For the simulations and checks, start in this directory with Python 3.12 and a fresh environment.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python run.py
python src/plots.py
```

Open the notebooks in Jupyter with the same environment selected. The optional controls in Chapter 02 need a live widget-enabled kernel. GitHub displays the static example.

To repeat all empirical analyses, first obtain the [five public data releases](docs/data_sources.md) under their respective terms. Put the 53 files in one dedicated directory outside the repository. The command below checks SHA-256 hashes before computing the results. It compares all 14 tables with the saved values. Use the optional `--write` flag with a new directory to save a separate copy.

```sh
python run.py --data /path/to/inputs
```

[Methods](docs/methods.md) · [Limits and provenance](docs/limitations.md) · [File manifest](docs/inputs.json)

Exploratory secondary analyses and simulations. OpenAI Codex assisted with analysis design, code, testing, figures and writing.
