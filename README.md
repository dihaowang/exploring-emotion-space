# Exploring emotion space

*Anger* and *fear* sit close together on a map of pleasantness and activation. Does that make them interchangeable as experimental stimuli? And when someone uses the same word on two different days, how much of their experience repeats?

| Explore | Question | Start with |
| --- | --- | --- |
| [Part I · Affective language](#part-i-affective-language) | What makes two words similar? | [Word neighborhoods](notebooks/03_neighborhoods.ipynb) |
| [Part II · Beyond emotion labels](#part-ii-beyond-emotion-labels) | What can we infer from ratings, physiology and brain signals? | [ERP simulation](beyond-emotion-labels/notebooks/02_identical_erps.ipynb) · [Individual dynamics](beyond-emotion-labels/notebooks/05_individual_dynamics.ipynb) |

All 11 notebooks include saved outputs. [Data sources](#data-sources) · [Reproduction instructions](#reproducing-the-results) · [Limitations](#limitations)

## Part I. Affective language

In the Warriner word ratings, *anger* and *fear* differ by 0.43 points in valence and 0.21 in arousal on nine-point scales. The difference in **dominance**, or perceived control, is 1.82 points. Adding that third dimension changes which words count as close neighbors.

![Valence and arousal ratings for 13,915 English words, with linear and quadratic fits](figures/01-map.png)

Across 13,718 words shared by two lexicons, I compared each word’s ten nearest neighbors before and after adding dominance. On average, only **1.60 of the original ten** remained in the Warriner list and **1.53** in the NRC list. For stimulus selection, it is worth checking the actual matches even when the overall maps look similar.

### Follow the analysis

| Notebook | Question |
| --- | --- |
| [01 · Mapping emotion](notebooks/01_mapping_emotion.ipynb) | How closely do two lexicons rank the same words? |
| [02 · Beyond the mean](notebooks/02_beyond_the_mean.ipynb) | How much can individual ratings vary at a fixed average? |
| [03 · Neighborhoods](notebooks/03_neighborhoods.ipynb) | What changes as the list grows from 10 to 500 neighbors? |
| [04 · Words and distances](notebooks/04_words_and_distances.ipynb) | Which words are close in the original 50-dimensional embedding? |
| [05 · Predicting affect](notebooks/05_predicting_affect.ipynb) | How much do word vectors add to human ratings on held-out words? |

<details>
<summary><strong>Which words stay close?</strong> Distance rankings and the meaning of <em>relief</em></summary>

<a name="which-words-stay-close"></a>

In 30 samples of 500 words, the median Spearman correlation between the distance rankings with and without dominance was 0.929 for Warriner and 0.902 for NRC. The overall ordering changed less than the nearest neighbors did.

The three nearest words to *relief* in Warriner valence, arousal and dominance (VAD) space are *forest*, *educational* and *hike*. In the same vocabulary, the closest GloVe vectors belong to *aid*, *assistance* and *emergency*. The second list suggests a different sense of *relief*. A single vector cannot tell us which meaning a reader had in mind.

</details>

<details>
<summary><strong>Predicting five emotion ratings</strong> · What word vectors add for anger and happiness</summary>

<a name="predicting-five-emotion-ratings"></a>

Chinese–English bilinguals rated English words for happiness, anger, sadness, fear and disgust. I compared ridge regressions on identical splits of 1,117 words, using the five mean ratings for each word as separate outcomes.

Adding dominance to valence and arousal gave the largest increase in held-out R² for fear (+0.0111). For disgust the change was close to zero (−0.0008). The next comparison added 50 GloVe features to all three Warriner ratings.

![Changes in held-out R² and absolute error after adding word vectors](figures/06-predictions.png)

For anger, mean held-out R² rose from 0.6533 to 0.7029. Mean absolute error fell by 0.0178 points on a five-point scale. For happiness, R² rose slightly while absolute error increased by 0.0013 points. The two measures weight large errors differently.

I repeated the comparison with NRC ratings and with quadratic terms and interactions for each lexicon. Anger had the largest R² gain in all four comparisons. These exploratory checks reuse the same words. The models require human dimensional ratings for test words.

</details>

## Part II. Beyond emotion labels

The unit of analysis changes from a word averaged over readers to repeated observations within a person. Among **87 people** who met the repeated-word criteria, reports with the same first emotion word were closer in valence and arousal across days. For six cardiovascular measures, the estimated difference was close to zero and the interval allowed effects in either direction. [See the paired comparisons](beyond-emotion-labels/results/labels.tsv).

| Notebook | Evidence and question |
| --- | --- |
| [01 · Same label, different experiences](beyond-emotion-labels/notebooks/01_same_label_different_experiences.ipynb) | **Daily reports.** What repeats across days when the first emotion word matches? |
| [02 · Identical ERPs](beyond-emotion-labels/notebooks/02_identical_erps.ipynb) | **Simulation.** Can a smaller response and a less frequent response have the same average? |
| [03 · Neural representations of threat](beyond-emotion-labels/notebooks/03_neural_representations.ipynb) | **Intracranial similarity matrices.** Does a context contrast survive a change of cue? |
| [04 · Does history matter?](beyond-emotion-labels/notebooks/04_history_and_prediction.ipynb) | **Task logs and a separate wearable study.** How much does prediction depend on the baseline? |
| [05 · Individual dynamics](beyond-emotion-labels/notebooks/05_individual_dynamics.ipynb) | **Repeated ratings.** Which individual differences persist across weeks and questions? |
| [06 · Model identifiability](beyond-emotion-labels/notebooks/06_model_identifiability.ipynb) | **Exact probabilities and simulation.** When can we distinguish stable preferences from switching? |

### Can two response patterns produce the same average ERP?

A common way to estimate an event-related potential (ERP) is to average responses across trials. In this simulation, a pulse of amplitude 3 on every trial and a pulse of amplitude 5 on 60% of trials give the **same expected waveform** when timing and shape are fixed. Varying the timing or adding an overlapping component can match the expected voltage at 300 ms while changing the rest of the curve.

![Four simulated event-related potentials. Attenuation and probability have nearly overlapping means, while jitter and overlap change the shape.](beyond-emotion-labels/figures/erp.png)

[Try the simulation](beyond-emotion-labels/notebooks/02_identical_erps.ipynb) in a live Jupyter kernel to vary response amplitude, probability and timing. GitHub displays the saved figure.

### What carries over to another week?

The two STECCO measurement weeks were separated by about six weeks. I used the first week to estimate how quickly each person’s ratings became less correlated over time. A pooled profile predicted the pattern of ratings on different questions in the second measurement week better on average than personal profiles did. Across 189 participants, the mean log score difference was **−0.075** (95% bootstrap interval −0.122 to −0.033). [Prediction and sensitivity checks](beyond-emotion-labels/results/external.tsv)

An exploratory follow-up compared 187 people with variation in all item pairs. Across six ways of assigning different question pairs to the two weeks, the cross-week correlation averaged **0.484** for rating spread and **0.023** for the estimated log half-life, a measure of how quickly correlations decay. The paired difference was 0.462 (95% bootstrap interval 0.327 to 0.604). Short records can make a stable time scale hard to estimate. [Paired estimates](beyond-emotion-labels/results/contrasts.tsv)

![Cross-week correlations for rating spread and two estimates of log half-life, with participant bootstrap intervals](beyond-emotion-labels/figures/time.png)

[Part II guide](beyond-emotion-labels/README.md) · [Methods](beyond-emotion-labels/docs/methods.md) · [All 14 result tables](beyond-emotion-labels/results/) · [Code](beyond-emotion-labels/src/)

## Data sources

| Part | Inputs | Access and provenance |
| --- | --- | --- |
| I | Warriner norms, NRC VAD, Si and Ni’s bilingual ratings, Stanford GloVe | [Four archives and terms](SOURCES.md) · [Reference hashes](archives.sha256) |
| II | Deming et al., Pacheco-Estefan et al., MATB-II, LifestylePASS and STECCO | [Five studies and terms](beyond-emotion-labels/docs/data_sources.md) · [53-file manifest](beyond-emotion-labels/docs/inputs.json) |

The [NRC VAD Lexicon](https://saifmohammad.com/WebPages/nrc-vad.html) was created by Dr. Saif M. Mohammad at the National Research Council Canada. Obtain data and pretrained vectors from their providers. Keep source files and individual records local.

## Reproducing the results

Use Python 3.12. Start each block in a fresh terminal at the repository root. The two parts have separate environments and different scripts named `run.py`. The examples use macOS or Linux shell commands.

### Part I · Rebuild from four archives

Place the four archives in `inputs/` or set `EMOTION_INPUTS` to their directory.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py
diff -w archives.sha256 results/inputs.sha256
```

The [pipeline](run.py) builds local tables in `results/`, redraws seven figures and runs [numerical checks](src/checks.py). Run it before executing the five notebooks. The pinned versions were tested on macOS with Apple silicon. UMAP layouts can vary across platforms. Repacking an archive can change its hash.

### Part II · Run without participant files

```sh
cd beyond-emotion-labels
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python run.py
python src/plots.py
```

This checks the two simulations and redraws six figures from the saved tables. To recompute all 14 tables, stay in the same directory and run `python run.py --data /path/to/inputs` with the [53 original files](beyond-emotion-labels/docs/data_sources.md) in a dedicated directory outside the repository.

For interactive use, run `python -m pip install jupyterlab` and `python -m jupyterlab` in the relevant environment. Open a notebook from that part’s `notebooks/` directory in a fresh kernel.

## Limitations

The word models predict group averages for held-out words. The daily-life studies use separate cohorts. Chapter II.03 starts from published intracranial similarity matrices, so the checks cover the supplied derivatives and downstream analyses. Chapters II.02 and II.06 use simulations. None of these analyses validates a system for identifying an individual’s emotion from a brain signal.

[Part I design and evaluation](SOURCES.md#design-notes) · [Part II assumptions and limitations](beyond-emotion-labels/docs/limitations.md) · [Back to overview](#exploring-emotion-space)

OpenAI Codex assisted with analysis design, code, testing, figures and writing.
