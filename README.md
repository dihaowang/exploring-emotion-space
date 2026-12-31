# Exploring emotion space

What can a word, a rating or a brain signal tell us about an emotional experience?

| Part | Start here |
| --- | --- |
| I · Affective language | [Five notebooks on word ratings and embeddings](#follow-the-analysis) |
| II · Beyond emotion labels | [Six notebooks on physiology, neural representations and individual dynamics](beyond-emotion-labels/README.md) |

For a short computational example, try [two different ways to produce the same average ERP](beyond-emotion-labels/notebooks/02_identical_erps.ipynb). Each part has its own environment and reproduction instructions.

## Part I · Affective language

*Anger* and *fear* are close on a map of valence and arousal. In the Warriner ratings, the two words differ by 0.43 points in pleasantness and 0.21 in activation on nine-point scales. The difference in dominance, or perceived control, is 1.82 points.

I wanted to know how much that third rating changes which words count as similar. I then asked whether patterns of language use help predict ratings of anger, disgust and other emotions once those three dimensions are known.

![Warriner word ratings in the valence and arousal plane](figures/01-map.png)

## Which words stay close?

I compared each word’s ten nearest neighbors before and after adding dominance (D) to valence and arousal (VA). Among 13,718 words shared by two lexicons, an average of **1.60 of the ten** remained in the Warriner list and **1.53** in the NRC list.

The broader picture changed less. In 30 samples of 500 words, the median correlation between the VA and VAD distance rankings was 0.929 for Warriner and 0.902 for NRC. If I were choosing stimuli for an experiment, I would check the actual words and the spread of their ratings before treating them as matched.

One example is *relief*. Its three nearest words by Warriner VAD are *forest*, *educational* and *hike*. In the same vocabulary, the closest GloVe vectors belong to *aid*, *assistance* and *emergency*. The second list suggests a different sense of *relief*. A single vector cannot tell us which meaning a reader had in mind.

## Predicting five emotion ratings

I used 1,117 English words for which Chinese–English bilinguals had rated happiness, anger, sadness, fear and disgust. Each word has five mean ratings. I held out words and compared ridge regressions on the same splits.

Adding dominance to VA gave the largest increase in held-out R² for fear (+0.0111). For disgust the change was close to zero (−0.0008). The next comparison adds 50 GloVe features to all three Warriner ratings.

![Changes in held-out R² and absolute error after adding word vectors](figures/06-predictions.png)

For anger, mean held-out R² rose from 0.6533 to 0.7029. Mean absolute error fell by 0.0178 points on a five-point scale. For happiness, R² rose slightly while absolute error increased by 0.0013 points. The two measures weight large errors differently.

I repeated the comparison with NRC ratings and with quadratic terms and interactions for each lexicon. Anger had the largest R² gain in all four comparisons. These are exploratory checks on the same words. The analysis assumes that human ratings are available for the test words. It cannot establish how a new group of readers would respond.

## Follow the analysis

| Notebook | Question |
| --- | --- |
| [1. Mapping emotion](notebooks/01_mapping_emotion.ipynb) | How closely do two lexicons rank the same words? |
| [2. Beyond the mean](notebooks/02_beyond_the_mean.ipynb) | How much can ratings vary at a fixed average? |
| [3. Neighborhoods](notebooks/03_neighborhoods.ipynb) | What happens when the list grows from 10 to 500 words? |
| [4. Words and distances](notebooks/04_words_and_distances.ipynb) | Which words are close in the original 50-dimensional space? |
| [5. Predicting affect](notebooks/05_predicting_affect.ipynb) | How much do the results depend on the features and the error measure? |

## Reproducing the results

The notebooks include saved summaries. For a fresh run, obtain the four archives listed in [Data and methods](SOURCES.md) and place them in `inputs/` or set `EMOTION_INPUTS` to their directory. Use an isolated Python 3.12 environment. The pinned versions were tested on macOS with Apple silicon.

```sh
python -m pip install -r requirements.txt
python run.py
```

[The pipeline](run.py) builds local tables in `results/`, redraws the seven figures and runs [numerical checks](src/checks.py). Compare `results/inputs.sha256` with [the reference hashes](archives.sha256). Repacking an archive can change its hash. To rerun the notebooks, open them in Jupyter with pandas and NumPy installed after the pipeline finishes. UMAP layouts can vary across platforms.

The data and pretrained vectors are obtained separately. Please keep the input archives and generated tables local. This project uses the [NRC VAD Lexicon](https://saifmohammad.com/WebPages/nrc-vad.html) by Dr. Saif M. Mohammad at the National Research Council Canada. See [sources and terms](SOURCES.md) for all credits.

OpenAI Codex assisted with coding, analysis checks, figures and drafting.
