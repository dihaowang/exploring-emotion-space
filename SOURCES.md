# Data and methods

Obtain the original files from the providers under their respective terms. The analysis reads each ZIP directly. Save the archives under the names below, renaming the downloads if needed.

## Warriner ratings

`warriner2013.zip` — [Warriner, Kuperman & Brysbaert (2013)](https://doi.org/10.3758/s13428-012-0314-x), *Norms of valence, arousal, and dominance for 13,915 English lemmas*. Use the first electronic supplement, containing `BRM-emot-submit.csv`. The analysis uses the reported means, standard deviations and counts for the full rating sample. For distance comparisons with NRC, subtract 5 from each mean and divide by 4.

## NRC VAD

`NRC-VAD-Lexicon-v2.1.zip` — [NRC Valence, Arousal, and Dominance Lexicon, version 2.1](https://saifmohammad.com/WebPages/nrc-vad.html), created by Dr. Saif M. Mohammad, National Research Council Canada (NRC). Copyright © 2011 National Research Council Canada. Select the March 2025 release. Only the combined unigram table is used.

NRC permits non-commercial research and educational use and prohibits redistribution. Refer readers to the official page. Consult the terms and ethics statement there before use. Cite the associated papers by Mohammad, [2018](https://aclanthology.org/P18-1017/) and [2025](https://arxiv.org/abs/2503.23547).

## Discrete emotion ratings

`L2_Discrete_Emotion_Norms_2026.zip` — [Si & Ni (2026)](https://doi.org/10.1017/S1366728926101837), *Discrete emotion norms for 1,122 English words: A database of categorical ratings by Chinese-English bilinguals*. Download the [OSF project](https://osf.io/f3kjv/) as a ZIP containing `L2_DiscreteEmotion_Norms_AllVars.csv`. The paper also identifies the data source.

The five outcomes are mean intensity ratings. The valence and arousal columns in this file match Warriner on all 1,122 words and are used only for alignment checks. The duplicate sadness columns are checked for equality. The three-way lexical intersection has 1,117 words, all with matched vectors.

## GloVe

`glove.2024.wikigiga.50d.zip` — [Stanford GloVe downloads](https://github.com/stanfordnlp/GloVe#download-pre-trained-word-vectors). Select 2024 Wikipedia + Gigaword 5, uncased, 50 dimensions. Stanford lists the pretrained vectors under the Public Domain Dedication and License. See [Pennington, Socher & Manning (2014)](https://aclanthology.org/D14-1162/) and [A New Pair of GloVes](https://arxiv.org/abs/2507.18103).

The lexical tables join by exact spelling. Lowercasing is applied only for the vector lookup after checking for collisions. Of 13,718 matched words, 13,713 have vectors. Cosine distances use the full vectors. No projected coordinates enter the regression.

## Design notes

- The VA map draws on [Russell (1980)](https://doi.org/10.1037/h0077714). The values are ratings of words. They cannot identify an individual's current state.
- The [UMAP](https://doi.org/10.21105/joss.00861) plot uses cosine distance, 30 neighbors, minimum distance 0.15 and seed 42. The first two principal components account for 15.52% of the variance of unit-length vectors.
- The distance comparison follows the logic of [representational similarity analysis](https://doi.org/10.3389/neuro.06.004.2008). Seeds 42–71 define the draws. Ranges across draws are descriptive.
- For prediction, seeds 42–51 each define five shuffled folds. Each score pools the held-out predictions of all five folds. Feature scaling and ridge fitting use training rows only. The mean predictor uses the training responses. All comparisons use the same split per seed and task.

## What was compared

**Nearest neighbors.** The reference pool for VA and VAD is the full 13,718-word intersection. Every query is removed from its own candidate set. Distances are Euclidean with equal coordinate weights. Ties are resolved alphabetically. The overlap is the intersection size divided by the list length, averaged over queries. The independent random-list expectation is k / 13,717. In a separate descriptive control, the two VA columns are fixed and D is permuted ten times per lexicon using seed 42. Matching the scale endpoints does not equate the distributions or the rating procedures.

**Distance rankings.** For each of 30 draws from the 13,713 words with vectors, 500 words are sampled without replacement. The 124,750 unique pairs are the same in all five spaces. Rating coordinates are multiplied by 10,000 and checked against the exact rating grid. Ranking squared distances in these units gives equal ranks to equal lengths without floating-point tie breaks. The GloVe calculation uses cosine distance. Spearman correlations use average ranks for ties. Draws overlap and pairs share words. The four examples are illustrations chosen during exploration.

**Ratings and vectors.** The first prediction task maps 50 GloVe features to each of six dimensional ratings. The second uses the selected English vocabulary in Si and Ni, with word-level means on a 1–5 scale. Respondents rated subsets, so 525 participants in the study does not imply 525 observations for each word. The outcome for a word is an average for each emotion, with equal weight given to each word.

**Models.** The fixed ridge penalty is 10. The main sequence uses Warriner V, VA, VAD and VAD with GloVe. GloVe alone and the training mean provide additional references. In follow-up checks, NRC supplies the VAD coordinates, or each lexicon’s three coordinates are expanded to nine terms with three squares and three pairwise products. The quadratic models use the fixed [−1, 1] scale before expansion. GloVe features enter additively. No model selection uses test results.

**Evaluation.** For each repetition, compute R² and mean absolute error from one held-out prediction per word. Report the average of ten paired differences, augmented model minus baseline. A positive change favors the augmented model for R² and a negative one favors it for absolute error. Repetitions share the same words. Their ranges are descriptive and give no confidence interval. Related word forms may enter different folds. Agreement across feature sources uses the same outcome data, so it cannot establish external validation. No individual-level prediction or physiological measurement is involved.

## Reuse

No project-wide open-source license is granted in this version. Third-party terms remain with each provider. The input archives, per-word tables and vector files are excluded.
