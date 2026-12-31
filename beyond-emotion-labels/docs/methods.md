# Methods and checks

## 01 · Repeated labels

Of 10,760 rows, five lacked cohort information. Dropping every member of conflicting subject-day-event keys and four missing first words left 10,725 reports. First words were lowercased and trimmed. Each person needed two or more words with at least three reports across two or more days in each period (days 1–7 and later). This leaves 283 person-word combinations and 5,854 events.

For each person, center cardiovascular changes (RSA, IBI, PEP, LVET, SV, CO) on the early median, divide by the early interquartile range divided by 1.349 and clip at ±3. Here RSA means respiratory sinus arrhythmia. Rating standardization uses the early mean and sample SD. Weight dates equally within each word and period. In the early-by-late matrix of mean squared distances per dimension, subtract the mean diagonal from the mean off-diagonal. Give each person equal weight. Intervals use 10,000 participant bootstrap draws. Compare body scaling choices in [labels.tsv](../results/labels.tsv).

## 02 · Event-related potentials

An active trial has a Gaussian pulse centered near 300 ms with width 40 ms. A response of amplitude 3 on every trial has the same expectation as amplitude 5 on 60% of trials. Latency jitter with SD 160/3 ms also gives 3 at 300 ms but broadens the curve. A negative pulse centered at 340 ms provides a fourth way to match this ordinate. Each cell has 6,000 trials. The saved curves use noise SD 3. Detection uses the maximum projection on templates orthogonalized against the overlapping pulse, thresholded at three noise SDs. The template grid omits near-collinear templates. The search makes this a descriptive threshold.

## 03 · Representational similarity

Each matrix has 51 time bins. For each trial reconstruct average same-cue similarity excluding self and the difference between same-context (excluding self) and other-context means. Compare against both supplied references, including the missing-value pattern. These checks precede any exclusions for the new contrasts.

The extension excludes slot 37 following the source analysis convention and requires eight trials per cue class. For each of four metrics, compare extinguished (code 2) with always-safe (code 3) cues. Require five complete trials per compared class for all metrics. The additional context contrast holds cue identity different, the additional cue contrast holds context different. Both omit pairs within three trial positions. Coverage varies by region. For mean differences use participant-level two-sided t tests and nominal percentile intervals from 5,000 resamples. For time profiles compare the maximum absolute sum divided by the root sum of squares against 10,000 participant sign flips, preserving all bins within person. This assumes sign symmetry. Apply Holm correction separately to the 20 means and 20 peak tests.

## 04 · Two prediction tasks

**Resource management.** Retain 33 task logs after excluding p02 (multiple wrist tags) and p16 (duration discrepancy) in the earlier timing audit. The outcome is mean absolute deviation of the two main tanks over seconds 1090–1430. Inputs stop at 1060 seconds. A leave-one-person-out ridge model uses earlier work error, challenge mean and peak, and terminal recovery error. Add the early minus late difference and middle minus endpoint average. Repeat after adding four tank levels and then their 30-second changes. Fit scales inside each training fold. The main penalty is 10. The table also varies the penalty and skips the first 60 or 120 seconds of the target period. Resampling paired absolute errors 10,000 times conditions on the fitted predictions.

**Wearables.** Require at least three usable waking windows with timestamps 6 to less than 11 minutes before a report. A second analysis uses 16 to less than 21 minutes. Require six reports in week one and four in week two. Of 32 people, 23 qualify for the nearer window, with 446 training and 445 evaluation records. Center each outcome and standardize predictors using that person's first week. Compare a shared ridge model (penalty 0.1) using daily sine and cosine, day trend and acceleration with one adding heart rate, tonic skin conductance and peak rate. Each person has equal weight. Report one minus the ratio of test mean squared errors. Refit over 4,000 participant bootstrap draws. The circular shift control is descriptive and wraps within each week.

## 05 · Cross-week prediction

Select complete ratings of happy, cheerful, balanced and relaxed. Of 322 IDs, 267 meet the first-week rule and 189 meet it twice (ten observations across at least two days per week). For each pair, the shared Gaussian process correlation is 2 raised to the power −elapsed hours / half-life. The grid has 11 half-lives from 2⁻²·⁵ to 2²·⁵ hours, ten error fractions from .05 to .95 and either independent residuals or item-specific residual half-lives of one or four hours. Use equal grid weights. Helmert contrasts remove item means and a scale-free likelihood removes overall amplitude. The unit test compares 330 settings with direct dense covariance calculations.

Normalize the first-week likelihood over shared half-lives after summing over nuisance parameters. Take its dot product with the second-week likelihood from the complementary pair. Divide by the analogous dot product using the mean first-week profile, including the target person. Normalizing the second likelihood cancels in this ratio. Average natural log ratios across six directions and then people. Recompute the pool in 5,000 bootstrap draws. The weighted sensitivity uses fixed inverse retention weights capped at five. The diagnostic compares correctly paired scores with the off-diagonal mean and uses 9,999 random identity permutations for a one-sided test.

The follow-up compares across-person correlations of sample SDs of pair means with correlations of posterior mean log₂ half-lives. Two people had constant averages in at least one pair. Reuse 5,000 participant draws across directions and metrics. The difference interval is paired. These estimates concern rating trajectories rather than recovery following a known event.

## 06 · Model recovery

Enumerate binary sequences of length 2, 3, 4, 6 or 8. Mix independent Bernoulli draws with person-specific probabilities p and 1−p in equal proportions, or start a symmetric chain in equilibrium with switching probability 2p(1−p). Generate from p = .15. Apply independent label errors with known accuracy. Fit p on a .05 to .50 grid in .025 increments in each model. Average selection accuracy across both generators with half credit for likelihood ties. Each cell uses 2,000 cohorts per generator. An unrestricted history rule updates the mixture weights by Bayes' rule. Its agreement with the mixture follows from the chain rule.
