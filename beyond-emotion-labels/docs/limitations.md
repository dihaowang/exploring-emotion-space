# Scope and limitations

These are exploratory secondary analyses. They were selected from a larger research project and have no public preregistration. The six chapters do not form a single experiment. The task and wearable cohorts are unrelated.

- **Repeated labels.** Prompts could depend on cardiac changes. The first word might be one of several. A confidence interval crossing zero leaves uncertainty about effect size. It does not establish equivalence.
- **ERP simulation.** The pulse shape and noise model are assumptions. Parameters recovered under known templates do not identify a physiological cause in a human recording.
- **Intracranial data.** Matching reference summaries checks numerical reductions of published derivatives. Electrode selection, artifact rejection and time-frequency estimation are upstream. The new contrasts have smaller, region-specific clinical samples. They do not test every claim in the source article.
- **Forecasts.** The equipment analysis followed earlier inspection of the task. Tank state can mediate behavior. Adding it changes the prediction problem. Wearable windows overlap, and few people meet both weekly thresholds. A shifted series can retain slow trends.
- **Time profiles.** Sampling schedules and eligibility were inspected before fixing the principal score. The numerical outcome comparison preceded the spread analysis. Paired respondents may differ from those who dropped out. The model assumes equal loadings, continuous measurements and stationary correlations within a period. Short, irregular records and correlated reporting errors can attenuate observed stability.
- **Identifiability.** The exact two-period tie concerns two specified models. Further periods help only with restrictions on competing histories and measurement error. Model recovery rates are conditional on the simulation settings.

## Reproducibility boundary

The public release contains no personal ratings, raw recordings or person-level features. It excludes the access-controlled REFED pilot. Tables can be inspected without downloading inputs. Numerical checks use relative tolerance 1e-6 and absolute tolerance 1e-8. Different numerical libraries may change borderline discrete simulation decisions. A hash match confirms file identity and cannot authenticate the original collection process.

The notebooks illustrate calculations with saved tables. The Python modules implement the full analyses. The live ERP cell is optional, with no widget state bundled. OpenAI Codex assisted in developing and checking the analyses, writing code and preparing the text. Automated checks cannot replace independent scientific review.
