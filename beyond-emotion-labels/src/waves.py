"""Finite sequences, unknown membership. Exact pair equivalence, model recovery with errors."""

from itertools import product

import numpy as np
import pandas as pd


def sequences(k):
    return np.array(list(product([0, 1], repeat=k)))


def mass(k, p, markov=False):
    a = sequences(k)
    if markov:
        q = 2 * p * (1 - p)
        flips = (np.diff(a, axis=1) != 0).sum(axis=1)
        return 0.5 * q**flips * (1 - q) ** (k - 1 - flips)
    n = a.sum(axis=1)
    return (p**n * (1 - p) ** (k - n) + p ** (k - n) * (1 - p) ** n) / 2


def history(k, p):
    y = sequences(k)
    n = np.cumsum(y, axis=1) - y
    w = p**n * (1 - p) ** (np.arange(k) - n)
    v = (1 - p) ** n * p ** (np.arange(k) - n)
    prob = (w * p + v * (1 - p)) / (w + v)
    return np.where(y, prob, 1 - prob).prod(axis=1)


def emission(k, accuracy):
    s = sequences(k)
    d = np.sum(s[:, None, :] != s[None, :, :], axis=-1)
    return accuracy ** (k - d) * (1 - accuracy) ** d


def experiment():
    rng = np.random.default_rng(4119)
    rows = []
    for k in [2, 3, 4, 6, 8]:
        p = 0.15
        actual = np.stack([mass(k, p), mass(k, p, True)])
        np.testing.assert_allclose(actual[0], history(k, p), atol=1e-14)
        if k == 2:
            np.testing.assert_allclose(actual[0], actual[1], atol=1e-14)
        for rate in [1.0, 0.9, 0.75, 0.6]:
            matrix = emission(k, rate)
            a, b = actual @ matrix
            np.testing.assert_allclose([a.sum(), b.sum()], [1, 1])
            tv = np.abs(a - b).sum() / 2
            # Fit one common separation parameter in each candidate by cohort likelihood.
            bank = np.array(
                [
                    [mass(k, r, m) for r in np.arange(0.05, 0.501, 0.025)]
                    for m in [False, True]
                ]
            )
            probs = bank @ matrix
            for n in [40, 189]:
                reps = 2000
                wins = []
                for i, w in enumerate([a, b]):
                    counts = rng.multinomial(n, w, size=reps)
                    fit = (counts @ np.log(probs).transpose(0, 2, 1)).max(-1)
                    margin = fit[i] - fit[1 - i]
                    wins.append(
                        np.mean((margin > 1e-8) + 0.5 * (np.abs(margin) <= 1e-8))
                    )
                rows.append(
                    dict(
                        waves=k,
                        n=n,
                        accuracy=rate,
                        reps_each=reps,
                        TV=tv,
                        single_optimum=(1 + tv) / 2,
                        mixture_recovery=wins[0],
                        switch_recovery=wins[1],
                        balanced=np.mean(wins),
                        history_gap=np.max(abs(actual[0] - history(k, p))),
                    )
                )
    return pd.DataFrame(rows)
