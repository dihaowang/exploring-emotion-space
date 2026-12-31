"""Cross-day distance between first-word centroids, with equal day weights."""

import numpy as np
import pandas as pd

p = ["RSA", "IBI", "PEP", "LVET", "SV", "CO"]
idc, day = "SubjectId", "Sampling Day"


def weights(g, minimum, days):
    label = g.w.to_numpy()
    late = g.late.to_numpy()
    dates = g[day].to_numpy()
    groups = []
    for word in np.unique(label):
        ix = np.flatnonzero(label == word)
        a, b = ix[~late[ix]], ix[late[ix]]
        if min(len(a), len(b)) < minimum:
            continue
        group = []
        for idx in (a, b):
            unique, inv, counts = np.unique(
                dates[idx], return_inverse=True, return_counts=True
            )
            if len(unique) < days:
                break
            row = np.zeros(len(g))
            row[idx] = 1 / (len(unique) * counts[inv])
            group.append(row)
        if len(group) == 2:
            groups.append(group)
    if len(groups) < 2:
        return None
    A, B = np.array(groups).transpose(1, 0, 2)
    assert np.allclose(A.sum(1), 1) and np.allclose(B.sum(1), 1)
    assert not A[:, late].any() and not B[:, ~late].any()
    return A, B


def scale(g, cols, mode):
    x = g[cols].to_numpy(float)
    train = x[~g.late.to_numpy()]
    if mode == "standard":
        return (x - train.mean(0)) / train.std(0, ddof=1)
    if mode == "rank":
        return np.column_stack(
            [
                np.searchsorted(np.sort(t), u) / len(t)
                for t, u in zip(train.T, x.T, strict=False)
            ]
        ) * np.sqrt(12)
    lo, med, hi = np.quantile(train, [0.25, 0.5, 0.75], axis=0)
    assert (hi > lo).all()
    return np.clip((x - med) * 1.349 / (hi - lo), -3, 3)


def summarize(label, r):
    x = r.gap.to_numpy()
    rng = np.random.default_rng(303 if label == "Ratings" else 302)
    boot = rng.choice(x, size=(10000, len(x))).mean(axis=1)
    return [
        label,
        len(r),
        r.words.sum(),
        r.reports.sum(),
        r.same.mean(),
        r.other.mean(),
        x.mean(),
        np.median(x),
        *np.quantile(boot, [0.025, 0.975]),
        (x > 0).sum(),
    ]


def analyze(path):
    raw = pd.read_csv(path)
    d = raw[raw.Cohort.notna()].copy()
    d = d[~d.duplicated([idc, day, "EventNo."], False)].copy()
    d["w"] = d.EmotionWord1.str.strip().str.lower().replace("", np.nan)
    d = d.dropna(subset=["w"]).reset_index(drop=True)
    d["late"] = d[day] > 7
    va = ["Valence", "Arousal"]
    d[p + va] = d[p + va].astype(float)
    assert len(d) == 10725 and np.isfinite(d[p + va]).all().all()
    results = []
    for label, cols, mode in [
        ("Cardiovascular", p, "robust"),
        ("Ratings", va, "standard"),
        ("Body standard", p, "standard"),
        ("Body rank", p, "rank"),
    ]:
        rows = []
        for _, g in d.groupby(idc):
            w = weights(g, 3, 2)
            if w is None:
                continue
            A, B = w
            x = scale(g, cols, mode)
            a, b = A @ x, B @ x
            dist = ((a[:, None] - b[None]) ** 2).mean(-1)
            same = dist.diagonal().mean()
            other = dist[~np.eye(len(a), dtype=bool)].mean()
            rows.append(
                dict(
                    words=len(a),
                    reports=((A + B).sum(0) > 0).sum(),
                    same=same,
                    other=other,
                    gap=other - same,
                )
            )
        results.append(summarize(label, pd.DataFrame(rows)))
    return pd.DataFrame(
        results,
        columns="measure n person_words events same different gap median lo hi positive".split(),
    )
