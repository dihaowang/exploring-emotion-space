"""Reconstruct reference summaries and contrast extinguished with always-safe cues."""

import h5py
import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp


def stats(x):
    y = np.asarray(x, float)
    assert len(y) > 2 and np.isfinite(y).all()
    return [
        len(y),
        y.mean(),
        *np.quantile(
            np.random.default_rng(5665).choice(y, (5000, len(y))).mean(1),
            [0.025, 0.975],
        ),
        *ttest_1samp(y, 0),
    ]


def analyze(data):
    def roi_file(label, region):
        return next(data.glob(label + "_" + region + "_CE_*.mat"))

    verify = []
    results = []
    profiles = []
    for region in ["AMY", "HPC", "PFC", "OFC", "TMP"]:
        effects = []
        deviations = []
        with (
            h5py.File(roi_file("nRSM", region)) as f,
            h5py.File(roi_file("trlSTA", region)) as g,
            h5py.File(roi_file("trlCTX", region)) as h,
        ):
            r = f["nRDMs"][()]
            for i, (r0, r1) in enumerate(zip(*r, strict=True), 1):
                if f[r0].ndim == 1:
                    continue
                arr = f[r0][()]
                meta = f[r1][()].T
                n = len(meta)
                assert arr.shape == (51, n, n)
                assert np.allclose(arr, arr.transpose(0, 2, 1), equal_nan=True)

                def same(j, meta=meta):
                    return meta[:, j, None] == meta[None, :, j]

                samecue = same(4)
                samecontext = same(2)
                eye = np.eye(n, dtype=bool)

                def mean(mask, arr=arr):
                    counts = mask.sum(1)
                    return np.einsum("tij,ij->ti", arr, mask) / np.where(
                        counts > 0, counts, np.nan
                    )

                sta = mean(samecue & ~eye)
                ctx = mean(samecontext & ~eye) - mean(~samecontext)
                for k, src, label, y in [
                    ("itstaTRALL", g, "sta", sta),
                    ("ctxTRALL", h, "ctx", ctx),
                ]:
                    a, b = src[k][:, i - 1]
                    assert np.allclose(src[b][()].T, meta, equal_nan=True)
                    old = src[a][()]
                    assert np.array_equal(np.isnan(old), np.isnan(y))
                    deviations.append([label, n, np.nanmax(np.abs(old - y))])
                # Unrelated items only, exclude temporal neighbours. Compare switched vs safe.
                order = meta[:, 0]
                notclose = np.abs(order[:, None] - order[None, :]) > 3
                if i == 37 or min((meta[:, 5] == t).sum() for t in (1, 2, 3)) < 8:
                    continue
                adjctx = mean(samecontext & ~samecue & notclose) - mean(
                    ~samecontext & ~samecue & notclose
                )
                adjsta = mean(samecue & ~samecontext & notclose) - mean(
                    ~samecue & ~samecontext & notclose
                )
                diffs = []
                for _name, val in [
                    ("sta", sta),
                    ("ctx", ctx),
                    ("context_across_items", adjctx),
                    ("cue_across_contexts", adjsta),
                ]:
                    use = [(meta[:, 5] == t) & np.isfinite(val).all(0) for t in (2, 3)]
                    if min(map(sum, use)) < 5:
                        break
                    diff = val[:, use[0]].mean(1) - val[:, use[1]].mean(1)
                    diffs.append(diff)
                if len(diffs) == 4:
                    effects.append(diffs)
        for label in ("sta", "ctx"):
            vals = [x for x in deviations if x[0] == label]
            verify.append(
                [
                    region,
                    label,
                    len(vals),
                    sum(x[1] for x in vals),
                    max(x[2] for x in vals),
                ]
            )
        a = np.array(effects)

        for j, name in enumerate(
            ["sta", "ctx", "context_across_items", "cue_across_contexts"]
        ):
            y = a[:, j, :]
            v = y.mean(1)
            results.append([region, name, *stats(v)])
            # sign-flip maximum statistic over all 51 bins inside one ROI x metric
            sig = np.random.default_rng(6061).choice([-1.0, 1.0], size=(10000, len(v)))
            denom = np.sqrt((y * y).sum(0))
            peak = np.abs(y.sum(0) / denom).max()
            p = (1 + (np.abs(sig @ y / denom).max(1) >= peak - 1e-10).sum()) / 10001
            profiles.append([region, name, len(v), peak, p])
    for a in [results, profiles]:
        p = np.array([v[-1] for v in a])
        ix = p.argsort()
        corrected = np.minimum(
            1, np.maximum.accumulate(p[ix] * (len(p) - np.arange(len(p))))
        )
        for i, k in enumerate(ix):
            a[k].append(corrected[i])

    return dict(
        reconstruction=pd.DataFrame(
            verify, columns="region measure people trials max_error".split()
        ),
        rsa=pd.DataFrame(
            results, columns="region measure n difference lo hi t p holm".split()
        ),
        peaks=pd.DataFrame(
            profiles, columns="region measure n max_stat p_within holm".split()
        ),
    )
