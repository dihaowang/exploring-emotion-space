"""Public LifestylePASS. No person-level exports."""

from zipfile import ZipFile

import numpy as np
import pandas as pd

C = [
    "mean(ACC_magnitude)",
    "HR_Mean(ppg_beats)",
    "mean(tonic)",
    "peaks_per_minute(GSR)",
]


def read(path):
    z = ZipFile(path)
    ema = pd.read_csv(
        z.open(next(n for n in z.namelist() if n.endswith("EMA_day.csv")))
    )
    assert not ema.duplicated(["PIN", "datetime_rel"]).any()
    assert len(ema) == 2019 and ema.PIN.nunique() == 32
    ema["time"] = pd.to_timedelta(ema.datetime_rel).dt.total_seconds() / 60
    ema = ema.dropna(subset=["SAM arousal", "SAM pleasure"]).sort_values(
        ["PIN", "time"]
    )
    assert len(ema) == 1599
    sub = ema[ema.time.between(0, 14 * 1440, inclusive="left")]
    files = [n for n in z.namelist() if n.endswith("csv.gz")]
    assert len(files) == 32
    rows = []
    sens = dup = 0
    seen = set()
    for path in sorted(files):
        b = pd.read_csv(
            z.open(path),
            compression="gzip",
            usecols=["PIN", "datetime_rel", "Wake"] + C,
        )
        assert b.PIN.nunique() == 1
        pid = b.PIN.iloc[0]
        assert pid not in seen
        seen.add(pid)
        b["t"] = pd.to_timedelta(b.datetime_rel).dt.total_seconds() / 60
        sens += len(b)
        duplicate = b.duplicated("t", keep=False)
        dup += duplicate.sum()
        b = b[~duplicate & b.Wake.eq(1)].dropna().sort_values("t")
        t = b.t.values
        vals = b[C].values
        assert np.isfinite(vals).all()
        for u, ar, val in sub.loc[
            sub.PIN == pid, ["time", "SAM arousal", "SAM pleasure"]
        ].values:
            row = [pid, u, ar, val]
            for lag in [6, 16]:
                lo, hi = np.searchsorted(t, [u - lag - 5, u - lag], side="right")
                if hi - lo >= 3:
                    assert t[hi - 1] <= u - lag and t[lo] > u - lag - 5
                    row.extend(vals[lo:hi].mean(0))
                else:
                    row.extend([np.nan] * 4)
            rows.append(row)
    assert set(ema.PIN) <= seen and len(rows) == len(sub)
    d = pd.DataFrame(
        rows,
        columns=["id", "t", "arousal", "pleasure"]
        + ["near" + str(i) for i in range(4)]
        + ["far" + str(i) for i in range(4)],
    )
    d["week"] = (d.t >= 7 * 1440).astype(int)
    return d, dict(
        sensor_rows=sens,
        duplicates=dup,
        ema_all=2019,
        both_reports=len(ema),
        days0_13=len(sub),
    )


def person(g, key, feature, control):
    u = g[["t", "week", key] + [feature + str(i) for i in range(4)]].values
    past = u[:, 1] == 0
    phase = u[:, 0:1] * 2 * np.pi / 1440
    x = np.column_stack([np.sin(phase), np.cos(phase), u[:, 0] / 1440, u[:, 3:]])
    center = x[past].mean(0)
    scale = x[past].std(0)
    x = np.clip((x - center) / np.where(scale > 1e-8, scale, 1), -4, 4)
    if control:
        for i in [past, ~past]:
            x[i, 4:] = np.roll(x[i, 4:], 1, axis=0)
    y = u[:, 2] - u[past, 2].mean()
    return [np.c_[x[w], y[w]].T @ np.c_[x[w], y[w]] / sum(w) for w in [past, ~past]]


def risk(mat, w, cols):
    n = len(mat)
    z = (w @ mat[:, 0].reshape(n, -1) / n).reshape(-1, 8, 8)
    coef = np.linalg.solve(z[:, :cols, :cols] + 0.1 * np.eye(cols), z[:, :cols, -1:])
    c = np.zeros((len(w), 8))
    c[:, :cols] = coef[:, :, 0]
    c[:, -1] = -1
    test = (w @ mat[:, 1].reshape(n, -1) / n).reshape(-1, 8, 8)
    return np.einsum("bi,bij,bj->b", c, test, c)


def wearable(path):
    d, a = read(path)
    flows = []
    rows = []
    for group in ["near", "far", "both"]:
        use = ["near", "far"] if group == "both" else [group]
        x = d.dropna(subset=[s + str(i) for s in use for i in range(4)])
        sizes = x.groupby(["id", "week"]).size().unstack(fill_value=0)
        ids = sizes[(sizes[0] >= 6) & (sizes[1] >= 4)].index
        u = x[x.id.isin(ids)]
        flows.append(
            dict(
                **a,
                window=group,
                aligned=len(x),
                both_weeks=((sizes > 0).all(axis=1)).sum(),
                n=len(ids),
                past=(u.week == 0).sum(),
                future=(u.week == 1).sum(),
            )
        )
        if len(ids) < 10:
            continue
        n = len(ids)
        w = np.vstack(
            [
                np.ones(n),
                np.random.default_rng(9021).multinomial(n, np.ones(n) / n, size=4000),
            ]
        )
        for k in ["arousal", "pleasure"]:
            risks = {}
            for s in use:
                mat = np.array([person(g, k, s, False) for _, g in u.groupby("id")])
                risks[s] = risk(mat, w, 7)
                if group == "both":
                    continue
                risks["base"] = risk(mat, w, 4)
                ctl = np.array([person(g, k, s, True) for _, g in u.groupby("id")])
                risks["shift"] = risk(ctl, w, 7)
                risks["hr"] = risk(mat, w, 5)
                e = mat[:, :, [0, 1, 2, 3, 5, 6, 4, 7], :][
                    :, :, :, [0, 1, 2, 3, 5, 6, 4, 7]
                ]
                risks["sc"] = risk(e, w, 6)
            pairs = (
                [("near", "far")]
                if group == "both"
                else [(s, "base"), (s, "shift"), ("hr", "base"), ("sc", "base")]
            )
            for new, base in pairs:
                gain = 1 - risks[new] / risks[base]
                lo, hi = np.quantile(gain[1:], [0.025, 0.975])
                rows.append(
                    dict(
                        window=group,
                        outcome=k,
                        n=n,
                        model=new,
                        base=base,
                        mse=risks[new][0],
                        ref_mse=risks[base][0],
                        gain=gain[0],
                        lo=lo,
                        hi=hi,
                    )
                )
    return pd.DataFrame(flows), pd.DataFrame(rows)
