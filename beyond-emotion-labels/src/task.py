"""Post hoc equipment-state sensitivity. Only the task log enters the design."""

import numpy as np
import pandas as pd


def design(data):
    rows = []
    for f in sorted(data.glob("p??resman.csv")):
        if f.name[:3] in ("p16", "p02"):
            continue
        d = pd.read_csv(f)
        minute, second = (
            d.ELAPSED_TIME.str.split(":", expand=True).astype(float).values.T
        )
        t = np.rint(minute * 60 + second)
        np.testing.assert_array_equal(t, 10 * np.arange(1, len(t) + 1))
        state = d[["DIFF_A", "DIFF_B", "TANK_C", "TANK_D"]].to_numpy(float)
        err = abs(state[:, :2]).mean(1)

        def at(s, state=state, t=t):
            return state[np.flatnonzero(t == s).item()]

        def avg(a, b, t=t, err=err):
            return err[(t >= a) & (t < b)].mean()

        start, middle, end = avg(730, 790), avg(870, 930), avg(1000, 1070)
        r = dict(
            err_work=avg(20, 350),
            err_s1=avg(380, 710),
            err_peak=err[(t >= 380) & (t < 710)].max(),
            err_end=end,
            err_drop=start - end,
            err_bend=middle - (start + end) / 2,
        )
        # Last eligible sample and signed 30 s change, all before the original cutoff.
        for key, values in [("last", at(1060)), ("change", at(1060) - at(1030))]:
            r.update({key + k: x for k, x in zip("ABCD", values, strict=False)})
        for delay in [0, 60, 120]:
            use = (t > 1080 + delay) & (t < 1440)
            if use.sum() != 35 - delay // 10:
                raise ValueError("Incomplete target window")
            r[str(delay)] = err[use].mean()
        rows.append(r)

    return pd.DataFrame(rows)


def errors(x, y, penalty):
    out = []
    for i in range(len(y)):
        train = np.arange(len(y)) != i
        z = (x - x[train].mean(0)) / np.maximum(x[train].std(0), 1e-8)
        a = z[train]
        m = y[train].mean()
        coef = np.linalg.solve(
            a.T @ a + penalty * np.eye(x.shape[1]), a.T @ (y[train] - m)
        )
        out.append(abs(y[i] - m - z[i] @ coef))
    return np.asarray(out)


def run(data):
    d = design(data)
    if len(d) != 33:
        raise ValueError("Unexpected sample")
    base = ["err_work", "err_s1", "err_peak", "err_end"]
    last = ["last" + k for k in "ABCD"]
    change = ["change" + k for k in "ABCD"]
    rows = []
    for delay in [0, 60, 120]:
        y = d[str(delay)].values
        for name, cols in [
            ("original", base),
            ("levels", base + last),
            ("levels_change", base + last + change),
        ]:
            for penalty in [3, 10, 30]:
                a, b = [
                    errors(d[g].values, y, penalty)
                    for g in (cols, cols + ["err_drop", "err_bend"])
                ]
                gain = a - b
                interval = np.quantile(
                    np.random.default_rng(1701).choice(gain, (10000, len(y))).mean(1),
                    [0.025, 0.975],
                )
                rows.append(
                    [
                        name,
                        delay,
                        penalty,
                        len(y),
                        a.mean(),
                        b.mean(),
                        gain.mean(),
                        *interval,
                    ]
                )
    report = pd.DataFrame(
        rows,
        columns=[
            "adjustment",
            "skip_s",
            "penalty",
            "n",
            "baseline",
            "with_path",
            "gain",
            "lo",
            "hi",
        ],
    )
    return report
