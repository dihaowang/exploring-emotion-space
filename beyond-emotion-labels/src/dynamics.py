"""Integrate over shared and item-specific half-lives on irregular sampling grids."""

import numpy as np
import pandas as pd
from scipy.linalg import helmert
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, ndtri, softmax
from scipy.stats import rankdata

H = 2.0 ** (np.arange(-5, 6) / 2)
ERR = [0, 1, 4]
F = np.arange(0.05, 0.96, 0.10)


class Factor:
    def __init__(self, t, items=2):
        self.items = items
        self.axes = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2)
        self.G = g = helmert(len(t))
        self.k = len(t) - 1
        self.filters = []
        d = np.abs(np.subtract.outer(t, t))
        A = g @ 2 ** (-d[None, :, :] / H[:, None, None]) @ g.T
        for tau in ERR:
            R = np.eye(len(t)) if not tau else 2 ** (-d / tau)
            L = np.linalg.cholesky(g @ R @ g.T)
            W = np.linalg.inv(L)
            lam, V = np.linalg.eigh(W @ A @ W.T)
            ev = F[None, :, None] + (1 - F[None, :, None]) * items * lam[:, None, :]
            vol = (
                2 * items * np.log(np.diag(L)).sum()
                + np.log(ev).sum(2)
                + (items - 1) * self.k * np.log(F)
            )
            self.filters.append((W, V, 1 / ev, vol))

    def likelihood(self, y):
        z = self.G @ (y @ self.axes)
        raw = []
        for W, V, inv, vol in self.filters:
            w = W @ z
            perp = (w[:, :, 1:] ** 2).sum((1, 2))
            q = (((w[:, :, 0] @ V) ** 2) @ inv.transpose(0, 2, 1)).transpose(
                1, 0, 2
            ) + perp[:, None, None] / F
            ll = -0.5 * (
                vol
                + self.items
                * self.k
                * np.log(np.maximum(q, 1e-14) / (self.items * self.k))
            )
            ll[(np.ptp(y, axis=1) == 0).all(1)] = 0
            raw.append(ll)
        return np.stack(raw, axis=1)


def profiles(t, v, idx):
    values = v[:, idx].transpose(1, 0, 2)
    raw = Factor(t, 2).likelihood(values)

    def normalize(x):
        return softmax(x, axis=-1)

    return np.stack(
        [
            normalize(logsumexp(raw, axis=(1, 3))),
            normalize(logsumexp(raw[:, 0], axis=2)),
        ]
    )


def normal(y):
    return ndtri((rankdata(y, axis=-2) - 0.5) / y.shape[-2])


def unit():
    rng = np.random.default_rng(9521)
    t = np.array([0.0, 0.85, 1.9, 7.0, 24.0, 32.0, 53.0])
    obj = Factor(t, 2)
    x = rng.normal(size=(1, len(t), 2))
    ans = obj.likelihood(x)[0]
    z = (obj.G @ x[0]).ravel()
    dist = abs(t[:, None] - t[None, :])
    for i, r in enumerate(ERR):
        W = np.eye(len(t)) if r == 0 else 2 ** (-dist / r)
        for j, h in enumerate(H):
            for l, e in enumerate(F):
                C = (1 - e) * np.kron(
                    obj.G @ 2 ** (-dist / h) @ obj.G.T, np.ones((2, 2))
                ) + e * np.kron(obj.G @ W @ obj.G.T, np.eye(2))
                direct = -np.log(np.diag(np.linalg.cholesky(C))).sum() - len(
                    z
                ) / 2 * np.log(z @ np.linalg.solve(C, z) / len(z))
                np.testing.assert_allclose(ans[i, j, l], direct, atol=1e-8)
    np.testing.assert_allclose(
        obj.likelihood(x[:, :, ::-1] + [2, 3]), ans[None], atol=1e-8
    )
    assert np.all(obj.likelihood(np.ones_like(x)) == 0)


ITEMS = ["happy", "cheerful", "balanced", "relaxed"]
PAIRS = [[0, 1], [2, 3], [0, 2], [1, 3], [0, 3], [1, 2]]


def acquire(path):
    unit()

    df = pd.read_csv(
        path, sep="\t", usecols=["id", "day", "start_time"] + ITEMS
    ).dropna()
    df["time"] = (
        pd.to_datetime(df.start_time, utc=True) - pd.Timestamp("2000-01-01", tz="UTC")
    ).dt.total_seconds() / 3600
    df = df[~df.duplicated(["id", "time"], keep=False)].sort_values(["id", "time"])
    assert len(df) == 11470 and df[ITEMS].isin(range(1, 8)).all().all()
    raw = []
    counts = []
    features = []
    paired = 0
    for _, g in df.groupby("id"):
        early = g[g.day < 7]
        late = g[g.day >= 7]
        if len(early) < 10 or early.day.nunique() < 2:
            continue
        both = len(late) >= 10 and late.day.nunique() >= 2
        if both:
            assert early.time.max() + 24 * 40 < late.time.min()
        sets = []
        for _j, h in enumerate([early, late] if both else [early]):
            t = h.time.values - h.time.min()
            v = h[ITEMS].values.astype(float)
            assert np.all(np.diff(t) > 0)

            sets.append(np.stack([profiles(t, a, PAIRS)[0] for a in [v, normal(v)]]))
        if both:
            paired += 1
        else:
            sets.append(np.full_like(sets[0], np.nan))
        raw.append(sets)
        counts.append([len(early), len(late), int(both)])
        features.append(
            [
                len(early),
                early[ITEMS].values.mean(),
                early[ITEMS].mean(axis=1).std(),
                early.day.nunique(),
            ]
        )
    assert paired == 189
    return np.array(raw), np.array(counts), np.array(features)


def followup(features, selected):
    x = np.c_[np.ones(len(features)), (features - features.mean(0)) / features.std(0)]

    def f(b):
        z = x @ b
        return np.sum(np.logaddexp(0, z) - selected * z) + 0.5 * b[1:] @ b[1:], x.T @ (
            expit(z) - selected
        ) + np.r_[0, b[1:]]

    p = minimize(f, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True)
    assert p.success
    return 1 / np.maximum(expit(x @ p.x)[selected], 0.2)


def run_holdout(data, cnt, features):
    selected = cnt[:, 2] == 1
    ipw = followup(features, selected)
    flow = []
    for keep in [True, False]:
        a = features[selected == keep]
        flow.append(
            dict(
                followed=keep,
                n=len(a),
                observations=a[:, 0].mean(),
                mean=a[:, 1].mean(),
                sd=a[:, 2].mean(),
                days=a[:, 3].mean(),
                max_ipw=ipw.max() if keep else 1,
            )
        )
    results = []
    diagnostic = []
    for rule in [
        "primary",
        "half_weight",
        "min15",
        "min20",
        "rank",
        "pool_all",
        "ipw",
        "between_pairs",
        "crossed_pairs",
    ]:
        ix = selected.copy()
        if rule.startswith("min"):
            ix &= (cnt[:, :2] >= int(rule[3:])).all(1)
        n = ix.sum()
        scale = int(rule == "rank")
        cols = np.arange(6)
        if rule == "between_pairs":
            cols = cols[:2]
        if rule == "crossed_pairs":
            cols = cols[2:]
        x = data[ix, 0, scale][:, cols]
        y = data[ix, 1, scale][:, cols ^ 1]
        weights = ipw if rule == "ipw" else np.ones(n)
        own = (x * y).sum(-1)

        def score(w, weights=weights, x=x, y=y, own=own, n=n, rule=rule, scale=scale):
            w = w * weights
            w = w / w.sum(1, keepdims=True)
            mu = (w @ x.reshape(n, -1)).reshape(len(w), *x.shape[1:])
            if rule == "pool_all":
                mu = data[:, 0, scale].mean(0)[None, :, :]
            base = np.einsum("bpf,npf->bnp", mu, y)
            v = np.log(own[None, :, :] / base)
            if rule == "half_weight":
                v = np.logaddexp(v, 0) - np.log(2)
            return (w * v.mean(-1)).sum(1)

        point = score(np.ones((1, n)))[0]
        rng = np.random.default_rng(7633)
        reps = np.concatenate(
            [score(rng.multinomial(n, np.ones(n) / n, size=100)) for _ in range(50)]
        )
        lo, hi = np.percentile(reps, [2.5, 97.5])
        results.append(dict(rule=rule, n=n, log_gain=point, lo=lo, hi=hi))
        if rule != "primary":
            continue
        test = np.log(np.einsum("ipf,jpf->ijp", x, y)).mean(-1)
        paired = test.diagonal().mean()
        baseline = np.log((x.mean(0)[None, :, :] * y).sum(-1)).mean()
        np.testing.assert_allclose(paired - baseline, point, atol=1e-10)
        other = (test.sum() - np.trace(test)) / (n * (n - 1))
        rng = np.random.default_rng(77)
        perm = np.array(
            [test[rng.permutation(n), np.arange(n)].mean() for _ in range(9999)]
        )
        diff = (np.log(own) - np.log((x.mean(0)[None, :, :] * y).sum(-1))).mean(1)
        leave = score(1 - np.eye(n))
        diagnostic.append(
            dict(
                n=n,
                matched_minus_mismatched=paired - other,
                matched_minus_pool=point,
                pool_minus_mismatched=baseline - other,
                permutation_p=(1 + (perm >= paired).sum()) / 10000,
                fraction_improved=(diff > 0).mean(),
                median=np.median(diff),
                delete_lo=leave.min(),
                delete_hi=leave.max(),
            )
        )
    return {
        "followup": pd.DataFrame(flow),
        "external": pd.DataFrame(results),
        "identity": pd.DataFrame(diagnostic),
    }


def investigate(path, data, cnt):
    ok = cnt[:, 2] == 1
    n = ok.sum()
    d = pd.read_csv(
        path, sep="\t", usecols=["id", "day", "start_time"] + ITEMS
    ).dropna()
    assert not d.duplicated(["id", "start_time"]).any()
    sd = []
    for _, g in d.groupby("id"):
        z = []
        for _, h in g.groupby(g.day >= 7):
            if len(h) < 10 or h.day.nunique() < 2:
                continue
            z.append(h[ITEMS].values[:, PAIRS].mean(axis=-1).std(0, ddof=1))
        if len(z) == 2:
            sd.append(z)
    sd = np.array(sd)
    assert len(sd) == n
    t = data[ok] @ np.log2(H)
    use = (sd > 0).all(axis=(1, 2))
    n = use.sum()
    x = np.stack([sd[use], t[use, :, 0], t[use, :, 1]], axis=1)

    def calc(w):
        a, b = x[:, :, 0, :], x[:, :, 1, np.arange(6) ^ 1]
        assert a.shape == b.shape

        def avg(z):
            return (w @ z.reshape(n, -1) / n).reshape(len(w), 3, 6)

        am, bm = avg(a), avg(b)
        cor = (avg(a * b) - am * bm) / np.sqrt(
            (avg(a * a) - am**2) * (avg(b * b) - bm**2)
        )
        joint = cor.mean(-1)
        return np.c_[joint, joint[:, 0] - joint[:, 1]]

    rng = np.random.default_rng(2166)
    point = calc(np.ones((1, n)))[0]
    boot = np.vstack(
        [calc(rng.multinomial(n, np.ones(n) / n, size=125)) for _ in range(40)]
    )
    out = []
    for j, k in enumerate(["SD", "time", "rank_time", "SD_minus_time"]):
        lo, hi = np.percentile(boot[:, j], [2.5, 97.5])
        out.append(dict(n=n, feature=k, correlation=point[j], lo=lo, hi=hi))
    return pd.DataFrame(out)


def run(path):
    data, cnt, features = acquire(path)
    results = run_holdout(data, cnt, features)
    results["contrasts"] = investigate(path, data, cnt)
    return results
