"""Known-template ERP simulation. Voltage is in arbitrary units."""

import numpy as np
import pandas as pd


def expected(amplitude=5, probability=0.6, jitter=0):
    """Gaussian latency mixing broadens the kernel and preserves its area."""
    width = np.hypot(40, jitter)
    t = np.arange(100, 605, 5)
    return t, amplitude * probability * 40 / width * np.exp(
        -0.5 * ((t - 300) / width) ** 2
    )


def simulation():
    rng = np.random.default_rng(1206)
    t = np.arange(100, 605, 5)

    def template(l):
        return np.exp(-0.5 * ((t - l) / 40) ** 2)

    g = template(300)
    other = template(340)
    bank = np.array([template(l) for l in range(180, 425, 5)])
    # Orthogonalize against a known overlapping component before seeking latency.
    orth = bank - (bank @ other)[:, None] * other / (other @ other)
    norm = np.linalg.norm(orth, axis=1)
    valid = norm > 0.25
    orth = orth[valid]
    norm = norm[valid]
    lat = np.arange(180, 425, 5)[valid]
    rows = []
    waves = {}
    for noise in [1, 3]:
        for mech, A, sd, p, over in [
            ("reference", 5, 0, 1, 0),
            ("attenuation", 3, 0, 1, 0),
            ("jitter", 5, 40 * np.sqrt((5 / 3) ** 2 - 1), 1, 0),
            ("probability", 5, 0, 0.6, 0),
            ("overlap", 5, 0, 1, -2 / np.exp(-0.5)),
        ]:
            n = 6000
            L = 300 + rng.normal(0, sd, n)
            on = rng.random(n) < p
            y = (
                A * on[:, None] * template(L[:, None])
                + over * other
                + rng.normal(0, noise, (n, len(t)))
            )
            mean = y.mean(0)
            waves[mech] = mean
            proj = (y @ orth.T) / norm
            k = proj.argmax(1)
            a = proj[np.arange(n), k] / norm[k]
            pick = proj.max(1) > noise * 3
            both = pick & on
            # Fixed-template regression estimates mean *effective* amplitude.
            eff = np.linalg.lstsq(np.c_[g, other], y.T, rcond=None)[0]
            rows.append(
                [
                    mech,
                    noise,
                    n,
                    mean[t == 300][0],
                    np.mean(eff[0]),
                    np.mean(eff[1]),
                    A,
                    p,
                    sd,
                    pick.mean(),
                    np.median(abs(lat[k[both]] - L[both])),
                    np.median(abs(a[both] - A)),
                    np.mean(np.abs(lat[k[both]] - L[both]) <= 10),
                ]
            )
    tbl = pd.DataFrame(
        rows,
        columns=[
            "world",
            "noise",
            "trials",
            "voltage300",
            "fixed_A",
            "fixed_overlap",
            "true_A",
            "true_prob",
            "true_jitter",
            "detected",
            "latency_medAE",
            "A_medAE",
            "within10ms",
        ],
    )

    return tbl, pd.DataFrame({"time_ms": t, **waves})
