"""Checks behind the second round of review comments.

1. Cost and Monte Carlo error: exact O(w) posterior of x versus the paper's
   Metropolis-Hastings (5000 proposals), on the scenario A window.
2. Fully Bayesian alternative: posterior of x with a and b integrated out
   (Beta-Beta marginal likelihood, closed form) versus the MLE profile (Eq. 12).
3. Narrow new priors (Eq. 17): false triggers and detection delay of a second
   change with the priors this re-implementation obtains versus the ones the
   paper publishes.

Run:  uv run python src/critical_checks.py   (or: uv run python main.py)
"""

from __future__ import annotations

import json
import time
from math import lgamma

import numpy as np

from icpd_repro import (OUT, conflict, exact_posterior, find_trigger, log_profile_likelihood,
                        metropolis_hastings, simulate)

PRIORS = {
    # name: ([n0_lo, n0_hi], [p0_lo, p0_hi]) after the scenario A analysis
    "mine": ((217.0, 246.0), (0.678, 0.707)),
    "published": ((165.0, 322.0), (0.508, 0.740)),
}


def betaln(a, b):
    return np.vectorize(lambda u, v: lgamma(u) + lgamma(v) - lgamma(u + v))(a, b)


def log_marginal(obs, aa=1.0, ba=1.0, ab=1.0, bb=1.0):
    """log p(data | x) with a ~ Beta(aa, ba), b ~ Beta(ab, bb) independent."""
    w = len(obs)
    x = np.arange(1, w)
    cum = np.cumsum(obs)
    big_n = cum[x - 1]
    big_m = cum[-1] - big_n
    return x, (betaln(aa + big_n, ba + x - big_n) - betaln(aa, ba)
               + betaln(ab + big_m, bb + (w - x) - big_m) - betaln(ab, bb))


def timed(fn, reps):
    t0 = time.perf_counter()
    for _ in range(reps):
        out = fn()
    return (time.perf_counter() - t0) / reps * 1e3, out


def window_A():
    rng = np.random.default_rng(2020)
    obs = simulate(0.3, 0.7, 500, 1500, rng)
    return obs[:find_trigger(obs)]


def cost_and_mc_error(win):
    w = len(win)
    t_exact, (xg, post) = timed(lambda: exact_posterior(win), 200)
    mean_exact = float((xg * post).sum())
    t_mh, _ = timed(lambda: metropolis_hastings(win, 5000, 8.0, np.random.default_rng(0)), 5)

    by_step = {}
    for step in (2.0, 8.0, 32.0):
        xs, lo, hi = [], [], []
        for seed in range(100):
            s, _ = metropolis_hastings(win, 5000, step, np.random.default_rng(seed))
            k = s[500:]
            xs.append(k.mean())
            lo.append(w - k.max())
            hi.append(w - k.min())
        by_step[str(step)] = {
            "x_hat_sd": round(float(np.std(xs)), 2),
            "chains_off_by_10": int(sum(abs(v - mean_exact) > 10 for v in xs)),
            "x_hat_range": [round(float(min(xs)), 1), round(float(max(xs)), 1)],
            "n0_lo_range": [int(min(lo)), int(max(lo))],
            "n0_hi_range": [int(min(hi)), int(max(hi))],
        }
    # Starting far from the mode without burn-in.
    s, _ = metropolis_hastings(win, 5000, 2.0, np.random.default_rng(3))
    return {
        "w": w,
        "ms_exact": round(t_exact, 3),
        "ms_mh_5000": round(t_mh, 1),
        "x_mean_exact": round(mean_exact, 1),
        "mh_by_step": by_step,
        "mh_first_sample": int(s[0]),
    }


def bayes_vs_profile(win):
    xg, lp = log_profile_likelihood(win)
    _, lm = log_marginal(win)
    out = {}
    for name, ll in (("profile", lp), ("marginal", lm)):
        p = np.exp(ll - ll.max())
        p /= p.sum()
        cdf = np.cumsum(p)
        out[name] = {
            "map": int(xg[p.argmax()]),
            "mean": round(float((xg * p).sum()), 1),
            "ci95": [int(xg[np.searchsorted(cdf, 0.025)]), int(xg[np.searchsorted(cdf, 0.975)])],
        }
    t, _ = timed(lambda: log_marginal(win), 20)
    out["ms_marginal"] = round(t, 2)
    return out


def ci95(xg, ll):
    p = np.exp(ll - ll.max())
    p /= p.sum()
    cdf = np.cumsum(p)
    return xg[np.searchsorted(cdf, 0.025)], xg[np.searchsorted(cdf, 0.975)]


def coverage_profile_vs_marginal(reps=200, true_x=500):
    """How often the 95% interval for x covers the true change, scenario A."""
    hits = {"profile": 0, "marginal": 0}
    used = 0
    for r in range(reps):
        obs = simulate(0.3, 0.7, true_x, 1500, np.random.default_rng(30_000 + r))
        t = find_trigger(obs)
        if t is None or t <= true_x:
            continue
        win = obs[:t]
        used += 1
        for name, (xg, ll) in (("profile", log_profile_likelihood(win)),
                               ("marginal", log_marginal(win))):
            lo, hi = ci95(xg, ll)
            hits[name] += int(lo <= true_x <= hi)
    return {"reps": reps, "windows_with_change": used, **hits}


def width(k, n, n0, p0):
    n_lo, n_hi = n0
    d = conflict(k, n, p0)
    return n * (n_hi - n_lo) * d / ((n_lo + n) * (n_hi + n)) + n_hi * (p0[1] - p0[0]) / (n_hi + n)


def first_trigger(obs, n0, p0, warmup):
    cum = np.cumsum(obs)
    prev = width(cum[warmup - 2], warmup - 1, n0, p0)
    for t in range(warmup, len(obs) + 1):
        cur = width(cum[t - 1], t, n0, p0)
        if cur > prev:
            return t
        prev = cur
    return None


def narrow_priors(reps=300, horizon=1000, warmup=20, change=300):
    """Post-change monitoring with the Eq. 17 priors (b = 0.7 after x_hat)."""
    res = {}
    for name, (n0, p0) in PRIORS.items():
        row = {"conflict_term_scale": n0[1] - n0[0],
               "imprecision_term_scale": round(p0[1] - p0[0], 3)}
        stay_t = []
        for r in range(reps):
            rng = np.random.default_rng(10_000 + r)
            t = first_trigger((rng.random(horizon) < 0.7).astype(int), n0, p0, warmup)
            if t is not None:
                stay_t.append(t)
        row["no_change_trigger_rate"] = round(len(stay_t) / reps, 3)
        row["no_change_trigger_median"] = float(np.median(stay_t)) if stay_t else None
        for b2 in (0.5, 0.3):
            early, delays = 0, []
            for r in range(reps):
                rng = np.random.default_rng(20_000 + r)
                t = first_trigger(simulate(0.7, b2, change, horizon, rng), n0, p0, warmup)
                if t is None:
                    continue
                if t <= change:
                    early += 1
                else:
                    delays.append(t - change)
            row[f"to_{b2}"] = {"fired_before_change": early,
                               "detected_after_change": len(delays),
                               "missed": reps - early - len(delays),
                               "delay_median": float(np.median(delays)) if delays else None}
        res[name] = row
    res["setup"] = {"reps": reps, "horizon": horizon, "warmup": warmup, "change_at": change}
    return res


def main():
    win = window_A()
    out = {
        "cost": cost_and_mc_error(win),
        "bayes_vs_profile": bayes_vs_profile(win),
        "coverage_profile_vs_marginal": coverage_profile_vs_marginal(),
        "narrow_priors": narrow_priors(),
    }
    (OUT / "critical_checks.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
