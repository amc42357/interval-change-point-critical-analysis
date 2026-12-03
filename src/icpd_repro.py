"""Independent re-implementation of the interval change-point detection of
Zhao et al. (ASE 2020) for a single DTMC transition (iDTMC scenarios A, B, C, H).

Not the authors' code (github.com/x-y-zhao/iCPD was not run). Equation numbers
refer to the paper.

Run:  uv run python src/icpd_repro.py   (or: uv run python main.py)
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "results"   # JSON with every number quoted in the report
FIGURES = ROOT / "figures"   # PDF and PNG figures
OUT = RESULTS

# Prior configuration used by the paper for the iDTMC scenarios.
N0 = (10.0, 300.0)  # [n0_low, n0_high]
P0 = (0.2, 0.4)  # [p0_low, p0_high]


# --------------------------------------------------------------- IPSP (Eq. 3)
def ipsp_bounds(k: float, n: float, n0=N0, p0=P0) -> tuple[float, float]:
    """Lower and upper posterior mean under the interval prior (Eq. 3)."""
    n_lo, n_hi = n0
    p_lo, p_hi = p0
    ratio = k / n if n > 0 else p_lo
    if ratio >= p_lo:
        lower = (n_hi * p_lo + k) / (n_hi + n)
    else:
        lower = (n_lo * p_lo + k) / (n_lo + n)
    if ratio <= p_hi:
        upper = (n_hi * p_hi + k) / (n_hi + n)
    else:
        upper = (n_lo * p_hi + k) / (n_lo + n)
    return lower, upper


def conflict(k: float, n: float, p0=P0) -> float:
    """Prior-data conflict Delta (Eq. 10)."""
    ratio = k / n
    if ratio > p0[1]:
        return ratio - p0[1]
    if ratio < p0[0]:
        return p0[0] - ratio
    return 0.0


def width_eq9(k: float, n: float, n0=N0, p0=P0) -> float:
    """Interval width (Eq. 9)."""
    n_lo, n_hi = n0
    d = conflict(k, n, p0)
    return n * (n_hi - n_lo) * d / ((n_lo + n) * (n_hi + n)) + n_hi * (p0[1] - p0[0]) / (n_hi + n)


# ------------------------------------------- change-point posterior (Eqs. 11-13)
def xlogx(v: np.ndarray) -> np.ndarray:
    """v*log(v) with the convention 0*log(0) = 0 (i.e. 0^0 = 1)."""
    v = np.asarray(v, dtype=float)
    out = np.zeros_like(v)
    pos = v > 0
    out[pos] = v[pos] * np.log(v[pos])
    return out


def log_profile_likelihood(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """log L_X(x) for x = 1..n-1, with a and b replaced by their MLEs."""
    n = len(obs)
    x = np.arange(1, n)
    cum = np.cumsum(obs)
    big_n = cum[x - 1]  # N(x): successes up to and including step x
    big_m = cum[-1] - big_n  # M(x): successes after x
    logl = (xlogx(big_n) + xlogx(x - big_n) + xlogx(big_m) + xlogx(n - x - big_m)
            - xlogx(x) - xlogx(n - x))
    return x, logl


def exact_posterior(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normalised posterior over x under the discrete uniform prior (Eq. 13)."""
    x, logl = log_profile_likelihood(obs)
    w = np.exp(logl - logl.max())
    return x, w / w.sum()


def metropolis_hastings(obs: np.ndarray, iters: int, step: float, rng) -> tuple[np.ndarray, float]:
    """Random-walk MH over the integer change point (Eq. 14)."""
    x_grid, logl = log_profile_likelihood(obs)
    n = len(obs)
    cur = int(rng.integers(1, n))
    samples = np.empty(iters, dtype=int)
    accepted = 0
    for i in range(iters):
        prop = cur + int(round(rng.normal(0.0, step)))
        if 1 <= prop <= n - 1 and prop != cur:
            if math.log(rng.random()) < logl[prop - 1] - logl[cur - 1]:
                cur = prop
                accepted += 1
        samples[i] = cur
    return samples, accepted / iters


# ------------------------------------------------------------------ pipeline
# The paper triggers on "increases in the interval width" (Sec. 3.2, step 2) but
# does not say from which observation monitoring starts. Without a warm-up the
# width jumps on sampling noise in the first few dozen observations, so the
# warm-up is an assumption of this re-implementation and is reported as such.
WARMUP = 100


def find_trigger(obs: np.ndarray, warmup: int = WARMUP):
    """First n >= warmup at which the Eq. 9 width increases."""
    cum = np.cumsum(obs)
    prev = width_eq9(cum[warmup - 2], warmup - 1)
    for t in range(warmup, len(obs) + 1):
        cur = width_eq9(cum[t - 1], t)
        if cur > prev:
            return t
        prev = cur
    return None


def detect(obs: np.ndarray, rng, iters=5000, burn=500, step=8.0, warmup=WARMUP):
    """Monitor cumulative data, trigger on a width increase, then analyse."""
    trigger = find_trigger(obs, warmup)
    if trigger is None:
        return {"trigger": None}
    window = obs[:trigger]
    w = len(window)
    samples, acc = metropolis_hastings(window, iters, step, rng)
    kept = samples[burn:]
    x_hat = float(kept.mean())
    big_m = window.sum() - np.cumsum(window)[kept - 1]
    b = big_m / (w - kept)  # Eq. 15
    x_grid, post = exact_posterior(window)
    return {
        "trigger": trigger,
        "x_hat_mcmc": round(x_hat, 1),
        "x_hat_exact_mean": round(float((x_grid * post).sum()), 1),
        "x_map_exact": int(x_grid[post.argmax()]),
        "acceptance": round(acc, 3),
        "new_n0": [int(w - kept.max()), int(w - kept.min())],  # Eq. 17
        "new_p0": [round(float(b.min()), 3), round(float(b.max()), 3)],
        "_samples": kept,
        "_window": window,
    }


SCENARIOS = {
    # name: (a, b, true change point, horizon)
    "A": (0.3, 0.7, 500, 1500),
    "B": (0.3, 0.5, 500, 1500),
    "C": (0.3, 0.4, 500, 1500),
    "H": (0.3, 0.7, 100, 1500),
}
PUBLISHED = {"A": (690, 504), "B": (976, 492), "C": (None, None), "H": (131, 93)}


def simulate(a, b, x, horizon, rng):
    p = np.where(np.arange(1, horizon + 1) <= x, a, b)
    return (rng.random(horizon) < p).astype(int)


def worked_example():
    """Hand-checkable numbers used in Section 5 of the report."""
    n0, p0 = (2.0, 10.0), (0.80, 0.90)
    rows = []
    for label, k, n in (("agreement", 18, 20), ("conflict", 10, 20)):
        lo, hi = ipsp_bounds(k, n, n0, p0)
        rows.append({"case": label, "k": k, "n": n, "lower": round(lo, 4), "upper": round(hi, 4),
                     "width": round(hi - lo, 4), "width_eq9": round(width_eq9(k, n, n0, p0), 4),
                     "delta": round(conflict(k, n, p0), 4)})
    seq = np.array([0, 0, 1, 0, 0, 1, 1, 1, 1, 1])
    x, post = exact_posterior(seq)
    x, logl = log_profile_likelihood(seq)
    return {"interval": rows, "sequence": seq.tolist(),
            "posterior_x": {int(i): round(float(p), 4) for i, p in zip(x, post)},
            "L_x": {int(i): round(float(math.exp(v)), 6) for i, v in zip(x, logl)}}


def main():
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    report = {"worked_example": worked_example(), "single_run": {}, "replicates": {}}

    # One run per scenario (fixed seed) and 200 replicates for the spread.
    figure_data = None
    for name, (a, b, x, horizon) in SCENARIOS.items():
        rng = np.random.default_rng(2020)
        obs = simulate(a, b, x, horizon, rng)
        res = detect(obs, rng)
        if name == "A":
            figure_data = (obs, res)
        report["single_run"][name] = {k: v for k, v in res.items() if not k.startswith("_")}

        triggers, xhats, errs = [], [], []
        rng = np.random.default_rng(7)
        for _ in range(200):
            o = simulate(a, b, x, horizon, rng)
            t = find_trigger(o)
            if t is None:
                continue
            xg, post = exact_posterior(o[:t])
            xm = float((xg * post).sum())
            triggers.append(t)
            xhats.append(xm)
            errs.append(abs(xm - x) / x)
        report["replicates"][name] = {
            "detected": f"{len(triggers)}/200",
            "trigger_median": float(np.median(triggers)) if triggers else None,
            "trigger_p05_p95": [float(np.percentile(triggers, 5)), float(np.percentile(triggers, 95))] if triggers else None,
            "x_hat_median": round(float(np.median(xhats)), 1) if xhats else None,
            "rel_error_median": round(float(np.median(errs)), 3) if errs else None,
            "published_trigger_xhat": PUBLISHED[name],
        }

    # Scenario I (no change), checking the false-alarm rate of the trigger.
    rng = np.random.default_rng(11)
    fa = 0
    for _ in range(200):
        o = simulate(0.3, 0.3, 10**9, 1500, rng)
        fa += find_trigger(o) is not None
    report["false_alarms_no_change"] = f"{fa}/200 (warm-up {WARMUP})"
    sens = {}
    for wu in (50, 100, 200, 300):
        rng = np.random.default_rng(11)
        sens[wu] = sum(find_trigger(simulate(0.3, 0.3, 10**9, 1500, rng), wu) is not None for _ in range(200))
    report["false_alarms_by_warmup"] = sens

    # MCMC versus exact posterior on scenario A.
    obs, res = figure_data
    xg, post = exact_posterior(res["_window"])
    tv = 0.5 * np.abs(np.bincount(res["_samples"], minlength=len(res["_window"]))[1:len(res["_window"])]
                      / len(res["_samples"]) - post).sum()
    report["mcmc_vs_exact_total_variation_A"] = round(float(tv), 3)

    (RESULTS / "reproduction.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    plot(obs, res)


def plot(obs, res):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#888888",
                         "axes.labelcolor": "#333333", "xtick.color": "#555555",
                         "ytick.color": "#555555"})
    blue, orange, grey = "#1F4E79", "#C55A11", "#9AA5B1"
    t_end = res["trigger"]
    t = np.arange(1, t_end + 60)
    cum = np.cumsum(obs[: len(t)])
    bounds = np.array([ipsp_bounds(c, i) for c, i in zip(cum, t)])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.7), constrained_layout=True)
    ax1.axhspan(P0[0], P0[1], color=grey, alpha=0.18, lw=0)
    ax1.text(15, P0[1] + 0.01, "prior $[\\underline{p}_0,\\overline{p}_0]$", color="#555555", fontsize=8, va="bottom")
    ax1.fill_between(t, bounds[:, 0], bounds[:, 1], color=blue, alpha=0.35, lw=0, label="intervalo IPSP (Ec. 3)")
    ax1.plot(t, cum / t, color=blue, lw=1.4, label="$k/n$")
    ax1.axvline(500, color="#555555", lw=0.9, ls=":")
    ax1.axvline(t_end, color=orange, lw=1.4)
    ax1.text(505, 0.62, "cambio real", fontsize=8, color="#555555")
    ax1.text(t_end + 6, 0.12, f"disparo {t_end}", fontsize=8, color=orange)
    ax1.set_xlabel("observación $n$")
    ax1.set_ylabel("probabilidad de transición")
    ax1.set_ylim(0.05, 0.7)
    ax1.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0.0, 0.92))

    xg, post = exact_posterior(res["_window"])
    counts = np.bincount(res["_samples"], minlength=len(res["_window"]))[1:]
    lo, hi = 485, 525
    sel = (xg >= lo) & (xg <= hi)
    ax2.bar(xg[sel], counts[: len(xg)][sel] / counts.sum(), width=0.8, color=grey, label="muestras MH (4500)")
    ax2.plot(xg[sel], post[sel], color=blue, lw=1.4, label="posterior exacta")
    ax2.axvline(500, color="#555555", lw=0.9, ls=":")
    ax2.axvline(res["x_hat_mcmc"], color=orange, lw=1.4)
    ax2.text(511, post.max() * 0.55, rf"$\hat{{x}}={res['x_hat_mcmc']:.0f}$", color=orange, fontsize=8)
    ax2.set_xlabel("punto de cambio $x$")
    ax2.set_ylabel("probabilidad posterior")
    ax2.legend(frameon=False, fontsize=8, loc="upper right")
    fig.savefig(FIGURES / "escenario_A.pdf", metadata={"CreationDate": None})
    fig.savefig(FIGURES / "escenario_A.png", dpi=300, metadata={"Software": None})


if __name__ == "__main__":
    main()
