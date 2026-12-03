"""Blind spots of iCPD and the alternatives proposed in the report (limitations 7 and 3).

1. The trigger measures prior-data conflict, not change: scenario C never leaves
   the prior band, and the cumulative k/n reacts later the longer the system ran
   before the change. Alternative: a Bernoulli CUSUM with its threshold
   calibrated on no-change runs (same false-alarm budget for both detectors).
2. The new priors (Eq. 17) ignore the uncertainty of x and of b. Alternative:
   integrate x out with its exact posterior and take a 95 % credible interval
   of b; check coverage of the true b over replicates.

Run:  uv run python src/blind_spots.py   (or: uv run python main.py)
"""

from __future__ import annotations

import json

import numpy as np

import plots as f
import icpd_repro as m

plt = f.plt
REPS = 200
HORIZON = 1500
FA_BUDGET = 14  # false alarms of the iCPD trigger in 200 no-change runs (warm-up 100)


# ------------------------------------------------------------------- CUSUM
def cusum_path(obs, p0=0.3, p1=0.4):
    """Bernoulli CUSUM statistic S_t = max(0, S_{t-1} + log LR)."""
    up = np.log(p1 / p0)
    down = np.log((1 - p1) / (1 - p0))
    s = np.empty(len(obs))
    cur = 0.0
    for i, o in enumerate(obs):
        cur = max(0.0, cur + (up if o else down))
        s[i] = cur
    return s


def cusum_alarm(obs, h, p0=0.3, p1=0.4):
    s = cusum_path(obs, p0, p1)
    hit = np.flatnonzero(s >= h)
    return int(hit[0]) + 1 if hit.size else None


def calibrate_h(p1):
    """Smallest h with at most FA_BUDGET alarms in REPS no-change runs."""
    rng = np.random.default_rng(11)
    runs = [m.simulate(0.3, 0.3, 10**9, HORIZON, rng) for _ in range(REPS)]
    maxima = np.sort([cusum_path(o, 0.3, p1).max() for o in runs])
    # alarms = #runs whose max >= h; choose h just above the (FA_BUDGET+1)-th largest max
    return float(maxima[-(FA_BUDGET + 1)]) + 1e-9


# ------------------------------------------------------------- experiments
def blind_spot_data():
    out = {}
    h_c = calibrate_h(0.4)
    h_a = calibrate_h(0.7)
    out["h_cusum_C"], out["h_cusum_A"] = round(h_c, 3), round(h_a, 3)

    # Scenario C, 200 replicates: true detections (after 500) vs false (before).
    a, b, x, hor = m.SCENARIOS["C"]
    rng = np.random.default_rng(7)
    rows = {"icpd": [0, 0], "cusum": [0, 0]}
    delays_c = []
    for _ in range(REPS):
        o = m.simulate(a, b, x, hor, rng)
        t = m.find_trigger(o)
        if t is not None:
            rows["icpd"][0 if t > x else 1] += 1
        c = cusum_alarm(o, h_c, 0.3, 0.4)
        if c is not None:
            rows["cusum"][0 if c > x else 1] += 1
            if c > x:
                delays_c.append(c - x)
    out["C_detect_true_false"] = rows
    out["C_cusum_delay_median"] = float(np.median(delays_c)) if delays_c else None

    # Delay versus change location, step 0.3 -> 0.7 (like A).
    locs = [150, 300, 600, 1000, 1500]
    delay = {"icpd": [], "cusum": []}
    for loc in locs:
        rng = np.random.default_rng(7)
        di, dc = [], []
        for _ in range(REPS):
            o = m.simulate(0.3, 0.7, loc, loc + 2000, rng)
            t = m.find_trigger(o)
            c = cusum_alarm(o, h_a, 0.3, 0.7)
            if t is not None and t > loc:
                di.append(t - loc)
            if c is not None and c > loc:
                dc.append(c - loc)
        delay["icpd"].append(np.percentile(di, [5, 50, 95]).tolist())
        delay["cusum"].append(np.percentile(dc, [5, 50, 95]).tolist())
    out["delay_locs"] = locs
    out["delay"] = delay
    return out


def prior_data():
    """Eq. 17 interval vs propagated credible interval of b, scenario A."""
    a, b_true, x_true, hor = m.SCENARIOS["A"]

    def intervals(obs, rng):
        t = m.find_trigger(obs)
        if t is None:
            return None
        win = obs[:t]
        w = len(win)
        samples, _ = m.metropolis_hastings(win, 5000, 8.0, rng)
        kept = samples[500:]
        cum = np.cumsum(win)
        big_m = win.sum() - cum[kept - 1]
        b = big_m / (w - kept)
        eq17 = (float(b.min()), float(b.max()))
        # Propagated: x ~ exact posterior, b | x ~ Beta(1 + M, 1 + (w - x) - M).
        xg, post = m.exact_posterior(win)
        xs = rng.choice(xg, size=20000, p=post)
        ms = win.sum() - cum[xs - 1]
        bs = rng.beta(1 + ms, 1 + (w - xs) - ms)
        prop = tuple(np.percentile(bs, [2.5, 97.5]).tolist())
        # Plug-in: b | x_hat only (binomial uncertainty, x fixed).
        xh = int(round(float((xg * post).sum())))
        mh = win.sum() - cum[xh - 1]
        return {"t": t, "w": w, "eq17": eq17, "prop": prop, "bs": bs, "b_mcmc": b,
                "plug": (1 + mh, 1 + (w - xh) - mh), "x_hat": xh}

    rng = np.random.default_rng(2020)
    obs = m.simulate(a, b_true, x_true, hor, rng)
    single = intervals(obs, rng)

    rng = np.random.default_rng(7)
    cover = {"eq17": 0, "prop": 0}
    widths = {"eq17": [], "prop": []}
    n = 0
    for _ in range(REPS):
        o = m.simulate(a, b_true, x_true, hor, rng)
        r = intervals(o, rng)
        if r is None:
            continue
        n += 1
        for k in cover:
            lo, hi = r[k]
            cover[k] += lo <= b_true <= hi
            widths[k].append(hi - lo)
    return single, {"n": n, "cover": cover,
                    "width_median": {k: float(np.median(v)) for k, v in widths.items()}}


# ----------------------------------------------------------------- figures
def fig_blind_spot(d):
    INK, INK2, BLUE, BLUE_L, ORANGE, GREY = f.INK, f.INK2, f.BLUE, f.BLUE_L, f.ORANGE, f.GREY_FILL
    GREEN = "#2E7D5B"
    a, b, x, hor = m.SCENARIOS["C"]
    rng = np.random.default_rng(2020)
    obs = m.simulate(a, b, x, hor, rng)
    t = np.arange(1, hor + 1)
    cum = np.cumsum(obs)
    bounds = np.array([m.ipsp_bounds(c, i) for c, i in zip(cum, t)])
    s = cusum_path(obs, 0.3, 0.4)
    h = d["h_cusum_C"]
    alarm = cusum_alarm(obs, h, 0.3, 0.4)

    fig, axs = plt.subplots(2, 2, figsize=(f.TEXT_W, 4.9), constrained_layout=True)
    ax = axs[0, 0]
    ax.axhspan(m.P0[0], m.P0[1], color=GREY, alpha=0.55, lw=0)
    ax.fill_between(t, bounds[:, 0], bounds[:, 1], color=BLUE_L, alpha=0.75, lw=0)
    ax.plot(t, cum / t, color=BLUE, lw=1.5)
    ax.axvline(x, color=INK2, lw=0.9, ls=(0, (2, 2)))
    ax.text(x - 15, 0.47, "cambio real\n$0.3\\rightarrow0.4$", color=INK2, va="bottom", ha="right", linespacing=1.1)
    ax.text(1480, 0.505, "$k/n$ nunca sale de la prior:\nconflicto nulo, no hay disparo", color=ORANGE,
            ha="right", va="center", fontweight="bold", linespacing=1.1)
    ax.set_ylim(0.15, 0.55)
    ax.set_xlim(0, hor)
    ax.set_xlabel("observación $n$")
    ax.set_ylabel("probabilidad")
    f.panel_title(ax, "a", "Punto ciego: escenario C con iCPD")

    ax = axs[0, 1]
    ax.plot(t, s, color=GREEN, lw=1.2)
    ax.axhline(h, color=INK, lw=0.9, ls=(0, (4, 2)))
    ax.text(30, h + 0.25, f"umbral $h={h:.2f}$", color=INK, va="bottom")
    ax.axvline(x, color=INK2, lw=0.9, ls=(0, (2, 2)))
    if alarm:
        ax.axvline(alarm, color=GREEN, lw=1.6)
        ax.text(alarm + 15, 0.4, f"alarma\n$n={alarm}$", color=GREEN, fontweight="bold",
                va="bottom", linespacing=1.1)
    ax.set_xlim(0, hor)
    ax.set_ylim(0, max(h, s.max()) * 1.15)
    ax.set_xlabel("observación $n$")
    ax.set_ylabel("estadístico $S_n$")
    f.panel_title(ax, "b", "Alternativa: CUSUM en la misma serie")

    ax = axs[1, 0]
    locs = np.array(d["delay_locs"])
    for key, col, lab, off in (("icpd", ORANGE, "iCPD (acumulado)", -12), ("cusum", GREEN, "CUSUM", 12)):
        q = np.array(d["delay"][key])
        ax.errorbar(locs + off, q[:, 1], yerr=[q[:, 1] - q[:, 0], q[:, 2] - q[:, 1]], fmt="o-",
                    color=col, ms=4, lw=1.3, capsize=2.5, elinewidth=0.9, label=lab)
    ax.set_xticks(locs)
    ax.set_xlabel("observación del cambio ($0.3\\rightarrow0.7$)")
    ax.set_ylabel("retraso (mediana, p5–p95)")
    ax.legend(loc="upper left")
    f.panel_title(ax, "c", "El retraso crece con la historia previa")

    ax = axs[1, 1]
    rows = d["C_detect_true_false"]
    labels = ["iCPD", "CUSUM"]
    true_ = [rows["icpd"][0], rows["cusum"][0]]
    false_ = [rows["icpd"][1], rows["cusum"][1]]
    yy = np.arange(2)[::-1]
    ax.barh(yy, true_, color=[ORANGE, GREEN], height=0.45)
    ax.barh(yy, false_, left=true_, color=GREY, height=0.45, hatch="////", edgecolor="white",
            lw=0, label="antes del cambio (falsa)")
    for y0, tv, fv in zip(yy, true_, false_):
        xt, ha, col = (tv + fv + 4, "left", INK) if tv + fv < 120 else (tv - 4, "right", "white")
        ax.text(xt, y0, f"{tv} real{'es' if tv != 1 else ''} + {fv} falsas", va="center", ha=ha, color=col,
                fontweight="bold")
    ax.set_yticks(yy, labels)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, REPS)
    ax.set_ylim(-0.6, 1.9)
    ax.set_xlabel(f"detecciones en escenario C (de {REPS})")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper right")
    f.panel_title(ax, "d", "Escenario C, mismas falsas alarmas")
    f.save(fig, "fig_punto_ciego")


def fig_priors(single, cov):
    INK, INK2, BLUE, BLUE_L, ORANGE, GREY = f.INK, f.INK2, f.BLUE, f.BLUE_L, f.ORANGE, f.GREY_FILL
    GREEN = "#2E7D5B"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(f.TEXT_W, 2.9), constrained_layout=True,
                                   gridspec_kw={"width_ratios": [1.45, 1]})
    grid = np.linspace(0.45, 0.85, 400)
    # Propagated density (histogram of the mixture) and plug-in Beta at x_hat.
    ax1.hist(single["bs"], bins=70, range=(0.45, 0.85), density=True, color=BLUE_L, alpha=0.8,
             label="posterior de $b$ con $x$ integrado")
    from math import lgamma
    al, be = single["plug"]
    logpdf = ((al - 1) * np.log(grid) + (be - 1) * np.log(1 - grid)
              + lgamma(al + be) - lgamma(al) - lgamma(be))
    ax1.plot(grid, np.exp(logpdf), color=BLUE, lw=1.3, ls=(0, (3, 1.5)),
             label=rf"$b$ con $x=\hat{{x}}={single['x_hat']}$ fijo")
    top = ax1.get_ylim()[1]
    bars = [("IC 95 % propagado", single["prop"], GREEN, 1.10),
            ("Ec. 17, mín.–máx. (mío)", single["eq17"], ORANGE, 1.32),
            ("Ec. 17 (publicado)", (0.508, 0.740), INK2, 1.54)]
    for lab, (lo, hi), col, yf in bars:
        y = top * yf
        ax1.plot([lo, hi], [y, y], color=col, lw=3.2, solid_capstyle="butt")
        ax1.text((lo + hi) / 2, y + top * 0.035, f"{lab}  [{lo:.3f}, {hi:.3f}]", color=col,
                 ha="center", va="bottom", fontsize=7.2)
    ax1.plot([0.7, 0.7], [0, top * 1.02], color=INK, lw=0.9, ls=(0, (2, 2)))
    ax1.text(0.807, top * 0.55, "$b$ real\n$=0.7$", color=INK, ha="center", va="center")
    ax1.set_ylim(0, top * 1.68)
    ax1.set_xlim(0.45, 0.85)
    ax1.set_xlabel("probabilidad después del cambio, $b$")
    ax1.set_ylabel("densidad")
    ax1.legend(loc="center left", bbox_to_anchor=(0.0, 0.5), fontsize=7.2)
    f.panel_title(ax1, "a", "Prior nueva en A: tres maneras de construirla")

    n = cov["n"]
    vals = [cov["cover"]["eq17"] / n * 100, cov["cover"]["prop"] / n * 100]
    bars2 = ax2.bar(["Ec. 17\nmín.–máx.", "IC 95 %\npropagado"], vals, color=[ORANGE, GREEN], width=0.55)
    for bb, v, k in zip(bars2, vals, ("eq17", "prop")):
        ax2.text(bb.get_x() + bb.get_width() / 2, min(v, 92) + 2 if k == "eq17" else v + 9, f"{v:.0f} %", ha="center", va="bottom",
                 color=INK, fontweight="bold")
        ax2.text(bb.get_x() + bb.get_width() / 2, 4, f"ancho\n{cov['width_median'][k]:.3f}",
                 ha="center", va="bottom", color="white", fontsize=7.2, linespacing=1.0)
    ax2.axhline(95, color=INK, lw=0.9, ls=(0, (4, 2)))
    ax2.text(0.5, 96, "nominal 95 %", color=INK, va="bottom", ha="center", fontsize=7.2)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel(f"cubre $b=0.7$ (% de {n} repeticiones)")
    ax2.grid(axis="x", visible=False)
    f.panel_title(ax2, "b", "¿Contiene a $b$ real?")
    f.save(fig, "fig_priors_incertidumbre")


def main():
    d = blind_spot_data()
    single, cov = prior_data()
    fig_blind_spot(d)
    fig_priors(single, cov)
    report = {**d, "A_single": {"trigger": single["t"], "x_hat": single["x_hat"],
                                "eq17_p0": [round(v, 3) for v in single["eq17"]],
                                "propagated_95": [round(v, 3) for v in single["prop"]]},
              "A_coverage": cov}
    (m.RESULTS / "blind_spots.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
