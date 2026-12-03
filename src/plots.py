"""Report figures for the iCPD re-implementation (see icpd_repro.py).

Uses the same seeds as icpd_repro.main(), so the numbers match results/reproduction.json.

Run:  uv run python src/plots.py   (or: uv run python main.py)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

import icpd_repro as m

OUT = m.FIGURES
TEXT_W = 6.45  # inches, text width of the A4 report with 2.3 cm margins

# --------------------------------------------------------------------- style
INK, INK2, MUTED, GRID = "#1E2329", "#4A525C", "#8A939E", "#E3E7EC"
BLUE, BLUE_L = "#1F4E79", "#9DB9D5"
ORANGE = "#C55A11"
GREY_FILL = "#D5DBE2"

# TeX Gyre Pagella (the report's text font) ships with every TeX Live install; any year works.
# Without it matplotlib falls back to its default serif font and only the typeface changes.
_TG_DIRS = sorted(Path("/usr/local/texlive").glob("*/texmf-dist/fonts/opentype/public/tex-gyre"))
_TG_DIRS += [Path("/usr/share/texmf/fonts/opentype/public/tex-gyre"),
             Path("/usr/share/texlive/texmf-dist/fonts/opentype/public/tex-gyre")]
_PAGELLA = [p for d in _TG_DIRS for p in d.glob("texgyrepagella-*.otf")]
for _font in _PAGELLA:
    font_manager.fontManager.addfont(str(_font))

_SERIF = "TeX Gyre Pagella" if _PAGELLA else "DejaVu Serif"
plt.rcParams.update({
    "font.family": _SERIF,
    "mathtext.fontset": "custom",
    "mathtext.rm": _SERIF,
    "mathtext.it": f"{_SERIF}:italic",
    "mathtext.bf": f"{_SERIF}:bold",
    "font.size": 8.5,
    "axes.titlesize": 9,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 8,
    "axes.labelsize": 8.5,
    "axes.labelcolor": INK2,
    "axes.edgecolor": MUTED,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
})


def save(fig, name):
    # No creation date in the files, so a rerun produces byte-identical figures.
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(OUT / f"{name}.png", metadata={"Software": None})
    plt.close(fig)


def panel_title(ax, letter, text):
    ax.set_title(f"({letter})  {text}", color=INK)


# --------------------------------------------------------------------- data
def scenario_A():
    a, b, x, horizon = m.SCENARIOS["A"]
    rng = np.random.default_rng(2020)
    obs = m.simulate(a, b, x, horizon, rng)
    # Re-run MH keeping the full chain (burn-in included) for the trace plot.
    rng_state = np.random.default_rng(2020)
    m.simulate(a, b, x, horizon, rng_state)
    res = m.detect(obs, rng_state)
    rng_chain = np.random.default_rng(2020)
    m.simulate(a, b, x, horizon, rng_chain)
    chain, _ = m.metropolis_hastings(res["_window"], 5000, 8.0, rng_chain)
    return obs, res, chain


def replicates():
    rows = {}
    for name in ("A", "B", "H"):
        a, b, x, horizon = m.SCENARIOS[name]
        rng = np.random.default_rng(7)
        delays, errs = [], []
        for _ in range(200):
            o = m.simulate(a, b, x, horizon, rng)
            t = m.find_trigger(o)
            if t is None:
                continue
            xg, post = m.exact_posterior(o[:t])
            delays.append(t - x)
            errs.append(float((xg * post).sum()) - x)
        pub_t, pub_x = m.PUBLISHED[name]
        rows[name] = (np.array(delays), np.array(errs), pub_t - x, pub_x - x)
    return rows


# ------------------------------------------------------------------ figures
def fig_trigger(obs, res):
    t_end = res["trigger"]
    t = np.arange(1, t_end + 80)
    cum = np.cumsum(obs[: len(t)])
    bounds = np.array([m.ipsp_bounds(c, i) for c, i in zip(cum, t)])
    width = np.array([m.width_eq9(c, i) for c, i in zip(cum, t)])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(TEXT_W, 4.1), sharex=True,
                                   gridspec_kw={"height_ratios": [1.7, 1]},
                                   constrained_layout=True)
    ax1.axhspan(m.P0[0], m.P0[1], color=GREY_FILL, alpha=0.55, lw=0)
    ax1.fill_between(t, bounds[:, 0], bounds[:, 1], color=BLUE_L, alpha=0.75, lw=0)
    ax1.plot(t, cum / t, color=BLUE, lw=1.6)
    for ax in (ax1, ax2):
        ax.axvline(500, color=INK2, lw=0.9, ls=(0, (2, 2)))
        ax.axvline(t_end, color=ORANGE, lw=1.6)
    ax1.text(40, 0.405, r"prior $[\underline{p}_0,\overline{p}_0]=[0.2,0.4]$", color=INK2, va="bottom")
    ax1.annotate("intervalo IPSP (Ec. 3)", xy=(300, float(np.mean(bounds[299]))), xytext=(170, 0.50),
                 color=BLUE, arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.7))
    ax1.annotate(r"proporción observada $k/n$", xy=(620, cum[619] / 620), xytext=(560, 0.62),
                 color=BLUE, arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.7))
    ax1.text(492, 0.10, "cambio real\n$0.3\\rightarrow0.7$", color=INK2, ha="right", va="bottom", linespacing=1.1)
    ax1.text(t_end + 8, 0.10, f"disparo\n$n={t_end}$", color=ORANGE, va="bottom", linespacing=1.1,
             fontweight="bold")
    ax1.set_ylabel("probabilidad de transición")
    ax1.set_ylim(0.05, 0.7)
    panel_title(ax1, "a", "Cotas IPSP sobre la proporción acumulada")

    ax2.plot(t, width, color=INK, lw=1.4)
    i_min = int(np.argmin(width[: t_end - 1]))
    ax2.plot(t[i_min], width[i_min], "o", ms=4, color=INK, mec="white", mew=0.8)
    ax2.annotate("el ancho deja de bajar\ny empieza a crecer", xy=(t[t_end - 1], width[t_end - 1]),
                 xytext=(560, 0.115), color=ORANGE, ha="left",
                 arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.8))
    ax2.text(110, width[110] + 0.006, "imprecisión de la prior que se diluye", color=INK2)
    ax2.set_ylabel(r"ancho $\overline{p}-\underline{p}$")
    ax2.set_xlabel("observación $n$")
    ax2.set_xlim(0, t_end + 80)
    ax2.set_ylim(0, float(width.max()) * 1.05)
    panel_title(ax2, "b", "Ancho del intervalo (Ec. 9): la señal de disparo")
    save(fig, "fig_disparo_A")


def fig_posterior(res, chain):
    xg, post = m.exact_posterior(res["_window"])
    kept = chain[500:]
    counts = np.bincount(kept, minlength=len(res["_window"]))[1:]
    freq = counts[: len(xg)] / counts.sum()
    mean_exact = float((xg * post).sum())
    x_map = int(xg[post.argmax()])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(TEXT_W, 2.75), constrained_layout=True,
                                   gridspec_kw={"width_ratios": [1, 1.25]})
    it = np.arange(1, len(chain) + 1)
    ax1.axvspan(0, 500, color=GREY_FILL, alpha=0.6, lw=0)
    ax1.plot(it, chain, color=BLUE, lw=0.5)
    ax1.axhline(500, color=INK2, lw=0.9, ls=(0, (2, 2)))
    ax1.text(250, 0.97, "calentamiento", transform=ax1.get_xaxis_transform(), ha="center", va="top",
             color=INK2)
    ax1.set_xlabel("iteración de Metropolis-Hastings")
    ax1.set_ylabel("punto de cambio $x$")
    ax1.set_xlim(0, len(chain))
    lo_c = max(1, int(np.percentile(chain[500:], 0.5)) - 25)
    ax1.set_ylim(min(lo_c, int(chain[:50].min()) - 10), int(np.percentile(chain[500:], 99.5)) + 25)
    panel_title(ax1, "a", "Traza de la cadena")

    lo, hi = 485, 525
    sel = (xg >= lo) & (xg <= hi)
    ax2.bar(xg[sel], freq[sel], width=0.78, color=GREY_FILL, edgecolor="white", lw=0.3,
            label="muestras MH (4500)")
    ax2.plot(xg[sel], post[sel], color=BLUE, lw=1.6, marker="o", ms=2.2, label="posterior exacta")
    ax2.axvline(500, color=INK2, lw=0.9, ls=(0, (2, 2)))
    ax2.axvline(mean_exact, color=ORANGE, lw=1.6)
    top = max(post[sel].max(), freq[sel].max())
    ax2.text(mean_exact + 0.5, top * 1.17, rf"$\hat{{x}}={mean_exact:.0f}$ (media)", color=ORANGE,
             fontweight="bold", va="bottom", ha="left")
    y_map = post[xg == x_map][0]
    ax2.annotate(f"moda {x_map}", xy=(x_map - 0.3, y_map), xytext=(497.5, y_map * 0.97),
                 color=INK2, ha="right", va="center",
                 arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkA=1, shrinkB=1))
    ax2.text(499.5, top * 1.17, "real 500", color=INK2, ha="right", va="bottom")
    ax2.set_ylim(0, top * 1.3)
    ax2.set_xlim(lo - 0.5, hi + 0.5)
    ax2.set_xlabel("punto de cambio $x$")
    ax2.set_ylabel("probabilidad posterior")
    h, l = ax2.get_legend_handles_labels()
    ax2.legend(h[::-1], l[::-1], loc="upper right", bbox_to_anchor=(1.0, 0.86))
    panel_title(ax2, "b", "Posterior multimodal: exacta vs. MCMC")
    save(fig, "fig_posterior_A")


def fig_replicates(rows):
    names = ["A", "B", "H"]
    labels = {"A": "A  ($0.3\\rightarrow0.7$, en 500)", "B": "B  ($0.3\\rightarrow0.5$, en 500)",
              "H": "H  ($0.3\\rightarrow0.7$, en 100)"}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(TEXT_W, 2.45), sharey=True, constrained_layout=True)
    rng = np.random.default_rng(0)
    for i, name in enumerate(names):
        delays, errs, pub_d, pub_e = rows[name]
        y = len(names) - 1 - i
        for ax, vals, pub in ((ax1, delays, pub_d), (ax2, errs, pub_e)):
            jitter = rng.uniform(-0.17, 0.17, len(vals))
            ax.scatter(vals, y + jitter, s=5, color=BLUE, alpha=0.28, lw=0)
            p5, p50, p95 = np.percentile(vals, [5, 50, 95])
            ax.plot([p5, p95], [y, y], color=INK, lw=1.2, solid_capstyle="butt")
            ax.plot([p5, p5], [y - 0.12, y + 0.12], color=INK, lw=1.2)
            ax.plot([p95, p95], [y - 0.12, y + 0.12], color=INK, lw=1.2)
            ax.plot(p50, y, "o", ms=5, color="white", mec=INK, mew=1.2, zorder=4)
            ax.plot(pub, y, "D", ms=6, color=ORANGE, mec="white", mew=0.8, zorder=5)
    ax1.set_yticks(range(len(names)), [labels[n] for n in reversed(names)])
    ax1.tick_params(axis="y", length=0)
    ax1.set_xlabel("retraso del disparo: $x_t$ − cambio real")
    ax2.set_xlabel(r"error de $\hat{x}$: $\hat{x}$ − cambio real")
    ax2.axvline(0, color=INK2, lw=0.9, ls=(0, (2, 2)))
    ax2.set_xlim(-60, 60)
    ax1.set_xlim(-470, 1050)
    ax1.set_ylim(-0.6, 2.6)
    ax1.axvline(0, color=INK2, lw=0.9, ls=(0, (2, 2)))
    for yy in (2, 1):
        ax1.text(-370, yy, "6 antes\ndel cambio", color=INK2, ha="left", va="center", fontsize=7,
                 linespacing=1.0)
    panel_title(ax1, "a", "¿Cuándo se dispara?")
    panel_title(ax2, "b", "¿Dónde ubica el cambio?")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], ls="", marker="o", ms=4, color=BLUE, alpha=0.5, label="200 repeticiones"),
               Line2D([], [], color=INK, lw=1.2, marker="o", ms=5, mfc="white", label="mediana y p5–p95"),
               Line2D([], [], ls="", marker="D", ms=6, color=ORANGE, mec="white", label="valor publicado")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3)
    save(fig, "fig_replicas")


def fig_false_alarms():
    warmups = [50, 100, 200, 300]
    counts = []
    for wu in warmups:
        rng = np.random.default_rng(11)
        counts.append(sum(m.find_trigger(m.simulate(0.3, 0.3, 10**9, 1500, rng), wu) is not None
                          for _ in range(200)))
    fig, ax = plt.subplots(figsize=(3.0, 2.15), constrained_layout=True)
    colors = [ORANGE if w == m.WARMUP else BLUE_L for w in warmups]
    bars = ax.bar([str(w) for w in warmups], counts, color=colors, width=0.62)
    for b, c in zip(bars, counts):
        ax.text(b.get_x() + b.get_width() / 2, c + 1.2, str(c), ha="center", va="bottom", color=INK,
                fontweight="bold")
    ax.set_xlabel("se vigila desde la observación")
    ax.set_ylabel("falsas alarmas (de 200)")
    ax.set_ylim(0, max(counts) * 1.22)
    ax.grid(axis="x", visible=False)
    ax.text(1, counts[1] + 8, "elegido", color=ORANGE, ha="center", fontsize=7.5)
    save(fig, "fig_falsas_alarmas")


def main():
    obs, res, chain = scenario_A()
    fig_trigger(obs, res)
    fig_posterior(res, chain)
    fig_replicates(replicates())
    fig_false_alarms()
    print("trigger", res["trigger"], "x_hat", res["x_hat_mcmc"], "exact", res["x_hat_exact_mean"])


if __name__ == "__main__":
    main()
