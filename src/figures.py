"""Figures for the Calvano et al. (2020) replication, sized for an IEEE two-column paper (3.5 in single column).
Each figure is saved as PDF (for LaTeX) and PNG. Called by `python src/run.py figures`."""
import os, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import calvano as cv

C = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6"]
INK, INK2, RULE = "#0b0b0b", "#52514e", "#c3c2b7"
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": RULE,
                     "axes.grid": True, "grid.color": "#ebeae6", "grid.linewidth": 0.5, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 7.5, "axes.titlesize": 8, "axes.titleweight": "bold",
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "lines.linewidth": 1.3, "legend.frameon": False, "legend.fontsize": 6.5,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
W1 = 3.5   # IEEE single column width (in)
W2 = 7.16  # IEEE double column width (in)


def _read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def _save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=300)
    plt.close(fig)
    print("  wrote", name)


def make_all(res, out):
    os.makedirs(out, exist_ok=True)
    cfg = cv.Config(); cv.build_market(cfg); b = cfg.benchmarks
    base = os.path.join(res, "baseline_sessions.csv")
    if os.path.exists(base):
        rows = _read(base)
        col = lambda k: np.array([float(r[k]) if r[k] not in ("True", "False") else r[k] == "True" for r in rows])

        # D1: distribution of the profit gain
        g = col("profit_gain")
        fig, ax = plt.subplots(figsize=(W1, 2.0))
        ax.hist(g, bins=np.linspace(0, 1.05, 43), color=C[0], edgecolor="white", linewidth=0.4)
        ax.axvline(g.mean(), color=INK, lw=1, ls="--")
        ax.annotate(f"mean {g.mean():.3f}", (g.mean(), ax.get_ylim()[1] * 0.92), xytext=(-4, 0),
                    textcoords="offset points", ha="right", color=INK, fontsize=7)
        ax.set(xlabel=r"profit gain $\Delta$ (0 = Nash, 1 = monopoly)", ylabel="sessions",
               title=f"Profit gain across {len(g):,} sessions")
        _save(fig, out, "D1_profit_gain_hist")

        # D2: average impulse response (paper's Figure 4)
        npz = np.load(os.path.join(res, "baseline_paths.npz"))
        P, H = npz["paths"], int(npz["horizon"])          # (sessions, scenario, firm, T)
        tau = np.arange(-1, H + 1)
        fig, ax = plt.subplots(figsize=(W1, 2.2))
        for f, (col_, lab) in enumerate([(C[0], "firm 1 (deviates at $\\tau=0$)"), (C[1], "firm 2")]):
            mean = P[:, 0, f].mean(0); se = P[:, 0, f].std(0) / np.sqrt(len(P))
            ax.plot(tau, mean, "-o", ms=2.5, color=col_, label=lab)
            ax.fill_between(tau, mean - 1.96 * se, mean + 1.96 * se, color=col_, alpha=0.18, lw=0)
        ax.plot(tau, P[:, 1, 0].mean(0), color=INK2, lw=0.8, ls=":", label="no deviation")
        for v, lab, ls in [(b["p_nash"], "Nash", "--"), (b["p_mono"], "monopoly", "-.")]:
            ax.axhline(v, color=INK2, lw=0.7, ls=ls)
            ax.annotate(lab, (H, v), xytext=(0, 2), textcoords="offset points", ha="right", color=INK2, fontsize=6.5)
        ax.axvline(0, color=RULE, lw=0.8)
        ax.set(xlabel=r"period $\tau$ relative to the deviation", ylabel="price",
               title="Average impulse response (95% CI)")
        ax.legend(loc="lower right", ncol=1)
        _save(fig, out, "D2_impulse_response")

        # D3: equilibrium quality - how far learned strategies are from exact best responses
        gain = col("opt_dev_gain") * 100
        dev = col("deviation_gain") * 100
        fig, ax = plt.subplots(1, 2, figsize=(W1 * 2.05, 2.0), gridspec_kw=dict(wspace=0.3))
        ax[0].hist(dev, bins=40, color=C[2], edgecolor="white", linewidth=0.4)
        ax[0].axvline(0, color=INK, lw=0.8)
        ax[0].set(xlabel="gain from one-period deviation to static BR (%)", ylabel="sessions",
                  title=f"(a) One-period undercut: unprofitable in {(dev < 0).mean():.0%}")
        ax[1].hist(gain, bins=40, color=C[3], edgecolor="white", linewidth=0.4)
        ax[1].set(xlabel="gain from the exact optimal response (%)", ylabel="sessions",
                  title=f"(b) Exact best response: +{gain.mean():.1f}% on average")
        _save(fig, out, "D3_deviation_gains")

        # D4: Table I as a figure - frequency and equilibrium play by cycle length
        L = col("cycle_length"); ne = col("nash_on_path")
        groups = [("1", L == 1), ("2", L == 2), ("$\\geq$3", L >= 3)]
        fig, ax = plt.subplots(figsize=(W1, 1.9))
        x = np.arange(3)
        ax.bar(x - 0.18, [s.mean() for _, s in groups], 0.34, color=C[0], label="share of sessions")
        ax.bar(x + 0.18, [ne[s].mean() if s.any() else 0 for _, s in groups], 0.34, color=C[1],
               label="Nash on path (within group)")
        ax.set_xticks(x, [n for n, _ in groups])
        ax.set(xlabel="length of the limit cycle", ylabel="share", ylim=(0, 1), title="Limit cycles and equilibrium play")
        ax.legend(loc="upper right")
        _save(fig, out, "D4_cycles_equilibrium")

    gpath = os.path.join(res, "grid.csv")
    if os.path.exists(gpath):
        rows = _read(gpath)
        A = np.array(sorted({float(r["alpha"]) for r in rows})); B = np.array(sorted({float(r["beta"]) for r in rows}))
        Z = np.full((len(A), len(B)), np.nan)
        for r in rows:
            Z[np.searchsorted(A, float(r["alpha"])), np.searchsorted(B, float(r["beta"]))] = float(r["profit_gain_mean"])
        fig, ax = plt.subplots(figsize=(W1, 2.6))
        im = ax.pcolormesh(B * 1e5, A, Z, cmap="Blues", shading="nearest", vmin=np.nanmin(Z), vmax=np.nanmax(Z))
        ax.plot(0.4, 0.15, "x", color=C[1], ms=6, mew=1.5)
        ax.annotate("baseline", (0.4, 0.15), xytext=(4, 4), textcoords="offset points", color=C[1], fontsize=7)
        ax.set(xlabel=r"$\beta \times 10^{5}$", ylabel=r"$\alpha$", title=r"Average profit gain $\Delta$ over the grid")
        ax.grid(False)
        cb = fig.colorbar(im, ax=ax, pad=0.02); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=6.5)
        _save(fig, out, "D5_grid_heatmap")
