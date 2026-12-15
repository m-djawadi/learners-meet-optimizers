"""
Equilibrium-audit experiments (paper Section V). Each one targets something Calvano et al. (2020) and the closest
recent paper (de Moraes & De Losso, arXiv 2610.21867, Oct 2026) do not report.

  N1 validate    Does the exploitability test recognise a real equilibrium? Grim-trigger strategies on the price grid
                 (collude at the joint-profit price, revert forever to the grid Nash price) are a subgame-perfect
                 equilibrium exactly when delta >= delta*. The test should return exploitability 0 above delta* and
                 > 0 below it, while the learned strategies stay exploitable. No learning; runs in seconds.

  N2 delta       Discount-factor sweep. Calvano et al. report only the profit gain as delta falls (their Fig. 3). We add,
                 for every delta: exploitability, the share of sessions that are Nash on path, and the largest profit
                 gain ANY pure-strategy equilibrium with constant symmetric prices could sustain (an upper bound from the
                 minmax punishment) - so we can ask whether learned prices exceed what equilibrium allows.

  N3 rival       Heterogeneous algorithms (Calvano et al. call for this explicitly; they also claim "very little scope
                 for exploiting the algorithms, no matter how smart the opponent is"). Starting from the converged
                 collusive sessions, firm 2 is replaced by a different kind of firm while firm 1 keeps Q-learning:
                   control  : firm 2 also keeps Q-learning (same as the extension's control)
                   frozen   : firm 2 keeps its learned strategy but stops learning
                   myopic   : firm 2 always plays the static best response to firm 1's last price
                   commit   : firm 2 computes the exact best response to firm 1 once and commits to it
                   BR@conv  : firm 2 re-computes its exact best response every time firm 1's strategy settles
                   BR/1e5, BR/1e4 : firm 2 re-computes its exact best response every 100,000 / 10,000 periods
                 A run that converges with a sophisticated firm 2 ends in a mutual best-response pair, i.e. a genuine
                 equilibrium (in one-period-memory strategies) - so we learn whether equilibrium play here is
                 collusive or competitive, and who earns what.

  N4 trajectory  Exploitability and equilibrium status DURING learning (Calvano et al. check them only at the end).
                 Learning is paused every 100,000 periods to measure profit gain, exploitability and the on-path test.

Usage
  python src/novelty.py validate                      (seconds)
  python src/novelty.py delta      [--sessions 1000]  (~13 min on 2 cores, ~4 min on 8)
  python src/novelty.py rival      [--sessions 1000]  (~5 min on 2 cores)
  python src/novelty.py trajectory [--sessions 1000]  (~3 min on 2 cores)
  python src/novelty.py all                          (all four, then figures)
  python src/novelty.py figures | summary
  add --workers N to set the number of processes.

Outputs: results/novelty_<name>.csv (+ _summary.csv) and figures/N1..N4 (PDF + PNG, IEEE column width).
"""
import argparse, os, csv, time
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import calvano as cv

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
RES, FIG = os.path.join(HERE, "results"), os.path.join(HERE, "figures")
DELTAS = [0.0, 0.15, 0.3, 0.35, 0.4, 0.45, 0.5, 0.65, 0.8, 0.9, 0.95]
VARIANTS = ["control", "frozen", "myopic", "commit", "BR@conv", "BR/1e5", "BR/1e4"]
EPS0, MAX_RIVAL, CHECK_EVERY, MAX_TRAJ = 0.1, 10_000_000, 100_000, 6_000_000


# ============================================================================================ helpers
def market(delta=0.95):
    cfg = cv.Config(delta=delta)
    grid, PI1, PI2 = cv.build_market(cfg)
    return cfg, grid, PI1, PI2


def grid_benchmarks(PI1):
    """Pure Nash equilibria of the discretised stage game, joint-profit price index, and the pure minmax value."""
    m = PI1.shape[0]
    ne = [k for k in range(m) if PI1[:, k].argmax() == k]          # symmetric pure NE (PI2 = PI1.T)
    kN = min(ne, key=lambda k: PI1[k, k])                            # worst symmetric NE = harshest Nash reversion
    kM = int(np.argmax([PI1[k, k] for k in range(m)]))
    vmin = min(PI1[:, b].max() for b in range(m))                    # rival picks b, firm best-responds
    return kN, kM, vmin


def sustainable_gain(delta, PI1, cfg, punish_value):
    """Largest profit gain of a constant symmetric grid price p_k that survives the best one-shot deviation when the
    deviator is held to `punish_value` per period afterwards:  pi_k/(1-d) >= pi_dev_k + d*punish/(1-d)."""
    b, best = cfg.benchmarks, -np.inf
    for k in range(PI1.shape[0]):
        pk, pdev = PI1[k, k], PI1[:, k].max()
        if delta >= 1 or pk >= (1 - delta) * pdev + delta * punish_value - 1e-12:
            best = max(best, (pk - b["pi_nash"]) / (b["pi_mono"] - b["pi_nash"]))
    return best


EXACT_TOL = 1e-6


def _exact_eq(r):
    """Strict test: neither firm can gain by ANY change of strategy (exact dynamic-programming best response on path).
    Calvano et al.'s test (nash_on_path) only rules out one-period deviations with the own learned strategy as
    continuation, which is weaker when the learned strategy is sub-optimal off path."""
    return float(r["eta1"] <= EXACT_TOL and r["eta2"] <= EXACT_TOL)


def _ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return (x.mean(), 1.96 * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else (np.nan, np.nan)


def _write(name, rows):
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, f"novelty_{name}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def _read(name):
    with open(os.path.join(RES, f"novelty_{name}.csv")) as f:
        rows = list(csv.DictReader(f))
    def conv(v):
        if v in ("True", "False"):
            return v == "True"
        try:
            return float(v)
        except ValueError:
            return v                     # text columns (variant, strategy)
    return [{k: conv(v) for k, v in r.items()} for r in rows]


def _parallel(fn, jobs, workers, desc, unit_count):
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex, \
            tqdm(total=sum(unit_count(j) for j in jobs), desc=desc, unit="session", dynamic_ncols=True, smoothing=0.05) as bar:
        futs = {ex.submit(fn, j): unit_count(j) for j in jobs}
        for f in as_completed(futs):
            rows += f.result(); bar.update(futs[f])
    return rows


def _warm_up():
    cfg, grid, PI1, PI2 = market()
    Q1, Q2 = cv.initial_q(PI1, PI2, cfg)
    cv.run_session(0, 0.15, 1e-3, 0.95, PI1, PI2, Q1, Q2, cfg.m, 100, 10_000)
    cv.resume_session(0, 0.15, 1e-3, 0.95, PI1, PI2, Q1, Q2, cfg.m, 100, 10_000, 0.1, 0, True, True)
    g2 = Q2.argmax(1).copy()
    cv.run_vs_rival(0, 0.15, 1e-3, 0.95, PI1, PI2, Q1, g2, cfg.m, 100, 10_000, 0.1, 0, 1000, True)
    cv._best_response_values(PI1, g2, 0.95, cfg.m, True, 1e-6)


def _converged_session(seed, cfg, PI1, PI2):
    Q1, Q2 = cv.initial_q(PI1, PI2, cfg)
    s, T, conv = cv.run_session(seed, cfg.alpha, cfg.beta, cfg.delta, PI1, PI2, Q1, Q2, cfg.m, cfg.conv_periods,
                                cfg.max_periods)
    return Q1, Q2, s, T, conv


def _evaluate(g1, g2, s, PI1, PI2, grid, cfg):
    cyc = cv.limit_cycle(g1, g2, s, cfg.m)
    o = cv.cycle_outcome(cyc, g1, g2, PI1, PI2, grid, cfg.m)
    eq = cv.equilibrium_check(g1, g2, cyc, PI1, PI2, cfg.delta, cfg.m)
    d1, d2 = cv.profit_gain(o["pi1"], cfg), cv.profit_gain(o["pi2"], cfg)
    return cyc, dict(d1=d1, d2=d2, delta_gain=(d1 + d2) / 2, p1=o["p1"], p2=o["p2"], cycle=o["length"],
                     eta1=eq["opt_dev_gain_1"], eta2=eq["opt_dev_gain_2"], eta=eq["opt_dev_gain"],
                     nash_on_path=eq["nash_on_path"], spe=eq["subgame_perfect"])


# ============================================================================================ N1 validate
def validate(a=None):
    cfg, grid, PI1, PI2 = market()
    kN, kM, vmin = grid_benchmarks(PI1)
    m = cfg.m
    pdev = PI1[:, kM].max()
    d_star_nr = (pdev - PI1[kM, kM]) / (pdev - PI1[kN, kN])
    d_star_mm = (pdev - PI1[kM, kM]) / (pdev - vmin)
    grim = np.full(m * m, kN); grim[kM * m + kM] = kM
    nash = np.full(m * m, kN)
    rows = []
    for d in np.round(np.arange(0.0, 0.991, 0.01), 2):
        c = cv.Config(delta=float(d)); cv.build_market(c)
        for name, g in [("grim trigger", grim), ("always grid-Nash", nash)]:
            s0 = kM * m + kM if name == "grim trigger" else kN * m + kN
            cyc = cv.limit_cycle(g, g, s0, m)
            eq = cv.equilibrium_check(g, g, cyc, PI1, PI2, float(d), m)
            o = cv.cycle_outcome(cyc, g, g, PI1, PI2, grid, m)
            rows.append(dict(strategy=name, delta=d, profit_gain=cv.profit_gain(o["pi1"], c), eta=eq["opt_dev_gain"],
                             nash_on_path=eq["nash_on_path"], spe=eq["subgame_perfect"]))
    _write("validate", rows)
    print(f"Grid: worst symmetric stage NE price {grid[kN]:.4f}, joint-profit price {grid[kM]:.4f}, "
          f"best deviation price {grid[PI1[:, kM].argmax()]:.4f}")
    print(f"Grim trigger threshold on the grid: delta* = {d_star_nr:.4f} (Nash reversion); "
          f"any pure SPE needs delta >= {d_star_mm:.4f} (minmax bound)")
    g = [r for r in rows if r["strategy"] == "grim trigger"]
    above = [r for r in g if r["delta"] >= d_star_nr]; below = [r for r in g if r["delta"] < d_star_nr]
    print(f"Grim trigger, delta >= delta*: SPE in {np.mean([r['spe'] for r in above]):.0%} of delta values, "
          f"max exploitability {max(r['eta'] for r in above):.2e}")
    print(f"Grim trigger, delta <  delta*: SPE in {np.mean([r['spe'] for r in below]):.0%}, "
          f"min exploitability {min(r['eta'] for r in below):.3f}")
    n = [r for r in rows if r["strategy"] == "always grid-Nash"]
    print(f"Always grid-Nash: SPE at {np.mean([r['spe'] for r in n]):.0%} of delta values, "
          f"max exploitability {max(r['eta'] for r in n):.2e}")
    return dict(d_star_nr=d_star_nr, d_star_mm=d_star_mm)


# ============================================================================================ N2 delta sweep
def _delta_chunk(args):
    delta, seeds = args
    cfg, grid, PI1, PI2 = market(delta)
    out = []
    for seed in seeds:
        Q1, Q2, s, T, conv = _converged_session(int(seed), cfg, PI1, PI2)
        g1, g2 = cv.greedy_policies(Q1, Q2)
        cyc, e = _evaluate(g1, g2, s, PI1, PI2, grid, cfg)
        _, _, dev = cv.deviation_analysis(g1, g2, cyc, PI1, delta, cfg.m)
        out.append(dict(delta=delta, seed=int(seed), periods=T, converged=conv, undercut_gain=dev, **e))
    return out


def run_delta(a):
    _warm_up()
    jobs = []
    for i, d in enumerate(DELTAS):
        seeds = 5_000_000 + 100_000 * i + np.arange(a.sessions)
        jobs += [(d, list(c)) for c in np.array_split(seeds, max(a.sessions // 10, 1))]
    rows = _parallel(_delta_chunk, jobs, a.workers, "N2 delta", lambda j: len(j[1]))
    rows.sort(key=lambda r: (r["delta"], r["seed"]))
    _write("delta", rows)
    summary_delta()


def summary_delta():
    rows = _read("delta")
    cfg, grid, PI1, PI2 = market()
    kN, kM, vmin = grid_benchmarks(PI1)
    out = []
    print(f"\n{'delta':>6}{'Delta':>8}{'+/-':>7}{'max eq. Delta':>15}{'share above':>13}{'expl. %':>9}{'on-path':>12}"
          f"{'exact eq.':>11}{'undercut unprof.':>18}")
    for d in sorted({r["delta"] for r in rows}):
        sel = [r for r in rows if r["delta"] == d]
        g = np.array([r["delta_gain"] for r in sel])
        bound = sustainable_gain(d, PI1, cfg, vmin)
        nr = sustainable_gain(d, PI1, cfg, PI1[kN, kN])
        m_, h_ = _ci(g)
        rec = dict(delta=d, sessions=len(sel), profit_gain=m_, profit_gain_ci95=h_,
                   max_gain_any_pure_spe=bound, max_gain_nash_reversion=nr,
                   share_above_spe_bound=float((g > bound + 1e-9).mean()),
                   exploitability_pct=100 * _ci([r["eta"] for r in sel])[0],
                   exploitability_ci95_pct=100 * _ci([r["eta"] for r in sel])[1],
                   share_nash_on_path=np.mean([r["nash_on_path"] for r in sel]),
                   share_exact_equilibrium=np.mean([_exact_eq(r) for r in sel]),
                   share_spe=np.mean([r["spe"] for r in sel]),
                   share_undercut_unprofitable=np.mean([r["undercut_gain"] < 0 for r in sel]),
                   converged=np.mean([r["converged"] for r in sel]))
        out.append(rec)
        print(f"{d:>6.2f}{m_:>8.3f}{h_:>7.3f}{bound:>15.3f}{rec['share_above_spe_bound']:>13.2f}"
              f"{rec['exploitability_pct']:>9.1f}{rec['share_nash_on_path']:>12.2f}{rec['share_exact_equilibrium']:>11.3f}"
              f"{rec['share_undercut_unprofitable']:>18.2f}")
    _write("delta_summary", out)


# ============================================================================================ N3 heterogeneous rival
def _rival_chunk(args):
    seeds, variants = args
    cfg, grid, PI1, PI2 = market()
    m = cfg.m
    myopic = np.array([int(PI2[s // m, :].argmax()) for s in range(m * m)])   # static BR to firm 1's last price
    out = []
    for seed in seeds:
        Q1, Q2, s, T, conv = _converged_session(int(seed), cfg, PI1, PI2)
        g1, g2 = cv.greedy_policies(Q1, Q2)
        cyc, base = _evaluate(g1, g2, s, PI1, PI2, grid, cfg)
        s = cyc[0]
        for k, v in enumerate(variants):
            QA = Q1.copy()
            rseed = int(seed) + 60_000_000 + 1_000_000 * k
            n_br = 0
            if v == "control":
                QB = Q2.copy()
                s2, T2, c2 = cv.resume_session(rseed, cfg.alpha, cfg.beta, cfg.delta, PI1, PI2, QA, QB, m,
                                               cfg.conv_periods, MAX_RIVAL, EPS0, s, True, True)
                h1, h2 = cv.greedy_policies(QA, QB)
            else:
                if v == "frozen":
                    h2 = g2.copy()
                elif v == "myopic":
                    h2 = myopic.copy()
                else:                                                   # all sophisticated variants start at exact BR
                    h2 = cv._best_response_values(PI2, g1, cfg.delta, m, False, 1e-10).argmax(axis=1)
                recompute = v in ("BR@conv", "BR/1e5", "BR/1e4")
                K = {"BR@conv": 0, "BR/1e5": 100_000, "BR/1e4": 10_000}.get(v, 0)
                s2, T2, c2, n_br = cv.run_vs_rival(rseed, cfg.alpha, cfg.beta, cfg.delta, PI1, PI2, QA, h2, m,
                                                   cfg.conv_periods, MAX_RIVAL, EPS0, s, K, recompute)
                h1 = QA.argmax(axis=1)
            _, e = _evaluate(h1, h2, s2, PI1, PI2, grid, cfg)
            out.append(dict(seed=int(seed), variant=v, base_d1=base["d1"], base_d2=base["d2"],
                            periods=T2, converged=c2, n_br=n_br, **e))
    return out


def run_rival(a):
    _warm_up()
    seeds = np.arange(a.sessions)                    # same seeds as run.py baseline -> same converged sessions
    jobs = [(list(c), VARIANTS) for c in np.array_split(seeds, max(a.sessions // 5, 1))]
    rows = _parallel(_rival_chunk, jobs, a.workers, "N3 rival", lambda j: len(j[0]))
    rows.sort(key=lambda r: (VARIANTS.index(r["variant"]), r["seed"]))
    _write("rival", rows)
    summary_rival()


def summary_rival():
    rows = _read("rival")
    out = []
    base = [r for r in rows if r["variant"] == VARIANTS[0]]
    b1, b2 = _ci([r["base_d1"] for r in base])[0], _ci([r["base_d2"] for r in base])[0]
    print(f"\nLearned (both Q-learners, before the switch): learner {b1:.3f}, rival {b2:.3f}")
    print(f"{'firm 2 becomes':<10}{'learner D1':>12}{'rival D2':>10}{'both D':>9}{'p1':>7}{'p2':>7}{'conv':>7}"
          f"{'NE path':>9}{'exact eq':>10}{'D | exact':>11}{'learner expl%':>15}{'#BR':>7}")
    for v in VARIANTS:
        sel = [r for r in rows if r["variant"] == v]
        if not sel:
            continue
        rec = dict(variant=v, sessions=len(sel))
        for k in ("d1", "d2", "delta_gain", "p1", "p2"):
            rec[k], rec[k + "_ci95"] = _ci([r[k] for r in sel])
        rec["learner_exploitability_pct"] = 100 * _ci([r["eta1"] for r in sel])[0]
        rec["converged"] = np.mean([r["converged"] for r in sel])
        rec["share_nash_on_path"] = np.mean([r["nash_on_path"] for r in sel])
        ex = np.array([_exact_eq(r) for r in sel], bool)
        rec["share_exact_equilibrium"] = ex.mean()
        rec["delta_gain_in_exact_eq"] = np.mean([r["delta_gain"] for r, e in zip(sel, ex) if e]) if ex.any() else np.nan
        rec["share_rival_beats_learner"] = np.mean([r["d2"] > r["d1"] for r in sel])
        rec["mean_br_computations"] = np.mean([r["n_br"] for r in sel])
        rec["periods_mean"] = np.mean([r["periods"] for r in sel])
        out.append(rec)
        print(f"{v:<10}{rec['d1']:>12.3f}{rec['d2']:>10.3f}{rec['delta_gain']:>9.3f}{rec['p1']:>7.3f}{rec['p2']:>7.3f}"
              f"{rec['converged']:>7.2f}{rec['share_nash_on_path']:>9.2f}{rec['share_exact_equilibrium']:>10.3f}"
              f"{rec['delta_gain_in_exact_eq']:>11.3f}{rec['learner_exploitability_pct']:>15.1f}"
              f"{rec['mean_br_computations']:>7.0f}")
    _write("rival_summary", out)


# ============================================================================================ N4 trajectory
def _traj_chunk(args):
    seeds, = args
    cfg, grid, PI1, PI2 = market()
    m = cfg.m
    out = []
    for seed in seeds:
        Q1, Q2 = cv.initial_q(PI1, PI2, cfg)
        rng = np.random.default_rng(int(seed))
        s, t, k = int(rng.integers(m * m)), 0, 0
        while t < MAX_TRAJ:
            eps_now = float(np.exp(-cfg.beta * t))
            s, T, conv = cv.resume_session(int(seed) * 1000 + k, cfg.alpha, cfg.beta, cfg.delta, PI1, PI2, Q1, Q2, m,
                                           CHECK_EVERY, CHECK_EVERY, eps_now, s, True, True)
            t += T; k += 1
            g1, g2 = cv.greedy_policies(Q1, Q2)
            _, e = _evaluate(g1, g2, s, PI1, PI2, grid, cfg)
            out.append(dict(seed=int(seed), period=t, epsilon=float(np.exp(-cfg.beta * t)), stable_chunk=conv, **e))
            if conv:
                break
    return out


def run_trajectory(a):
    _warm_up()
    seeds = 9_000_000 + np.arange(a.sessions)
    jobs = [(list(c),) for c in np.array_split(seeds, max(a.sessions // 2, 1))]
    rows = _parallel(_traj_chunk, jobs, a.workers, "N4 trajectory", lambda j: len(j[0]))
    rows.sort(key=lambda r: (r["seed"], r["period"]))
    _write("trajectory", rows)
    summary_trajectory()


def _traj_matrix(rows, key):
    """Sessions x checkpoints matrix; after a session converges its last value is carried forward.
    key: column name, or a function of the row."""
    get = key if callable(key) else (lambda r: float(r[key]))
    seeds = sorted({r["seed"] for r in rows})
    tmax = max(r["period"] for r in rows)
    ticks = np.arange(CHECK_EVERY, tmax + CHECK_EVERY, CHECK_EVERY)
    M = np.full((len(seeds), len(ticks)), np.nan)
    for i, sd in enumerate(seeds):
        rs = [r for r in rows if r["seed"] == sd]
        vals = {int(round(r["period"] / CHECK_EVERY)): get(r) for r in rs}
        last = np.nan
        for j in range(len(ticks)):
            if j + 1 in vals:
                last = vals[j + 1]
            M[i, j] = last
    return ticks, M


def summary_trajectory():
    rows = _read("trajectory")
    ticks, D = _traj_matrix(rows, "delta_gain")
    _, E = _traj_matrix(rows, "eta")
    _, N = _traj_matrix(rows, "nash_on_path")
    _, X = _traj_matrix(rows, _exact_eq)
    out = []
    print(f"\n{'period (M)':>10}{'epsilon':>9}{'Delta med':>11}{'expl.% med':>12}{'on-path':>12}{'exact eq.':>11}")
    for j, t in enumerate(ticks):
        rec = dict(period=t, epsilon=float(np.exp(-4e-6 * t)), profit_gain_median=np.nanmedian(D[:, j]),
                   profit_gain_q25=np.nanpercentile(D[:, j], 25), profit_gain_q75=np.nanpercentile(D[:, j], 75),
                   exploitability_median_pct=100 * np.nanmedian(E[:, j]),
                   exploitability_q25_pct=100 * np.nanpercentile(E[:, j], 25),
                   exploitability_q75_pct=100 * np.nanpercentile(E[:, j], 75),
                   share_nash_on_path=np.nanmean(N[:, j]), share_exact_equilibrium=np.nanmean(X[:, j]))
        out.append(rec)
        if j % 3 == 0 or j == len(ticks) - 1:
            print(f"{t / 1e6:>10.1f}{rec['epsilon']:>9.3f}{rec['profit_gain_median']:>11.3f}"
                  f"{rec['exploitability_median_pct']:>12.1f}{rec['share_nash_on_path']:>12.2f}"
                  f"{rec['share_exact_equilibrium']:>11.3f}")
    _write("trajectory_summary", out)


# ============================================================================================ figures
def figures(a=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import figures as fg
    C, INK, INK2 = fg.C, fg.INK, fg.INK2
    os.makedirs(FIG, exist_ok=True)
    cfg, grid, PI1, PI2 = market()
    kN, kM, vmin = grid_benchmarks(PI1)
    pdev = PI1[:, kM].max()
    d_nr = (pdev - PI1[kM, kM]) / (pdev - PI1[kN, kN])

    if os.path.exists(os.path.join(RES, "novelty_validate.csv")):
        rows = _read("validate")
        fig, ax = plt.subplots(figsize=(fg.W1, 2.0))
        g = [r for r in rows if r["strategy"] == "grim trigger"]
        ax.plot([r["delta"] for r in g], [100 * r["eta"] for r in g], color=C[0], label="grim trigger (exact SPE above $\\delta^*$)")
        n = [r for r in rows if r["strategy"] == "always grid-Nash"]
        ax.plot([r["delta"] for r in n], [100 * r["eta"] for r in n], color=C[2], ls="--", label="always Nash (SPE for all $\\delta$)")
        if os.path.exists(os.path.join(RES, "baseline_sessions.csv")):
            with open(os.path.join(RES, "baseline_sessions.csv")) as f:
                eg = [float(r["opt_dev_gain"]) for r in csv.DictReader(f)]
            m_, h_ = _ci(eg)
            ax.errorbar([0.95], [100 * m_], yerr=[100 * h_], fmt="o", ms=4, color=C[1], capsize=2,
                        label="learned Q-strategies, $\\delta=0.95$")
        ax.axvline(d_nr, color=INK2, lw=0.8, ls=":")
        ax.annotate(f"$\\delta^*$ = {d_nr:.3f}", (d_nr, 0.92), xycoords=("data", "axes fraction"), xytext=(4, 0),
                    textcoords="offset points", fontsize=6.5, color=INK2)
        ax.set(xlabel=r"discount factor $\delta$", ylabel=r"exploitability $\eta$ (%)",
               title="Validating the exploitability test")
        ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.42), fontsize=6)
        fg._save(fig, FIG, "N1_validation")

    if os.path.exists(os.path.join(RES, "novelty_delta_summary.csv")):
        S = _read("delta_summary")
        d = [r["delta"] for r in S]
        fig, axs = plt.subplots(1, 3, figsize=(fg.W2, 2.0))
        axs[0].errorbar(d, [r["profit_gain"] for r in S], yerr=[r["profit_gain_ci95"] for r in S], fmt="-o", ms=3,
                        color=C[0], capsize=2, label="learned")
        axs[0].plot(d, [max(r["max_gain_nash_reversion"], 0) for r in S], "-", color=C[1], lw=1.1,
                    label="SPE (grim trigger)")
        axs[0].plot(d, [max(r["max_gain_any_pure_spe"], 0) for r in S], ":", color=C[1], lw=1.1,
                    label="bound, any pure SPE")
        axs[0].set(xlabel=r"$\delta$", ylabel=r"profit gain $\Delta$", title="Collusion vs. what equilibrium allows")
        axs[0].legend(loc="upper right", fontsize=5.5)
        axs[0].set_ylim(-0.05, 1.5)
        axs[0].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        axs[1].errorbar(d, [r["exploitability_pct"] for r in S], yerr=[r["exploitability_ci95_pct"] for r in S],
                        fmt="-o", ms=3, color=C[3], capsize=2)
        axs[1].set(xlabel=r"$\delta$", ylabel=r"exploitability $\eta$ (%)", title="Distance from a best response")
        axs[2].plot(d, [r["share_nash_on_path"] for r in S], "-o", ms=3, color=C[2], label="on-path test (Calvano et al.)")
        axs[2].plot(d, [r["share_exact_equilibrium"] for r in S], "-^", ms=3, color=C[1], label="NE on the cycle")
        axs[2].plot(d, [r["share_undercut_unprofitable"] for r in S], "-s", ms=3, color=C[0], mfc="white",
                    label="one-period undercut unprofitable")
        axs[2].set(xlabel=r"$\delta$", ylabel="share of sessions", ylim=(-0.03, 1.5), title="Equilibrium tests")
        axs[2].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        axs[2].legend(loc="upper left", fontsize=5.5)
        for ax in axs:
            ax.axvline(d_nr, color=INK2, lw=0.8, ls=":")
        fg._save(fig, FIG, "N2_discount_factor")

    if os.path.exists(os.path.join(RES, "novelty_rival_summary.csv")):
        S = _read("rival_summary")
        rows = _read("rival")
        labels = {"control": "Q-learner\n(control)", "frozen": "frozen\nlearned", "myopic": "myopic\nBR",
                  "commit": "exact BR,\ncommitted", "BR@conv": "exact BR\nat conv.", "BR/1e5": "exact BR\nevery 1e5",
                  "BR/1e4": "exact BR\nevery 1e4"}
        x = np.arange(len(S))
        fig, axs = plt.subplots(1, 2, figsize=(fg.W2, 2.2), gridspec_kw=dict(width_ratios=[2.2, 1]))
        axs[0].bar(x - 0.18, [r["d1"] for r in S], 0.34, yerr=[r["d1_ci95"] for r in S], color=C[0], capsize=2,
                   error_kw=dict(lw=0.7), label="firm 1: Q-learner")
        axs[0].bar(x + 0.18, [r["d2"] for r in S], 0.34, yerr=[r["d2_ci95"] for r in S], color=C[1], capsize=2,
                   error_kw=dict(lw=0.7), label="firm 2: rival type")
        b = _ci([r["base_d1"] for r in rows if r["variant"] == S[0]["variant"]])[0]
        axs[0].axhline(b, color=INK2, lw=0.8, ls="--", label="both Q-learners, before switch")
        axs[0].axhline(0, color=INK, lw=0.7)
        axs[0].set_xticks(x, [labels[r["variant"]] for r in S], fontsize=6)
        axs[0].set(ylabel=r"profit gain $\Delta_i$", title="Q-learner against different rivals")
        axs[0].legend(loc="upper left", fontsize=5.8, ncol=3)
        axs[0].set_ylim(min(-0.1, min(r["d1"] for r in S) - 0.1), max(1.5, max(r["d2"] for r in S) + 0.25))
        axs[1].bar(x - 0.2, [r["share_nash_on_path"] for r in S], 0.38, color=C[2], label="on-path test")
        axs[1].bar(x + 0.2, [r["share_exact_equilibrium"] for r in S], 0.38, color=C[1], label="NE on the cycle")
        axs[1].legend(loc="upper left", fontsize=5.8)
        axs[1].set_xticks(x, [r["variant"] for r in S], fontsize=5.8, rotation=50, ha="right")
        axs[1].set(ylabel="share of sessions", ylim=(0, 1.15), title="Equilibrium tests")
        axs[1].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        fg._save(fig, FIG, "N3_heterogeneous_rival")

    if os.path.exists(os.path.join(RES, "novelty_trajectory_summary.csv")):
        S = _read("trajectory_summary")
        t = np.array([r["period"] for r in S]) / 1e6
        fig, axs = plt.subplots(1, 3, figsize=(fg.W2, 1.9))
        axs[0].plot(t, [r["profit_gain_median"] for r in S], color=C[0])
        axs[0].fill_between(t, [r["profit_gain_q25"] for r in S], [r["profit_gain_q75"] for r in S], color=C[0], alpha=0.18, lw=0)
        axs[0].set(xlabel="period (millions)", ylabel=r"profit gain $\Delta$", title="Collusion during learning")
        axs[1].plot(t, [r["exploitability_median_pct"] for r in S], color=C[3])
        axs[1].fill_between(t, [r["exploitability_q25_pct"] for r in S], [r["exploitability_q75_pct"] for r in S],
                            color=C[3], alpha=0.18, lw=0)
        axs[1].set(xlabel="period (millions)", ylabel=r"exploitability $\eta$ (%)", title="Distance from best response")
        axs[2].plot(t, [r["share_nash_on_path"] for r in S], color=C[2], label="on-path test")
        axs[2].plot(t, [r["share_exact_equilibrium"] for r in S], color=C[1], label="NE on the cycle")
        axs[2].legend(loc="upper left", fontsize=5.8)
        axs[2].set(xlabel="period (millions)", ylabel="share of sessions", ylim=(0, 1), title="Equilibrium play")
        for ax in axs:
            ax.set_xlim(0, t.max())
        fg._save(fig, FIG, "N4_trajectory")


def summary(a=None):
    for name, fn in [("validate", None), ("delta_summary", summary_delta), ("rival", summary_rival),
                     ("trajectory", summary_trajectory)]:
        if name == "validate" and os.path.exists(os.path.join(RES, "novelty_validate.csv")):
            validate()
        elif fn and os.path.exists(os.path.join(RES, f"novelty_{name.split('_')[0]}.csv")):
            fn()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, default in [("delta", 1000), ("rival", 1000), ("trajectory", 1000), ("all", None)]:
        p = sub.add_parser(name)
        if default:
            p.add_argument("--sessions", type=int, default=default)
        p.add_argument("--workers", type=int, default=os.cpu_count())
    sub.add_parser("validate"); sub.add_parser("figures"); sub.add_parser("summary")
    a = ap.parse_args()
    if a.cmd == "all":
        t0 = time.time()
        validate()
        for fn, n in [(run_delta, 1000), (run_rival, 1000), (run_trajectory, 1000)]:
            a.sessions = n; fn(a)
        figures(); print(f"\nall done in {(time.time() - t0) / 60:.1f} min")
    else:
        {"validate": validate, "delta": run_delta, "rival": run_rival, "trajectory": run_trajectory,
         "figures": figures, "summary": summary}[a.cmd](a)
