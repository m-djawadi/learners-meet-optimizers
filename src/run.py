"""
Replication driver for Calvano et al. (2020). Three commands:

  python src/run.py baseline [--sessions 1000] [--workers 8]
      1,000 sessions at the baseline (alpha = 0.15, beta = 4e-6). Writes
      results/baseline_sessions.csv   one row per session (convergence, limit cycle, prices, profit gain, equilibrium check)
      results/baseline_paths.npz       impulse-response price paths per session, shape (sessions, 2 scenarios, 2 firms, T):
                                       scenario 0 = firm 1 deviates at tau = 0, scenario 1 = no deviation
      results/table_I_replication.csv  the paper's Table I (frequency, profit gain, equilibrium, Q-loss by cycle length)

  python src/run.py grid [--n-alpha 10 --n-beta 10 --sessions 100] [--workers 8]
      Profit gain over an (alpha, beta) grid, alpha in [0.025, 0.25], beta in (0, 2e-5].
      The paper's heat map uses a 100 x 100 grid with 1,000 sessions per point: pass
      --n-alpha 100 --n-beta 100 --sessions 1000 (that is 10 million sessions: a cluster job, not a laptop job).
      Writes results/grid.csv (one row per grid point).

  python src/run.py figures
      Builds figures/ (PDF for the IEEE report + PNG) from whatever results exist.

Every run is reproducible: session k at grid point g uses seed 1_000_003 * g + k.
"""
import argparse, os, time, csv
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import calvano as cv

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
RES, FIG = os.path.join(HERE, "results"), os.path.join(HERE, "figures")
HORIZON = 15


# ---------------------------------------------------------------- workers
def _work(args):
    """Run a chunk of sessions at one (alpha, beta). Returns per-session records and impulse paths."""
    alpha, beta, seeds, analyse = args
    cfg = cv.Config(alpha=alpha, beta=beta)
    grid, PI1, PI2 = cv.build_market(cfg)
    Q10, Q20 = cv.initial_q(PI1, PI2, cfg)
    m = cfg.m
    rows, paths = [], []
    for seed in seeds:
        Q1, Q2 = Q10.copy(), Q20.copy()
        s, T, conv = cv.run_session(seed, alpha, beta, cfg.delta, PI1, PI2, Q1, Q2, m,
                                    cfg.conv_periods, cfg.max_periods)
        g1, g2 = cv.greedy_policies(Q1, Q2)
        cyc = cv.limit_cycle(g1, g2, s, m)
        out = cv.cycle_outcome(cyc, g1, g2, PI1, PI2, grid, m)
        rec = dict(seed=seed, alpha=alpha, beta=beta, periods=T, converged=conv, cycle_length=out["length"],
                   p1=out["p1"], p2=out["p2"], pi1=out["pi1"], pi2=out["pi2"],
                   delta1=cv.profit_gain(out["pi1"], cfg), delta2=cv.profit_gain(out["pi2"], cfg))
        rec["profit_gain"] = (rec["delta1"] + rec["delta2"]) / 2
        if analyse:
            rec.update(cv.equilibrium_check(g1, g2, cyc, PI1, PI2, cfg.delta, m))
            dev, base, gain = cv.deviation_analysis(g1, g2, cyc, PI1, cfg.delta, m, HORIZON)
            rec["deviation_gain"] = gain           # exact discounted gain of the one-period deviation (<0 = unprofitable)
            # prices averaged over the states of the limit cycle (one observation per session, as in the paper)
            paths.append(np.stack([grid[dev].mean(axis=0), grid[base].mean(axis=0)]))   # (2 scenarios, 2 firms, T)
        rows.append(rec)
    return rows, paths


def _parallel(jobs, workers, desc="sessions"):
    """Run chunks in parallel; the progress bar counts sessions (not chunks) and shows the ETA."""
    rows, paths = [], []
    total = sum(len(j[2]) for j in jobs)
    with ProcessPoolExecutor(max_workers=workers) as ex, \
            tqdm(total=total, desc=desc, unit="session", dynamic_ncols=True, smoothing=0.05) as bar:
        futs = {ex.submit(_work, j): len(j[2]) for j in jobs}
        for f in as_completed(futs):
            r, p = f.result()
            rows += r; paths += p
            bar.update(futs[f])
    return rows, paths


def _write_csv(path, rows):
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)


def _warm_up():
    """Compile the numba kernels once in the parent so workers load them from cache."""
    cfg = cv.Config()
    grid, PI1, PI2 = cv.build_market(cfg)
    Q1, Q2 = cv.initial_q(PI1, PI2, cfg)
    cv.run_session(0, 0.15, 1e-3, 0.95, PI1, PI2, Q1, Q2, cfg.m, 100, 10_000)
    cv._best_response_values(PI1, Q2.argmax(1), 0.95, cfg.m, True, 1e-6)


# ---------------------------------------------------------------- commands
def baseline(a):
    os.makedirs(RES, exist_ok=True)
    _warm_up()
    seeds = np.arange(a.sessions)
    chunks = np.array_split(seeds, max(a.sessions // 10, a.workers * 4, 1))
    jobs = [(0.15, 4e-6, [int(s) for s in c], True) for c in chunks if len(c)]
    print(f"Baseline: {a.sessions} sessions on {a.workers} workers")
    rows, paths = _parallel(jobs, a.workers, desc="baseline")
    order = np.argsort([r["seed"] for r in rows])
    rows = [rows[i] for i in order]; paths = np.array([paths[i] for i in order])
    _write_csv(os.path.join(RES, "baseline_sessions.csv"), rows)
    np.savez_compressed(os.path.join(RES, "baseline_paths.npz"), paths=paths, horizon=HORIZON)
    summarise(rows, os.path.join(RES, "table_I_replication.csv"))


def summarise(rows, path=None):
    """Console summary + a replication of the paper's Table I (by limit-cycle length)."""
    cfg = cv.Config(); cv.build_market(cfg); b = cfg.benchmarks
    col = lambda k: np.array([r[k] for r in rows], dtype=float)
    g, T, L = col("profit_gain"), col("periods"), col("cycle_length")
    print(f"Nash price {b['p_nash']:.4f}  monopoly price {b['p_mono']:.4f}  "
          f"Nash profit {b['pi_nash']:.4f}  monopoly profit {b['pi_mono']:.4f}")
    print(f"converged: {col('converged').mean():.1%} | periods to converge: mean {T.mean():,.0f}, median {np.median(T):,.0f}")
    print(f"profit gain Delta: mean {g.mean():.3f}  sd {g.std():.3f}  median {np.median(g):.3f}  "
          f"[p5, p95] = [{np.percentile(g, 5):.3f}, {np.percentile(g, 95):.3f}]")
    if "nash_on_path" not in rows[0]:
        return
    print(f"deviation to the static best response unprofitable in {(col('deviation_gain') < 0).mean():.1%} of sessions")
    print(f"exact optimal response vs learned strategy: average gain {col('opt_dev_gain').mean():.1%} (on path)")
    groups = {"All": L > 0, "1": L == 1, "2": L == 2, ">=3": L >= 3}
    table = []
    for name, sel in groups.items():
        if not sel.any():
            continue
        table.append(dict(cycle_length=name, frequency=sel.mean(), profit_gain=g[sel].mean(),
                          nash_on_path=col("nash_on_path")[sel].mean(), subgame_perfect=col("subgame_perfect")[sel].mean(),
                          q_loss_on_path=col("q_loss_on_path")[sel].mean(), q_loss_all_states=col("q_loss_all")[sel].mean()))
    print("\nTable I replication (by limit-cycle length)")
    print(f"{'cycle':<7}{'freq':>7}{'Delta':>8}{'on-path':>12}{'SPE':>7}{'Q-loss path':>13}{'Q-loss all':>12}")
    for t in table:
        print(f"{t['cycle_length']:<7}{t['frequency']:>7.3f}{t['profit_gain']:>8.3f}{t['nash_on_path']:>12.3f}"
              f"{t['subgame_perfect']:>7.3f}{t['q_loss_on_path']:>13.4f}{t['q_loss_all_states']:>12.4f}")
    if path:
        _write_csv(path, table)


def grid(a):
    os.makedirs(RES, exist_ok=True)
    _warm_up()
    alphas = np.linspace(0.025, 0.25, a.n_alpha)
    betas = np.linspace(2e-5 / a.n_beta, 2e-5, a.n_beta)
    jobs, gid = [], 0
    for al in alphas:
        for be in betas:
            seeds = 1_000_003 * (gid + 1) + np.arange(a.sessions)
            for c in np.array_split(seeds, max(1, a.sessions // 25)):
                jobs.append((float(al), float(be), [int(s) for s in c], False))
            gid += 1
    print(f"Grid: {a.n_alpha} x {a.n_beta} points x {a.sessions} sessions = {len(alphas) * len(betas) * a.sessions:,} sessions")
    rows, _ = _parallel(jobs, a.workers, desc="grid")
    out = []
    for al in alphas:
        for be in betas:
            sel = [r for r in rows if r["alpha"] == al and r["beta"] == be]
            g = np.array([r["profit_gain"] for r in sel])
            out.append(dict(alpha=al, beta=be, sessions=len(sel), profit_gain_mean=g.mean(), profit_gain_sd=g.std(),
                            converged_share=np.mean([r["converged"] for r in sel]),
                            periods_mean=np.mean([r["periods"] for r in sel]),
                            p_mean=np.mean([(r["p1"] + r["p2"]) / 2 for r in sel])))
    _write_csv(os.path.join(RES, "grid.csv"), out)
    print(f"Wrote {os.path.join(RES, 'grid.csv')}")


def figures(a):
    import figures as fg
    fg.make_all(RES, FIG)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("baseline"); b.add_argument("--sessions", type=int, default=1000)
    b.add_argument("--workers", type=int, default=os.cpu_count())
    g = sub.add_parser("grid"); g.add_argument("--n-alpha", type=int, default=10)
    g.add_argument("--n-beta", type=int, default=10); g.add_argument("--sessions", type=int, default=100)
    g.add_argument("--workers", type=int, default=os.cpu_count())
    sub.add_parser("figures")
    args = ap.parse_args()
    {"baseline": baseline, "grid": grid, "figures": figures}[args.cmd](args)
