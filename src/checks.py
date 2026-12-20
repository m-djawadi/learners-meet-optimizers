"""Supporting checks used in Sections V, VII and IX of the paper.

  python src/checks.py sce      self-confirming condition (Eq. sce) applied to RANDOM policy pairs (how demanding is the test?)
  python src/checks.py grid     algorithm-choice game at delta = 0.95 on wider price grids (xi = 0.1, 0.5, 1)
  python src/checks.py grim     one-period-memory grim rule (never leaves the minmax price) against the constant-path bound U(delta)
  python src/checks.py floor    undervaluation implied by greedy play alone (from results/revision_beliefs.csv)
  python src/checks.py all

Writes results/checks_sce.csv, checks_grid.csv and checks_grim.csv. Fixed seeds.
"""
import argparse
import csv
import os

import numpy as np

import calvano as cv
import revision as rv

D = 0.95


def write(name, rows):
    with open(os.path.join(rv.RES, f"checks_{name}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def market_xi(xi):
    cfg = cv.Config(delta=D, xi=xi)
    grid, PI, _ = cv.build_market(cfg)
    return cfg, grid, PI


# ---------------------------------------------------------------------------------------------------- sce
def sce_margin(g1, g2, s, PI, m, d):
    """Smallest (V - best deviation followed by minmax forever) / V over the limit cycle and both firms."""
    v = PI.max(0).min()                                              # pure minmax profit
    cyc = rv._cycle(g1, g2, int(s), m)
    a, b = g1[cyc], g2[(cyc % m) * m + cyc // m]
    n, worst = len(cyc), np.inf
    for own, riv in ((a, b), (b, a)):
        pi = PI[own, riv]
        V = np.array([(d ** np.arange(n) * np.roll(pi, -q)).sum() for q in range(n)]) / (1 - d ** n)
        for q in range(n):
            dev = np.delete(PI[:, riv[q]], own[q]).max() + d / (1 - d) * v
            worst = min(worst, (V[q] - dev) / V[q])
    return worst


def run_sce(a):
    cfg, _, PI = market_xi(0.1)
    m, rng, rows = cfg.m, np.random.default_rng(20261219), []
    for k in range(a.pairs):
        g1, g2 = rng.integers(0, m, m * m), rng.integers(0, m, m * m)
        rows.append(dict(pair=k, sce_margin=sce_margin(g1, g2, rng.integers(m * m), PI, m, D)))
    write("sce", rows)
    x = np.array([r["sce_margin"] for r in rows])
    print(f"SCE  random policy pairs satisfying the condition: {(x >= 0).mean():.1%} of {len(x)}")


# ---------------------------------------------------------------------------------------------------- grid
def best_rules(cfg, grid, PI):
    """Every match-punish-exit rule with the highest leader gain against an exact best response (mean over all starts)."""
    m, out, c_ = cfg.m, [], []
    for aa in range(m):                                              # Proposition 3 gives every candidate; score is checked below
        for b in range(m):
            c = PI[b, aa]; Da = np.delete(PI[:, aa], b).max()
            for k in range(m):
                if k == aa:
                    continue
                for e in range(m):
                    r = PI[e, k]; Dk = np.delete(PI[:, k], e).max()
                    if (1 + D) * c >= Da + D * r and (1 - D) * r + D * c >= Dk:
                        c_.append((PI[aa, b], aa, b, k, e))
    best = max(x[0] for x in c_)
    for L, *r in c_:
        if L > best - 1e-12:
            g = rv.rule(*r, m); f = rv._br(rv._flip(g, m), PI, D, m)
            if abs(rv.all_starts(g, f, PI, grid, cfg)["d1"] - rv.gain(best, cfg)) < 1e-6:
                out.append(tuple(r))
    return out


def _grid_chunk(job):
    xi, rule, seeds = job
    cfg, grid, PI = market_xi(xi); m = cfg.m; out = []
    plan = rv.rule(*rule, m)
    for k in seeds:
        g1, g2, s, t, ok, *_ = rv.session(k + 40_000_000, rv.QLEARN, cfg, PI)
        q = rv.outcome(g1, g2, s, PI, grid, cfg)[0]
        f1, f2, done = g1.copy(), g2.copy(), False
        for _ in range(60):
            n2 = rv._br(rv._flip(f1, m), PI, D, m); n1 = rv._br(rv._flip(n2, m), PI, D, m)
            done = np.array_equal(n1, f1) and np.array_equal(n2, f2); f1, f2 = n1, n2
            if done:
                break
        r = rv.outcome(f1, f2, s, PI, grid, cfg)[0]
        h1, h2, s, t, ok2, *_ = rv.session(k + 41_000_000, rv.READS, cfg, PI)
        u = rv.outcome(h1, h2, s, PI, grid, cfg)[0]
        p1, p2, s, t, ok3, *_ = rv.session(k + 42_000_000, rv.FIXED, cfg, PI, g2=plan)
        w = rv.outcome(p1, p2, s, PI, grid, cfg)[0]
        out.append(((q["d1"] + q["d2"]) / 2, (r["d1"] + r["d2"]) / 2 if done else np.nan, u["d1"], u["d2"], w["d1"], w["d2"], float(ok and ok2 and ok3)))
    return out


def run_grid(a):
    rv.warm_up(); rows = []
    for xi in (0.1, 0.5, 1.0):
        cfg, grid, PI = market_xi(xi); rules = best_rules(cfg, grid, PI)
        O = np.array(rv.pmap(_grid_chunk, [(xi, rules[0], c) for c in rv.chunks(a.sessions, a.workers)], a.workers, f"xi={xi}"))
        QQ, RR, QR, RQ, QP, PQ, conv = np.nanmean(O, 0)
        for ru in rules:                                             # tied rules differ only in what two planners do to each other
            P = rv.rule(*ru, cfg.m); R = rv._br(rv._flip(P, cfg.m), PI, D, cfg.m)
            pp, rp = rv.all_starts(P, P, PI, grid, cfg), rv.all_starts(R, P, PI, grid, cfg)
            A = np.array([[QQ, QR, QP], [RQ, RR, rp["d1"]], [PQ, rp["d2"], (pp["d1"] + pp["d2"]) / 2]])
            E = [x for x, ess in rv.symmetric_equilibria(A) if ess]
            for x in E:
                rows.append(dict(xi=xi, grid_low=grid[0], grid_high=grid[-1], rule="-".join(map(str, ru)), converged=conv, QQ=QQ, QR=QR, QP=QP, RQ=RQ,
                                 RR=RR, RP=rp["d1"], PQ=PQ, PR=rp["d2"], PP=A[2, 2], n_ess=len(E), ess_Q=x[0], ess_R=x[1], ess_P=x[2], ess_gain=x @ A @ x))
    write("grid", rows)
    for r in rows:
        print(f"GRID xi={r['xi']} rule {r['rule']:>10} conv {r['converged']:.3f} QQ {r['QQ']:.3f} RQ {r['RQ']:.3f} PQ {r['PQ']:.3f} QP {r['QP']:.3f} PP {r['PP']:.3f} "
              f"| {r['n_ess']} ESS: Q {r['ess_Q']:.3f} R {r['ess_R']:.3f} P {r['ess_P']:.3f} gain {r['ess_gain']:.3f}")


# ---------------------------------------------------------------------------------------------------- grim
def run_grim(a):
    rows = []
    for d in (0.4, 0.5, 0.65, 0.8, 0.9, 0.95):
        cfg, grid, PI, _ = rv.market(d); m = cfg.m
        Dm = PI.max(0); v, k = Dm.min(), int(Dm.argmin())
        W = np.where(PI >= (1 - d) * Dm[None, :] + d * v - 1e-12, PI.T, -np.inf)      # W[b, a]: leader profit if (b, a) is feasible
        b, aa = (int(x) for x in np.unravel_index(W.argmax(), W.shape))
        own, riv = np.arange(m * m) // m, np.arange(m * m) % m
        g = np.full(m * m, aa, np.int64); g[(own == aa) & (riv != b)] = k; g[own == k] = k
        f = rv._br(rv._flip(g, m), PI, d, m)
        rows.append(dict(delta=d, a=aa, b=b, k=k, U=rv.gain(W.max(), cfg), from_target=rv.outcome(g, f, aa * m + b, PI, grid, cfg)[0]["d1"],
                         mean_all_starts=rv.all_starts(g, f, PI, grid, cfg)["d1"]))
        print("GRIM", {x: round(y, 4) for x, y in rows[-1].items()})
    write("grim", rows)


# ---------------------------------------------------------------------------------------------------- floor
def run_floor(a):
    R = [r for r in rv.read("beliefs") if r["deviations"] > 0]
    g = np.array([r["deviation_gain"] for r in R]); e = -np.array([r["off_path_error"] for r in R])
    fl = 1 - 1 / (1 + g)                                             # Q(z, b) <= Q(z, g(z)) = V(z) and true value = (1 + gain) V(z)
    print(f"FLOOR undervaluation median {np.median(e):.1%}; implied by greedy play with exact on-path values {np.median(fl):.1%}; median excess {np.median(e - fl):.1%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["sce", "grid", "grim", "floor", "all"])
    ap.add_argument("--pairs", type=int, default=10_000); ap.add_argument("--sessions", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    for c, f in (("sce", run_sce), ("floor", run_floor), ("grim", run_grim), ("grid", run_grid)):
        if a.cmd in (c, "all"):
            f(a)
