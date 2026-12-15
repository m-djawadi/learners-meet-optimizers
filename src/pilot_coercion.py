"""
Optimal exploitation of frozen learners, and two optimizers (paper Sections V and VI).

Question. Learned collusive strategies are exploitable (exact best-response gain ~16%; de Moraes & De Losso 2026 report
17.5%). Does exploiting them optimally restore competition, or does the rival's optimal reply stay collusive?

P1 coercion     Freeze one converged Q-learner. Its rival plays the EXACT best response (dynamic programming over the
                225 states). Measure the long-run outcome from the learned cycle state and from the competitive
                (grid-Nash) state. Benchmarks: the same exact reply against (i) a myopic static-best-response rule
                (price leadership, no threats) and (ii) grim trigger.
P2 polishing    Alternating exact best responses ("rational polishing") starting from the learned pair. Does it reach an
                exact equilibrium, and is that equilibrium collusive? Null: the same dynamics from random strategy pairs
                and from the myopic pair.

Usage:  python src/pilot_coercion.py [--sessions 1000] [--random 300] [--workers 2]
"""
import argparse, os, csv, time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import calvano as cv
import novelty as nv

MAX_IT = 60


def br(PIown, g_rival, delta, m, own_is_row, g_cur=None):
    """Exact best-response policy; ties broken in favour of the current action (so a fixed point is detectable)."""
    Q = cv._best_response_values(PIown, g_rival, delta, m, own_is_row, 1e-11)
    best = Q.max(1)
    new = Q.argmax(1)
    if g_cur is not None:
        keep = Q[np.arange(m * m), g_cur] >= best - 1e-9 * np.abs(best)
        new = np.where(keep, g_cur, new)
    return new


def outcome(g1, g2, s0, PI1, PI2, grid, cfg):
    cyc = cv.limit_cycle(g1, g2, s0, cfg.m)
    o = cv.cycle_outcome(cyc, g1, g2, PI1, PI2, grid, cfg.m)
    return cv.profit_gain(o["pi1"], cfg), cv.profit_gain(o["pi2"], cfg), (o["p1"] + o["p2"]) / 2, cyc


def polish(g1, g2, s0, PI1, PI2, grid, cfg):
    m, d = cfg.m, cfg.delta
    seen = {}
    for it in range(MAX_IT):
        key = g1.tobytes() + g2.tobytes()
        if key in seen:
            return dict(status="cycle", iters=it)
        seen[key] = it
        n2 = br(PI2, g1, d, m, False, g2)
        n1 = br(PI1, n2, d, m, True, g1)
        if (n1 == g1).all() and (n2 == g2).all():
            d1, d2, p, cyc = outcome(g1, g2, s0, PI1, PI2, grid, cfg)
            eq = cv.equilibrium_check(g1, g2, cyc, PI1, PI2, d, m)
            return dict(status="equilibrium", iters=it, d1=d1, d2=d2, gain=(d1 + d2) / 2, price=p,
                        eta=max(eq["opt_dev_gain_1"], eq["opt_dev_gain_2"]), spe=eq["subgame_perfect"])
        g1, g2 = n1, n2
    return dict(status="no fixed point", iters=MAX_IT)


def _chunk(args):
    seeds, kind = args
    cfg, grid, PI1, PI2 = nv.market()
    m = cfg.m
    kN, kM, _ = nv.grid_benchmarks(PI1)
    sN = kN * m + kN
    out = []
    for seed in seeds:
        if kind == "learned":
            Q1, Q2, s, T, conv = nv._converged_session(int(seed), cfg, PI1, PI2)
            g1, g2 = cv.greedy_policies(Q1, Q2)
            cyc, base = nv._evaluate(g1, g2, s, PI1, PI2, grid, cfg)
            s0 = cyc[0]
            r = dict(kind=kind, seed=int(seed), base_gain=base["delta_gain"], base_eta=base["eta"])
            # P1: exact reply to each frozen learner (firm 2 replies to g1, firm 1 replies to g2), two start states
            h2 = br(PI2, g1, cfg.delta, m, False)
            h1 = br(PI1, g2, cfg.delta, m, True)
            for tag, start in [("cyc", s0), ("nash", sN)]:
                a1, a2, p, _ = outcome(g1, h2, start, PI1, PI2, grid, cfg)       # learner = firm 1
                b1, b2, q, _ = outcome(h1, g2, start, PI1, PI2, grid, cfg)       # learner = firm 2
                r[f"coerce_{tag}_learner"] = (a1 + b2) / 2
                r[f"coerce_{tag}_replier"] = (a2 + b1) / 2
                r[f"coerce_{tag}_price"] = (p + q) / 2
            r["learner_base"] = base["delta_gain"]
        else:
            rng = np.random.default_rng(int(seed) + 9_000_000)
            if kind == "random":
                g1, g2 = rng.integers(0, m, m * m), rng.integers(0, m, m * m)
            else:  # myopic pair: static best response to the rival's last price
                g1 = np.array([int(PI1[:, s % m].argmax()) for s in range(m * m)])
                g2 = np.array([int(PI2[s // m, :].argmax()) for s in range(m * m)])
            s0 = int(rng.integers(0, m * m))
            r = dict(kind=kind, seed=int(seed))
        pol = polish(g1.astype(np.int64), g2.astype(np.int64), s0, PI1, PI2, grid, cfg)
        r.update({f"pol_{k}": v for k, v in pol.items()})
        out.append(r)
    return out


def benchmarks():
    """Exact reply against non-learned rules: myopic static BR (leadership benchmark) and grim trigger."""
    cfg, grid, PI1, PI2 = nv.market()
    m = cfg.m
    kN, kM, _ = nv.grid_benchmarks(PI1)
    myo1 = np.array([int(PI1[:, s % m].argmax()) for s in range(m * m)])
    grim1 = np.full(m * m, kN); grim1[kM * m + kM] = kM
    res = {}
    for name, g1, start in [("myopic rule", myo1, kN * m + kN), ("grim trigger", grim1, kM * m + kM),
                            ("always Nash", np.full(m * m, kN), kN * m + kN)]:
        h2 = br(PI2, g1, cfg.delta, m, False)
        d1, d2, p, _ = outcome(g1, h2, start, PI1, PI2, grid, cfg)
        res[name] = (d1, d2, p)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", type=int, default=1000)
    ap.add_argument("--random", type=int, default=300)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    t0 = time.time()
    nv._warm_up()
    jobs = [(list(c), "learned") for c in np.array_split(np.arange(a.sessions), max(a.sessions // 10, 1))]
    jobs += [(list(c), "random") for c in np.array_split(np.arange(a.random), max(a.random // 10, 1))]
    jobs += [([0], "myopic")]
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for part in ex.map(_chunk, jobs):
            rows += part
    keys = sorted({k for r in rows for k in r})
    os.makedirs(nv.RES, exist_ok=True)
    with open(os.path.join(nv.RES, "pilot_coercion.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)

    L = [r for r in rows if r["kind"] == "learned"]
    f = lambda k, rs=L: np.array([r[k] for r in rs if k in r], float)
    print(f"\nP1  EXACT REPLY TO A FROZEN LEARNED STRATEGY   ({len(L)} converged sessions, {time.time()-t0:.0f}s)")
    print(f"    learned pair before replacement : gain {f('base_gain').mean():.3f}, exploitability {100*f('base_eta').mean():.1f}%")
    for tag, lab in [("cyc", "from the learned cycle state"), ("nash", "from the competitive state")]:
        lr, rp, pr = f(f"coerce_{tag}_learner"), f(f"coerce_{tag}_replier"), f(f"coerce_{tag}_price")
        print(f"    {lab:<31}: learner {lr.mean():.3f}, optimal replier {rp.mean():.3f}, avg price {pr.mean():.3f};"
              f" replier gain>0.5 in {(rp > 0.5).mean():.0%}, joint gain>0.5 in {(((lr + rp) / 2) > 0.5).mean():.0%},"
              f" replier undercuts to <0.1 in {(rp < 0.1).mean():.0%}")
    print("    benchmarks (exact reply to a fixed rule): " + "; ".join(
        f"{k}: rule {v[0]:.3f}, replier {v[1]:.3f}, price {v[2]:.3f}" for k, v in benchmarks().items()))
    print(f"\nP2  RATIONAL POLISHING (alternating exact best responses, max {MAX_IT} rounds)")
    for kind in ["learned", "random", "myopic"]:
        R = [r for r in rows if r["kind"] == kind]
        st = [r["pol_status"] for r in R]
        E = [r for r in R if r["pol_status"] == "equilibrium"]
        line = f"    from {kind:<8} pairs (n={len(R)}): equilibrium {st.count('equilibrium')/len(R):.0%}, cycle {st.count('cycle')/len(R):.0%}"
        if E:
            g = np.array([r["pol_gain"] for r in E])
            line += (f" | at the equilibrium: gain {g.mean():.3f} (median {np.median(g):.3f}), gain>0.5 in {(g>0.5).mean():.0%},"
                     f" max exploitability {max(r['pol_eta'] for r in E):.1e}, SPE {np.mean([r['pol_spe'] for r in E]):.0%},"
                     f" rounds {np.mean([r['pol_iters'] for r in E]):.1f}")
        print(line)
    if any(r["pol_status"] == "equilibrium" for r in L):
        E = [r for r in L if r["pol_status"] == "equilibrium"]
        print(f"    learned -> equilibrium: gain before {np.mean([r['base_gain'] for r in E]):.3f}, after {np.mean([r['pol_gain'] for r in E]):.3f}")


if __name__ == "__main__":
    main()
