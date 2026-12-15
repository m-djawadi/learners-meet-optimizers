"""
Q-learner vs reactive optimizer (paper Section VI): does a Q-learner teach an exact optimizer to collude FROM
SCRATCH, and does the learner end up with deterrence?

P3 scratch     Firm 1 is a fresh Q-learner (epsilon from 1, beta = 4e-6). Firm 2 is an exact optimizer: it re-computes its
               dynamic-programming best response to firm 1's current greedy strategy every K periods.
P4 deterrence  Coercion index of the final learner: freeze it, let a FRESH exact optimizer reply, and measure the
               learner's long-run profit gain, from the final state and from the competitive state.
Self-play      With --selfplay, the same Q-learners also play each other (Q vs Q) from the same starting point, with the
               coercion index of the self-trained learner, for comparison.

Starting point (--init):
  calvano  Calvano et al.: Q(s, a) = payoff of price a against a uniformly random rival / (1 - delta). The greedy
           starting price is the best price against a random rival.
  flat     every Q(s, a) equal to the same average value. Ties are broken towards the LOWEST price, so the greedy
           starting price is the bottom of the grid (the analogue of the actor-critic's flat start in gaps.py).

Usage:  python src/pilot_scratch.py [--sessions 300] [--K 10000] [--delta 0.95] [--init calvano flat] [--selfplay]
"""
import argparse, os, csv, time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import calvano as cv
import novelty as nv
from pilot_coercion import br, outcome


def start_q(PI1, PI2, cfg, init):
    Q1, Q2 = cv.initial_q(PI1, PI2, cfg)
    if init == "flat":
        Q1 = np.full_like(Q1, Q1.mean()); Q2 = np.full_like(Q2, Q2.mean())
    return np.ascontiguousarray(Q1), np.ascontiguousarray(Q2)


def _chunk(args):
    seeds, K, delta, init, selfplay = args
    cfg, grid, PI1, PI2 = nv.market(delta)
    m = cfg.m
    kN, kM, _ = nv.grid_benchmarks(PI1)
    sN = kN * m + kN
    out = []
    for seed in seeds:
        Q1, _ = start_q(PI1, PI2, cfg, init)
        g1 = Q1.argmax(1)
        g2 = br(PI2, g1, cfg.delta, m, False).astype(np.int64)
        rng = np.random.default_rng(int(seed) + 7_000_000)
        s0 = int(rng.integers(0, m * m))
        s, T, conv, n_br = cv.run_vs_rival(int(seed) + 70_000_000, cfg.alpha, cfg.beta, cfg.delta, PI1, PI2, Q1, g2, m,
                                           cfg.conv_periods, 20_000_000, 1.0, s0, K, True)
        h1 = Q1.argmax(1)
        _, e = nv._evaluate(h1, g2, s, PI1, PI2, grid, cfg)
        r = dict(seed=int(seed), K=K, delta=delta, init=init, periods=T, converged=conv, n_br=n_br, **e,
                 exact=float(e["eta1"] <= nv.EXACT_TOL and e["eta2"] <= nv.EXACT_TOL))
        f2 = br(PI2, h1, cfg.delta, m, False)
        for tag, start in [("fin", s), ("nash", sN)]:
            a1, a2, p, _ = outcome(h1, f2, start, PI1, PI2, grid, cfg)
            r[f"coerce_{tag}_learner"], r[f"coerce_{tag}_replier"], r[f"coerce_{tag}_price"] = a1, a2, p
        if selfplay:
            Q1, Q2 = start_q(PI1, PI2, cfg, init)
            s, T, conv = cv.run_session(int(seed) + 30_000_000, cfg.alpha, cfg.beta, cfg.delta, PI1, PI2, Q1, Q2, m,
                                        cfg.conv_periods, 50_000_000)
            g1, g2 = cv.greedy_policies(Q1, Q2)
            _, e = nv._evaluate(g1, g2, s, PI1, PI2, grid, cfg)
            h2 = br(PI2, g1, cfg.delta, m, False)
            r.update(self_gain=e["delta_gain"], self_eta=e["eta"], self_converged=conv,
                     self_exact=float(e["eta1"] <= nv.EXACT_TOL and e["eta2"] <= nv.EXACT_TOL),
                     self_coerce_learner=outcome(g1, h2, sN, PI1, PI2, grid, cfg)[0])
        out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", type=int, default=300)
    ap.add_argument("--K", type=int, nargs="+", default=[10_000])
    ap.add_argument("--delta", type=float, nargs="+", default=[0.95])
    ap.add_argument("--init", nargs="+", default=["calvano"], choices=["calvano", "flat"])
    ap.add_argument("--selfplay", action="store_true")
    ap.add_argument("--out", default="pilot_scratch")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    t0 = time.time()
    nv._warm_up()
    combos = [(d, K, i) for d in a.delta for K in a.K for i in a.init]
    jobs = [(list(c), K, d, i, a.selfplay) for d, K, i in combos
            for c in np.array_split(np.arange(a.sessions), max(a.sessions // 5, 1))]
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for part in ex.map(_chunk, jobs):
            rows += part
    with open(os.path.join(nv.RES, a.out + ".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"\nP3/P4  Q-LEARNER vs EXACT OPTIMIZER FROM SCRATCH  ({time.time()-t0:.0f}s)")
    for d, K, i in combos:
        R = [r for r in rows if r["K"] == K and r["delta"] == d and r["init"] == i]
        f = lambda k: np.array([r[k] for r in R], float)
        print(f"  delta={d:.2f} K={K:>7} start={i:<7}: n={len(R)}, converged {f('converged').mean():.0%},"
              f" periods {f('periods').mean()/1e6:.2f}M | learner {f('d1').mean():.3f}, optimizer {f('d2').mean():.3f},"
              f" joint {f('delta_gain').mean():.3f} (joint>0.5 in {(f('delta_gain')>0.5).mean():.0%}) |"
              f" exact equilibrium {f('exact').mean():.0%}, learner exploitability {100*f('eta1').mean():.1f}%")
        print(f"            coercion index (fresh optimizer vs frozen final learner): learner"
              f" {f('coerce_fin_learner').mean():.3f} / replier {f('coerce_fin_replier').mean():.3f} from final state;"
              f" {f('coerce_nash_learner').mean():.3f} / {f('coerce_nash_replier').mean():.3f} from the competitive state")
        if a.selfplay:
            print(f"            Q vs Q from the same start: joint {f('self_gain').mean():.3f}, exploitability"
                  f" {100*f('self_eta').mean():.1f}%, exact {f('self_exact').mean():.1%}, coercion index"
                  f" {f('self_coerce_learner').mean():.3f}, converged {f('self_converged').mean():.0%}")


if __name__ == "__main__":
    main()
