"""
Equilibrium status of every reported profile under two exact tests.

  NE (cycle)  Nash equilibrium of the game that starts on the limit cycle: from every state of long-run play, no
              deviation of any length, through any states, is profitable (exploitability eta_i = 0 for both firms).
  SPE         Subgame perfection: the same holds from EVERY state, including states never reached.
              SPE implies NE (cycle); the converse fails when a strategy is sub-optimal off the path.

Because each rival strategy depends only on last period's prices, a firm's best-response problem is a Markov decision
process. Stationary one-period-memory strategies are therefore optimal among ALL strategies, and both tests are against
all deviations, not only one-period-memory ones. Values are computed exactly (value iteration, tolerance 1e-12); a test
passes when the relative gap is at most 1e-6.

Most experiments already store an all-state check (column `spe`, the one-shot deviation test at every state, which by
the one-shot deviation principle is the same SPE test). This script reads those files and re-runs, with the same seeds,
the three experiments that stored only the cycle test:

  python src/spe_check.py summary                     shares from saved files (seconds)
  python src/spe_check.py markets [--grids 15 25] [--mus 0.1 0.5] [--sessions 1000]
                                                      Q vs Q and Q vs reactive optimizer in the robustness markets
  python src/spe_check.py ac      [--sessions 1000]   actor-critic vs itself and vs reactive optimizer
  python src/spe_check.py commit  [--sessions 1000]   does the learner best-respond to the extortion rule at all states?
  python src/spe_check.py all                         everything except the 50- and 100-price markets
Outputs: results/spe_*.csv. Every re-run also reports the NE (cycle) share, which must equal the earlier files.
"""
import argparse, os, time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import calvano as cv
import novelty as nv
import paper_suite as ps
import actor_critic as acm
import gaps

RES = ps.RES
TOL = 1e-6


def gap_all(PIown, g_own, g_rival, delta, m, row):
    """Largest relative gain from the exact best response, over ALL states."""
    V = ps._policy_value(PIown, g_own, g_rival, delta, m, row, 1e-12)
    Vstar = cv._best_response_values(PIown, np.ascontiguousarray(g_rival, dtype=np.int64), delta, m, row, 1e-12).max(1)
    return float(np.max((Vstar - V) / np.abs(V)))


def status(g1, g2, s, PI1, PI2, grid, cfg):
    g1 = np.ascontiguousarray(g1, dtype=np.int64); g2 = np.ascontiguousarray(g2, dtype=np.int64)
    e, _ = ps.evaluate(g1, g2, s, PI1, PI2, grid, cfg)
    a1 = gap_all(PI1, g1, g2, cfg.delta, cfg.m, True)
    a2 = gap_all(PI2, g2, g1, cfg.delta, cfg.m, False)
    return dict(gain=e["gain"], ne=e["exact"], spe=float(a1 <= TOL and a2 <= TOL),
                br1_all=float(a1 <= TOL), br2_all=float(a2 <= TOL), gap1_all=a1, gap2_all=a2)


# ---------------------------------------------------------------------------------------------- robustness markets
def _market_chunk(args):
    m, mu, seeds, K = args
    cfg, grid, PI1, PI2 = ps.market(m, mu)
    out = []
    for seed in seeds:
        r = dict(m=m, mu=mu, seed=int(seed))
        Q1, Q2 = cv.initial_q(PI1, PI2, cfg)                       # same seeds and code path as paper_suite.grid
        s, T, conv = cv.run_session(int(seed), cfg.alpha, cfg.beta, cfg.delta, PI1, PI2, Q1, Q2, m,
                                    cfg.conv_periods, ps.MAX_PERIODS)
        r.update({f"qq_{k}": v for k, v in status(Q1.argmax(1), Q2.argmax(1), s, PI1, PI2, grid, cfg).items()})
        Q1, _ = cv.initial_q(PI1, PI2, cfg)
        g2 = ps.br(PI2, Q1.argmax(1), cfg.delta, m, False)
        s0 = int(np.random.default_rng(int(seed) + 7_000_000).integers(0, m * m))
        s, T, conv, nbr = cv.run_vs_rival(int(seed) + 70_000_000, cfg.alpha, cfg.beta, cfg.delta, PI1, PI2, Q1, g2, m,
                                          cfg.conv_periods, ps.MAX_PERIODS, 1.0, s0, K, True)
        r.update({f"qo_{k}": v for k, v in status(Q1.argmax(1), g2, s, PI1, PI2, grid, cfg).items()})
        out.append(r)
    return out


def run_markets(a):
    ps._warm_up()
    markets = [(m, 0.25) for m in a.grids] + [(15, mu) for mu in a.mus if mu != 0.25]
    path = os.path.join(RES, "spe_markets.csv")
    for m, mu in markets:
        per = 1 if m >= 50 else max(1, min(10, a.sessions // (4 * a.workers)))
        jobs = [(m, mu, list(c), a.K) for c in np.array_split(np.arange(a.sessions), max(a.sessions // per, 1))]
        rows = ps._parallel(_market_chunk, jobs, a.workers, f"SPE m={m} mu={mu}", lambda j: len(j[2]))
        rows.sort(key=lambda r: r["seed"])
        keep = [r for r in ps._read(path) if not (int(r["m"]) == m and abs(r["mu"] - mu) < 1e-9)] \
            if os.path.exists(path) else []
        ps._write(path, keep + rows)
    summary_markets()


def summary_markets():
    path = os.path.join(RES, "spe_markets.csv")
    if not os.path.exists(path):
        return
    R = ps._read(path)
    G = ps._read(os.path.join(RES, "suite_grid.csv")) if os.path.exists(os.path.join(RES, "suite_grid.csv")) else []
    print("\nROBUSTNESS MARKETS  (NE = Nash equilibrium on the limit cycle; SPE = subgame perfect)")
    print(f"  {'market':>14} {'n':>5} | {'QQ NE':>6} {'QQ SPE':>7} | {'QO NE':>6} {'QO SPE':>7} {'opt BR all':>10}"
          f" {'learner BR all':>14} | check vs suite_grid (QQ NE, QO NE, QO gain)")
    out = []
    for key in sorted({(int(r["m"]), r["mu"]) for r in R}):
        X = [r for r in R if (int(r["m"]), r["mu"]) == key]
        f = lambda k: float(np.mean([r[k] for r in X]))
        Y = [r for r in G if int(r["m"]) == key[0] and abs(r["mu"] - key[1]) < 1e-9 and int(r["seed"]) < len(X)]
        chk = (f"{np.mean([r['qq_exact'] for r in Y]):.3f}, {np.mean([r['qo_exact'] for r in Y]):.3f},"
               f" {np.mean([r['qo_gain'] for r in Y]):.3f}") if Y else "-"
        rec = dict(m=key[0], mu=key[1], sessions=len(X), qq_ne=f("qq_ne"), qq_spe=f("qq_spe"), qo_ne=f("qo_ne"),
                   qo_spe=f("qo_spe"), qo_optimizer_br_all=f("qo_br2_all"), qo_learner_br_all=f("qo_br1_all"),
                   qo_gain=f("qo_gain"))
        out.append(rec)
        print(f"  {'m=%d mu=%.2f' % key:>14} {len(X):>5} | {rec['qq_ne']:>6.1%} {rec['qq_spe']:>7.1%} |"
              f" {rec['qo_ne']:>6.1%} {rec['qo_spe']:>7.1%} {rec['qo_optimizer_br_all']:>10.1%}"
              f" {rec['qo_learner_br_all']:>14.1%} | {f('qq_ne'):.3f}, {f('qo_ne'):.3f}, {f('qo_gain'):.3f} vs {chk}")
    # keep summary rows of markets whose per-session rows are not in this copy of spe_markets.csv
    # (e.g. the 50- and 100-price markets, which were run on another machine)
    spath = os.path.join(RES, "spe_markets_summary.csv")
    done = {(r["m"], round(r["mu"], 6)) for r in out}
    old = [r for r in ps._read(spath) if (int(r["m"]), round(r["mu"], 6)) not in done] if os.path.exists(spath) else []
    for r in old:
        print(f"  {'m=%d mu=%.2f' % (int(r['m']), r['mu']):>14} {int(r['sessions']):>5} | {r['qq_ne']:>6.1%}"
              f" {r['qq_spe']:>7.1%} | {r['qo_ne']:>6.1%} {r['qo_spe']:>7.1%} {r['qo_optimizer_br_all']:>10.1%}"
              f" {r['qo_learner_br_all']:>14.1%} | (kept from the saved summary)")
    out = sorted(out + [dict(r, m=int(r["m"]), sessions=int(r["sessions"])) for r in old],
                 key=lambda r: (r["mu"] != 0.25, r["m"], r["mu"]))
    ps._write(spath, out)


# ---------------------------------------------------------------------------------------------- actor-critic
def _ac_chunk(args):
    aa, init, seeds, K = args
    cfg, grid, PI1, PI2 = ps.market()
    m = cfg.m
    tilt = init == "tilt"
    out = []
    for seed in seeds:                                              # same seeds and code path as gaps.ac
        r = dict(aa=aa, init=init, seed=int(seed))
        s0 = int(np.random.default_rng(int(seed) + 5_000_000).integers(0, m * m))
        T1, V1 = acm.init(PI1, cfg, True, tilt); T2, V2 = acm.init(PI2, cfg, False, tilt)
        s, T, conv = acm.run_ac_pair(int(seed) + 20_000_000, gaps.AC_CRITIC, aa, gaps.TAU0, cfg.beta, cfg.delta,
                                     PI1, PI2, T1, V1, T2, V2, m, cfg.conv_periods, gaps.MAXP)
        r.update({f"self_{k}": v for k, v in status(T1.argmax(1), T2.argmax(1), s, PI1, PI2, grid, cfg).items()})
        T1, V1 = acm.init(PI1, cfg, True, tilt)
        g2 = ps.br(PI2, T1.argmax(1), cfg.delta, m, False)
        s, T, conv = acm.run_ac_vs_rival(int(seed) + 21_000_000, gaps.AC_CRITIC, aa, gaps.TAU0, cfg.beta, cfg.delta,
                                         PI1, PI2, T1, V1, g2, m, cfg.conv_periods, gaps.MAXP, s0, K, True)
        r.update({f"opt_{k}": v for k, v in status(T1.argmax(1), g2, s, PI1, PI2, grid, cfg).items()})
        out.append(r)
    return out


def run_ac(a):
    ps._warm_up()
    jobs = []
    for aa in (0.15, 1.0):
        for init in ("tilt", "flat"):
            per = max(1, min(10, a.sessions // (4 * a.workers)))
            jobs += [(aa, init, list(c), a.K) for c in np.array_split(np.arange(a.sessions), max(a.sessions // per, 1))]
    rows = ps._parallel(_ac_chunk, jobs, a.workers, "SPE actor-critic", lambda j: len(j[2]))
    rows.sort(key=lambda r: (r["aa"], r["init"], r["seed"]))
    ps._write(os.path.join(RES, "spe_ac.csv"), rows)
    summary_ac()


def summary_ac():
    path = os.path.join(RES, "spe_ac.csv")
    if not os.path.exists(path):
        return
    R = ps._read(path)
    G = ps._read(os.path.join(RES, "gaps_ac.csv")) if os.path.exists(os.path.join(RES, "gaps_ac.csv")) else []
    print("\nACTOR-CRITIC  (NE = Nash equilibrium on the limit cycle; SPE = subgame perfect)")
    out = []
    for key in sorted({(r["aa"], r["init"]) for r in R}):
        X = [r for r in R if (r["aa"], r["init"]) == key]
        f = lambda k: float(np.mean([r[k] for r in X]))
        Y = [r for r in G if (r["aa"], r["init"]) == key and int(r["seed"]) < len(X)]
        chk = f"{np.mean([r['self_exact'] for r in Y]):.3f}, {np.mean([r['opt_exact'] for r in Y]):.3f}" if Y else "-"
        rec = dict(aa=key[0], init=key[1], sessions=len(X), self_ne=f("self_ne"), self_spe=f("self_spe"),
                   opt_ne=f("opt_ne"), opt_spe=f("opt_spe"), opt_learner_br_all=f("opt_br1_all"))
        out.append(rec)
        print(f"  AC rate {key[0]:g}, {'Q start' if key[1] == 'tilt' else 'flat start':<10} n={len(X)}: self NE {rec['self_ne']:.1%}"
              f" SPE {rec['self_spe']:.1%} | vs optimizer NE {rec['opt_ne']:.1%} SPE {rec['opt_spe']:.1%}"
              f" (learner BR at all states {rec['opt_learner_br_all']:.1%}) | check NE vs gaps_ac: {f('self_ne'):.3f},"
              f" {f('opt_ne'):.3f} vs {chk}")
    ps._write(os.path.join(RES, "spe_ac_summary.csv"), out)


# ---------------------------------------------------------------------------------------------- commitment
def _commit_chunk(args):
    delta, gL, seeds = args
    cfg, grid, PI1, PI2 = ps.market(delta=delta)
    m = cfg.m
    out = []
    for seed in seeds:                                              # same seeds and code path as paper_suite.commit
        Q1, _ = cv.initial_q(PI1, PI2, cfg)
        g2 = gL.copy()
        s0 = int(np.random.default_rng(int(seed) + 8_000_000).integers(0, m * m))
        s, T, conv, _ = cv.run_vs_rival(int(seed) + 80_000_000, cfg.alpha, cfg.beta, cfg.delta, PI1, PI2, Q1, g2, m,
                                        cfg.conv_periods, ps.MAX_PERIODS, 1.0, s0, 0, False)
        h1 = Q1.argmax(1).astype(np.int64)
        e, _ = ps.evaluate(h1, g2, s, PI1, PI2, grid, cfg)
        out.append(dict(delta=delta, seed=int(seed), br_cycle=float(e["eta1"] <= TOL),
                        br_all=float(gap_all(PI1, h1, g2, cfg.delta, m, True) <= TOL)))
    return out


def run_commit(a):
    ps._warm_up()
    P = np.load(os.path.join(RES, "suite_commit_policies.npz"))
    deltas = sorted(float(k.split("_")[1]) for k in P.files if k.startswith("rule_"))
    jobs = [(d, P[f"rule_{d}"], list(c)) for d in deltas
            for c in np.array_split(np.arange(a.sessions), max(a.sessions // 10, 1))]
    rows = ps._parallel(_commit_chunk, jobs, a.workers, "SPE commitment", lambda j: len(j[2]))
    ps._write(os.path.join(RES, "spe_commit.csv"), rows)
    summary_commit()


def summary_commit():
    path = os.path.join(RES, "spe_commit.csv")
    if not os.path.exists(path):
        return
    R = ps._read(path)
    print("\nPLANNING OPTIMIZER (best rule): does the learner best-respond on its path and at every state?")
    out = []
    for d in sorted({r["delta"] for r in R}):
        X = [r for r in R if r["delta"] == d]
        rec = dict(delta=d, learners=len(X), br_cycle=float(np.mean([r["br_cycle"] for r in X])),
                   br_all=float(np.mean([r["br_all"] for r in X])))
        out.append(rec)
        print(f"  delta={d:.2f}: n={len(X)}, best response on the path {rec['br_cycle']:.1%}, at every state {rec['br_all']:.1%}")
    ps._write(os.path.join(RES, "spe_commit_summary.csv"), out)


# ---------------------------------------------------------------------------------------------- saved files
def summary_saved():
    def share(path, cond=lambda r: True, cols=("nash_on_path", "spe")):
        p = os.path.join(RES, path)
        if not os.path.exists(p):
            return None
        X = [r for r in ps._read(p) if cond(r)]
        return len(X), [float(np.mean([float(r[c]) for r in X])) for c in cols]
    print("\nFROM SAVED FILES  (on-path = one-shot test of Calvano et al.; NE = Nash equilibrium on the limit cycle;"
          " SPE = subgame perfect)")
    b = share("baseline_sessions.csv", cols=("nash_on_path", "subgame_perfect"))
    if b:
        g = share("suite_grid.csv", lambda r: int(r["m"]) == 15 and abs(r["mu"] - 0.25) < 1e-9, cols=("qq_exact",))
        print(f"  Q vs Q baseline (seeds 0-999): n={b[0]}, on-path {b[1][0]:.3f}, NE {g[1][0] if g else float('nan'):.3f},"
              f" SPE {b[1][1]:.3f}")
    p = os.path.join(RES, "novelty_delta.csv")
    if os.path.exists(p):
        D = ps._read(p)
        for d in sorted({r["delta"] for r in D}):
            X = [r for r in D if r["delta"] == d]
            ne = np.mean([float(r["eta1"] <= TOL and r["eta2"] <= TOL) for r in X])
            print(f"  Q vs Q, delta={d:.2f}: n={len(X)}, on-path {np.mean([r['nash_on_path'] for r in X]):.3f},"
                  f" NE {ne:.3f}, SPE {np.mean([r['spe'] for r in X]):.3f}")
    for fn, lab in [("pilot_scratch.csv", "K"), ("pilot_scratch_delta.csv", "delta")]:
        p = os.path.join(RES, fn)
        if os.path.exists(p):
            D = ps._read(p)
            for key in sorted({r[lab] for r in D}):
                X = [r for r in D if r[lab] == key]
                print(f"  Q vs reactive optimizer ({fn}, {lab}={key:g}): n={len(X)}, NE {np.mean([r['exact'] for r in X]):.3f},"
                      f" SPE {np.mean([r['spe'] for r in X]):.3f}")
    p = os.path.join(RES, "pilot_scratch_init.csv")
    if os.path.exists(p):
        D = ps._read(p)
        for i in sorted({r["init"] for r in D}):
            X = [r for r in D if r["init"] == i]
            print(f"  Q vs reactive optimizer, start={i}: n={len(X)}, NE {np.mean([r['exact'] for r in X]):.3f},"
                  f" SPE {np.mean([r['spe'] for r in X]):.3f}; Q vs Q from the same start: NE"
                  f" {np.mean([r['self_exact'] for r in X]):.3f}")
    p = os.path.join(RES, "pilot_coercion.csv")
    if os.path.exists(p):
        D = [r for r in ps._read(p) if r["kind"] == "learned"]
        print(f"  Optimizer vs optimizer (alternating exact best responses from learned pairs): n={len(D)},"
              f" fixed point {np.mean([r['pol_status'] == 'equilibrium' for r in D]):.3f},"
              f" SPE {np.mean([float(r['pol_spe']) for r in D if r['pol_status'] == 'equilibrium']):.3f}")
    p = os.path.join(RES, "novelty_rival.csv")
    if os.path.exists(p):
        D = ps._read(p)
        for v in nv.VARIANTS:
            X = [r for r in D if r["variant"] == v]
            if X:
                ne = np.mean([float(r["eta1"] <= TOL and r["eta2"] <= TOL) for r in X])
                print(f"  Converged Q-learner vs {v:<8}: n={len(X)}, on-path {np.mean([r['nash_on_path'] for r in X]):.3f},"
                      f" NE {ne:.3f}, SPE {np.mean([r['spe'] for r in X]):.3f}")
    p = os.path.join(RES, "novelty_trajectory.csv")
    if os.path.exists(p):
        D = ps._read(p)
        k = "period" if "period" in D[0] else list(D[0].keys())[1]
        print(f"  Trajectory: largest SPE share at any checkpoint"
              f" {max(np.mean([r['spe'] for r in D if r[k] == t]) for t in {r[k] for r in D}):.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["summary", "markets", "ac", "commit", "all"])
    ap.add_argument("--grids", type=int, nargs="+", default=[15, 25])
    ap.add_argument("--mus", type=float, nargs="+", default=[0.1, 0.5])
    ap.add_argument("--sessions", type=int, default=1000)
    ap.add_argument("--K", type=int, default=10_000)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    t0 = time.time()
    if a.cmd in ("markets", "all"):
        run_markets(a)
    if a.cmd in ("ac", "all"):
        run_ac(a)
    if a.cmd in ("commit", "all"):
        run_commit(a)
    summary_saved(); summary_markets(); summary_ac(); summary_commit()
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
