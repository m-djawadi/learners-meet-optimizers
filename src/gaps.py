"""
Commitment theory and the actor-critic learner (paper Sections VII and VIII).

T  theory   When a learner complies with a simple "match-or-punish" commitment, and how far down it can be pushed.
            Leader (firm 2) commits; follower (firm 1) best-responds. With c = piF(b,a) the follower's payoff at the
            target, D(y) = max_x piF(x,y), vF = min_y D(y) its pure minmax:
              Prop. 1 (any commitment, constant outcome): c >= (1-d) D(a) + d vF. The leader's payoff is at most
                      U(d) = max piL(b,a) over pairs meeting this constraint, attained by grim extortion (full memory).
              Prop. 2 (one-period memory, rule "a if the follower's last price was b, else k"): with
                      r = piF(b,k), Da = max_{x!=b} piF(x,a), Dk = max_{x!=b} piF(x,k),
                      (IC) complying is optimal from the target iff  c >= (1-d) Da + d max{(1-d) r + d c, Dk},
                      (R)  when (IC) holds, a deviating follower returns iff (1-d) r + d c >= Dk.
                      Under (R), (IC) is (1+d) c >= Da + d r, so a returning follower gets at least (Da + d r)/(1 + d)
                      (and at least Dk when r <= Dk); with full memory, grim extortion approaches vF as d -> 1.
            This script computes U(d), the best rule under (IC) and under (IC)+(R) for d = 0, 0.01, ..., 0.99, checks
            Prop. 2 against exact best responses for EVERY rule at several d, and compares with the exhaustive and
            annealed searches of paper_suite.py. Optional --xi widens the price range (Calvano's xi) to show how the
            top of the grid limits extortion.

E  exit     Rules that also use the leader's OWN last price. The rules above look only at the follower's last price.
            With the leader's own last price as a record of punishment, the follower can be asked to leave
            punishment at a price e that differs from the target b ("match, punish, exit" rule E(a,b,k,e)):
              leader charged a and follower charged b -> a;   leader charged a, follower anything else -> k;
              leader charged k and follower charged e -> a;   leader charged k, follower anything else -> k;
              any other previous leader price -> a.
            All 15 x 15 x 14 x 15 = 47,250 rules are scored with the follower's exact best response (leader objective:
            long-run profit gain averaged over all 225 starting states) for d = 0, 0.01, ..., 0.99, and the best rule at
            the experimental discount factors is played against 1,000 fresh Q-learners. A two-period cycle example at
            d = 0.4 shows that a commitment with a non-constant path can beat the constant-path bound U(d).
            Proposition 2 holds for E(a,b,k,e) with r = piF(e,k) and Dk = max_{x!=e} piF(x,k); it is checked against
            exact best responses for every exit rule at several d.

A  ac       A policy-based learner: tabular softmax actor-critic (actor_critic.py). For actor learning rates 0.15 and 1.0
            and two starting points (the Q-learner's starting price, or flat preferences), 1,000 sessions each:
              self    actor-critic vs actor-critic
              opt     actor-critic vs reactive exact optimizer (re-optimizes every K periods)
              rule    actor-critic vs the planning optimizer's best rule at delta = 0.95
            plus the coercion index of the self-play and optimizer-trained learners.

Usage
  python src/gaps.py theory [--xi 0.1 0.5 1.0]           (about a minute)
  python src/gaps.py exit   [--sessions 1000]              (a few minutes)
  python src/gaps.py ac     [--sessions 1000] [--aa 0.15 1.0] [--inits tilt flat] [--K 10000]
  python src/gaps.py all | summary | figures
Outputs: results/gaps_theory.csv, results/gaps_theory_check.csv, results/gaps_exit.csv, results/gaps_exit_validate.csv
         (+ _summary), results/gaps_ac.csv (+ _summary), figures/T1_*, A1_*.
"""
import argparse, os, time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import calvano as cv
import novelty as nv
import paper_suite as ps
import actor_critic as acm

RES, FIG = ps.RES, ps.FIG
AC_CRITIC, TAU0 = 0.15, 1.0
MAXP = 50_000_000


# ============================================================================================ theory
def market_xi(delta, xi=0.1, m=15):
    cfg = cv.Config(delta=delta, xi=xi, m=m)
    grid, PI1, PI2 = cv.build_market(cfg)
    return cfg, grid, PI1, PI2


def _rule_terms(PI1, a, b, k):
    m = PI1.shape[0]
    mask = np.arange(m) != b
    return PI1[b, a], PI1[b, k], PI1[mask, a].max(), PI1[mask, k].max()


def ic_ok(PI1, a, b, k, d):
    c, r, Da, Dk = _rule_terms(PI1, a, b, k)
    return c >= (1 - d) * Da + d * max((1 - d) * r + d * c, Dk) - 1e-12


def r_ok(PI1, a, b, k, d):
    c, r, Da, Dk = _rule_terms(PI1, a, b, k)
    return (1 - d) * r + d * c >= Dk - 1e-12


def solve(PI1, PI2, d):
    """Returns the grim bound and the best one-period-memory rules (IC only, IC + R) as (leader payoff, (a, b, k))."""
    m = PI1.shape[0]
    D = PI1.max(axis=0)
    vF = D.min(); kstar = int(D.argmin())
    grim = (-np.inf, None)
    for a in range(m):
        for b in range(m):
            if PI1[b, a] >= (1 - d) * D[a] + d * vF - 1e-12 and PI2[b, a] > grim[0]:
                grim = (PI2[b, a], (a, b, kstar))
    ic, icr = (-np.inf, None), (-np.inf, None)
    for a in range(m):
        for b in range(m):
            for k in range(m):
                if PI2[b, a] <= icr[0] and PI2[b, a] <= ic[0]:
                    continue
                if ic_ok(PI1, a, b, k, d):
                    if PI2[b, a] > ic[0]:
                        ic = (PI2[b, a], (a, b, k))
                    if r_ok(PI1, a, b, k, d) and PI2[b, a] > icr[0]:
                        icr = (PI2[b, a], (a, b, k))
    return grim, ic, icr, vF


def check_prop2(d, xi=0.1):
    """Prop. 2 against exact best responses for every rule (a, b, k)."""
    cfg, grid, PI1, PI2 = market_xi(d, xi)
    m = cfg.m
    n = ic_agree = r_agree = r_n = joint_agree = 0
    for a in range(m):
        for b in range(m):
            for k in range(m):
                gL = ps._rule("match", a, b, k, m)
                gF = ps.br(PI1, gL, d, m, True)
                ic = ic_ok(PI1, a, b, k, d)
                ret = r_ok(PI1, a, b, k, d)
                s_out = ((b + 1) % m) * m + a            # a state in which the follower's last price was not b
                ic_agree += (gF[b * m + a] == b) == ic; n += 1
                joint_agree += ((gF[b * m + a] == b) and (gF[s_out] == b)) == (ic and ret)
                if ic:                                   # (R) characterizes returning when (IC) holds at the target
                    r_agree += (gF[s_out] == b) == ret; r_n += 1
    return dict(delta=d, xi=xi, rules=n, ic_agree=ic_agree, r_checked=r_n, r_agree=r_agree, joint_agree=joint_agree)


def theory(a):
    t0 = time.time()
    rows = []
    for xi in a.xi:
        for d in np.round(np.arange(0, 0.991, 0.01), 2):
            cfg, grid, PI1, PI2 = market_xi(float(d), xi)
            (gv, (ga, gb, gk)), (iv, (ia, ib, ik)), (rv, (ra, rb, rk)), vF = solve(PI1, PI2, float(d))
            G = lambda x: cv.profit_gain(x, cfg)
            c, r, Da, Dk = _rule_terms(PI1, ra, rb, rk)
            rows.append(dict(xi=xi, delta=float(d), grim_leader=G(gv), grim_learner=G(PI1[gb, ga]),
                             ic_leader=G(iv), ic_learner=G(PI1[ib, ia]),
                             rule_leader=G(rv), rule_learner=G(PI1[rb, ra]), rule_a=ra, rule_b=rb, rule_k=rk,
                             rule_price=(grid[ra] + grid[rb]) / 2, rule_b_at_top=float(rb == cfg.m - 1),
                             floor_mem1=G(max((Da + r) / 2, Dk) if r <= Dk else (Da + r) / 2), minmax=G(vF),
                             no_threats=G(max(PI2[int(PI1[:, y].argmax()), y] for y in range(cfg.m)))))
        print(f"  xi={xi}: theory curves done [{time.time() - t0:.0f}s]")
    ps._write(os.path.join(RES, "gaps_theory.csv"), rows)
    print("  checking Prop. 2 against exact best responses for every rule ...")
    with ProcessPoolExecutor(a.workers) as ex:
        checks = list(ex.map(check_prop2, a.check_deltas))
    ps._write(os.path.join(RES, "gaps_theory_check.csv"), checks)
    summary_theory()


def summary_theory():
    p = os.path.join(RES, "gaps_theory.csv")
    if not os.path.exists(p):
        return
    R = ps._read(p)
    print("\nT  OPTIMAL COMMITMENT AGAINST A BEST-RESPONDING LEARNER (profit gains; leader = optimizer)")
    for xi in sorted({r["xi"] for r in R}):
        print(f"  price range xi = {xi:g}" + ("  (Calvano baseline)" if abs(xi - 0.1) < 1e-9 else ""))
        print(f"  {'delta':>6} | {'full-memory bound':>17} {'learner':>8} | {'1-memory (IC+R)':>16} {'learner':>8}"
              f" {'rule (a,b,k)':>13} {'b at top':>9} | {'IC only':>8} | {'floor d->1':>10} {'minmax':>7} {'no threats':>10}")
        for r in R:
            if r["xi"] == xi and round(r["delta"], 2) in (0.0, 0.2, 0.4, 0.5, 0.65, 0.8, 0.9, 0.95, 0.99):
                print(f"  {r['delta']:>6.2f} | {r['grim_leader']:>17.3f} {r['grim_learner']:>8.3f} | {r['rule_leader']:>16.3f}"
                      f" {r['rule_learner']:>8.3f} {'(%d,%d,%d)' % (r['rule_a'], r['rule_b'], r['rule_k']):>13}"
                      f" {'yes' if r['rule_b_at_top'] else 'no':>9} | {r['ic_leader']:>8.3f} | {r['floor_mem1']:>10.3f}"
                      f" {r['minmax']:>7.3f} {r['no_threats']:>10.3f}")
    p = os.path.join(RES, "gaps_theory_check.csv")
    if os.path.exists(p):
        C = ps._read(p)
        print("  Prop. 2 vs exact best responses: " + "; ".join(
            f"d={c['delta']:g}: IC {int(c['ic_agree'])}/{int(c['rules'])}, R {int(c['r_agree'])}/{int(c['r_checked'])}" for c in C))
    p = os.path.join(RES, "suite_commit_summary.csv")
    if os.path.exists(p):
        S = [r for r in ps._read(p) if r["commitment"] in ("rule", "sa")]
        T = {round(r["delta"], 2): r for r in R if abs(r["xi"] - 0.1) < 1e-9}
        print("  vs paper_suite searches (best over all starting states): " + "; ".join(
            f"d={s['delta']:g} {s['commitment']} {s['exact_leader']:.3f} (theory {T[round(s['delta'], 2)]['rule_leader']:.3f})"
            for s in S if round(s["delta"], 2) in T))


# ============================================================================================ match, punish, exit
EXIT_DELTAS = (0.4, 0.5, 0.65, 0.8, 0.9, 0.95)


def exit_rule(a, b, k, e, m=15):
    """Leader (firm 2) strategy E(a,b,k,e) over states s = follower_price * m + leader_price."""
    x = np.arange(m * m) // m                      # follower's (firm 1's) last price
    y = np.arange(m * m) % m                       # leader's own last price
    g = np.full(m * m, a, np.int64)
    g[(y == a) & (x != b)] = k
    g[(y == k) & (x != e)] = k
    return g


def cycle_example(m=15):
    """d = 0.4: the leader alternates 9 and 10 while the follower charges 11; any other follower price -> 0 until the
    follower charges 8; any other previous leader price -> 9."""
    x = np.arange(m * m) // m
    y = np.arange(m * m) % m
    g = np.full(m * m, 9, np.int64)
    g[y == 9] = np.where(x[y == 9] == 11, 10, 0)
    g[y == 10] = np.where(x[y == 10] == 11, 9, 0)
    g[y == 0] = np.where(x[y == 0] == 8, 9, 0)
    return g


def _exit_terms(PI1, a, b, k, e):
    """Proposition 2 for E(a,b,k,e): c = piF(b,a), r = piF(e,k), Da = max_{x!=b} piF(x,a), Dk = max_{x!=e} piF(x,k).
    The match-or-punish rule R(a,b,k) is the case e = b."""
    m = PI1.shape[0]
    mb, me = np.arange(m) != b, np.arange(m) != e
    return PI1[b, a], PI1[e, k], PI1[mb, a].max(), PI1[me, k].max()


def exit_ic_ok(PI1, a, b, k, e, d):
    c, r, Da, Dk = _exit_terms(PI1, a, b, k, e)
    return c >= (1 - d) * Da + d * max((1 - d) * r + d * c, Dk) - 1e-12


def exit_r_ok(PI1, a, b, k, e, d):
    c, r, Da, Dk = _exit_terms(PI1, a, b, k, e)
    return (1 - d) * r + d * c >= Dk - 1e-12


def exit_theory_best(PI1, PI2, d):
    """Best exit rule by the closed-form conditions (IC) and (R): max piL(b,a) over (a,b,k,e)."""
    m = PI1.shape[0]
    best = (-np.inf, None)
    for a in range(m):
        for b in range(m):
            if PI2[b, a] <= best[0]:
                continue
            for k in range(m):
                if k == a:
                    continue
                for e in range(m):
                    if exit_ic_ok(PI1, a, b, k, e, d) and exit_r_ok(PI1, a, b, k, e, d):
                        best = (PI2[b, a], (a, b, k, e))
                        break
                if best[1] is not None and best[1][:2] == (a, b):
                    break
    return best


def ladder_rule(a, b, chain, e, m=15):
    """One-period-memory multi-step punishment ladder: leader chains distinct punishment prices `chain` (k_0, ..., k_{T-1} != a),
    advancing along the chain when the follower pays exit price `e` and resetting to `chain[0]` otherwise."""
    x = np.arange(m * m) // m
    y = np.arange(m * m) % m
    g = np.full(m * m, a, np.int64)
    g[(y == a) & (x != b)] = chain[0]
    for idx, kr in enumerate(chain):
        nxt = chain[idx + 1] if idx + 1 < len(chain) else a
        g[y == kr] = np.where(x[y == kr] == e, nxt, chain[0])
    return g


def check_exit(d, xi=0.1):
    """Proposition 2 for exit rules against exact best responses, for every rule E(a,b,k,e) with k != a."""
    cfg, grid, PI1, PI2 = market_xi(d, xi)
    m = cfg.m
    n = ic_agree = r_agree = r_n = joint_agree = 0
    for a in range(m):
        for b in range(m):
            for k in range(m):
                if k == a:
                    continue
                for e in range(m):
                    gF = ps.br(PI1, exit_rule(a, b, k, e, m), d, m, True)
                    ic = exit_ic_ok(PI1, a, b, k, e, d)
                    ret = exit_r_ok(PI1, a, b, k, e, d)
                    s_out = ((b + 1) % m) * m + a        # follower deviated last period: the leader now charges k
                    ic_agree += (gF[b * m + a] == b) == ic; n += 1
                    joint_agree += ((gF[b * m + a] == b) and (gF[s_out] == e)) == (ic and ret)
                    if ic:
                        r_agree += (gF[s_out] == e) == ret; r_n += 1
    return dict(delta=d, xi=xi, rules=n, ic_agree=ic_agree, r_checked=r_n, r_agree=r_agree, joint_agree=joint_agree)


def _follower_margin(gL, PI1, cfg):
    """Smallest gap, over all states, between the follower's best and second-best action values (0 = a tie)."""
    Q = cv._best_response_values(PI1, gL, cfg.delta, cfg.m, True, 1e-12)
    Qs = np.sort(Q, axis=1)
    return float((Qs[:, -1] - Qs[:, -2]).min())


def _exit_search(args):
    d, xi = args
    cfg, grid, PI1, PI2 = market_xi(d, xi)
    m = cfg.m
    V = np.zeros(m * m); gF = np.zeros(m * m, np.int64)
    best = []
    for a in range(m):
        for b in range(m):
            for k in range(m):
                if k == a:
                    continue
                for e in range(m):
                    L, F, P, _ = ps._leader_score(exit_rule(a, b, k, e, m), PI1, PI2, grid, cfg, V, gF)
                    best.append((L, F, P, a, b, k, e))
    best.sort(key=lambda t: -t[0])
    for L, F, P, a, b, k, e in best[:50]:            # best rule whose follower reply is strict at every state
        if _follower_margin(exit_rule(a, b, k, e, m), PI1, cfg) > 1e-9:
            break
    tv, _ = exit_theory_best(PI1, PI2, d)
    return dict(xi=xi, delta=d, exit_leader=L, exit_learner=F, exit_price=P, exit_a=a, exit_b=b, exit_k=k, exit_e=e,
                exit_e_differs=float(e != b), best_any_leader=best[0][0], theory_leader=cv.profit_gain(tv, cfg))


def run_exit(a):
    t0 = time.time()
    jobs = [(float(d), 0.1) for d in np.round(np.arange(0, 0.991, 0.01), 2)]
    jobs += [(d, xi) for xi in (0.5, 1.0) for d in (0.8, 0.95)]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(_exit_search, jobs, chunksize=4))
    ps._write(os.path.join(RES, "gaps_exit.csv"), rows)
    print(f"  all match-punish-exit rules scored [{time.time() - t0:.0f}s]; checking Proposition 2 for exit rules ...")
    with ProcessPoolExecutor(a.workers) as ex:
        checks = list(ex.map(check_exit, a.check_deltas))
    ps._write(os.path.join(RES, "gaps_exit_check.csv"), checks)
    print(f"  [{time.time() - t0:.0f}s] playing the best rules against Q-learners ...")
    T = {(round(r["xi"], 2), round(r["delta"], 2)): r for r in rows}
    jobs, seeds = [], np.arange(a.sessions)
    for d in EXIT_DELTAS:
        r = T[(0.1, d)]
        gL = exit_rule(int(r["exit_a"]), int(r["exit_b"]), int(r["exit_k"]), int(r["exit_e"]))
        jobs += [(d, "exit", gL, list(c)) for c in np.array_split(seeds, max(1, a.sessions // 50))]
    jobs += [(0.4, "cycle", cycle_example(), list(c)) for c in np.array_split(seeds, max(1, a.sessions // 50))]
    with ProcessPoolExecutor(a.workers) as ex:
        val = [x for out in ex.map(ps._validate_chunk, jobs) for x in out]
    ps._write(os.path.join(RES, "gaps_exit_validate.csv"), val)
    summary_exit()


def summary_exit():
    p = os.path.join(RES, "gaps_exit.csv")
    if not os.path.exists(p):
        return
    R = ps._read(p)
    th = os.path.join(RES, "gaps_theory.csv")
    T = {(round(r["xi"], 2), round(r["delta"], 2)): r for r in ps._read(th)} if os.path.exists(th) else {}
    V = ps._read(os.path.join(RES, "gaps_exit_validate.csv")) if os.path.exists(os.path.join(RES, "gaps_exit_validate.csv")) else []
    print("\nE  MATCH, PUNISH, EXIT RULES (leader also conditions on its own last price; exact follower best response)")
    print(f"  {'xi':>4} {'delta':>6} | {'bound U':>8} | {'match-or-punish':>15} | {'exit rule':>9} {'learner':>8} {'(a,b,k,e)':>13}"
          f" | {'Q-learners: leader':>18} {'learner':>8} {'price':>6} {'exact BR':>9} {'conv':>5}")
    out = []
    for r in R:
        key = (round(r["xi"], 2), round(r["delta"], 2))
        t = T.get(key)
        X = [v for v in V if v["commitment"] == "exit" and round(v["delta"], 2) == key[1]] if key[0] == 0.1 else []
        rec = dict(r, bound=t["grim_leader"] if t else np.nan, match_or_punish=t["rule_leader"] if t else np.nan,
                   q_sessions=0, q_leader=np.nan, q_learner=np.nan, q_price=np.nan, q_exact_br=np.nan, q_converged=np.nan)
        if X:
            f = lambda k: float(np.mean([v[k] for v in X]))
            rec.update(q_sessions=len(X), q_leader=f("leader"), q_learner=f("follower"), q_price=f("price"),
                       q_exact_br=f("follower_exact_br"), q_converged=f("converged"))
        out.append(rec)
        if key[1] in (0.0, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 0.9, 0.95, 0.99) or key[0] != 0.1:
            q = (f"{rec['q_leader']:>18.3f} {rec['q_learner']:>8.3f} {rec['q_price']:>6.3f} {rec['q_exact_br']:>9.0%}"
                 f" {rec['q_converged']:>5.0%}") if X else ""
            print(f"  {key[0]:>4g} {key[1]:>6.2f} | {rec['bound']:>8.3f} | {rec['match_or_punish']:>15.3f} |"
                  f" {r['exit_leader']:>9.3f} {r['exit_learner']:>8.3f}"
                  f" {'(%d,%d,%d,%d)' % (r['exit_a'], r['exit_b'], r['exit_k'], r['exit_e']):>13} | {q}")
    ps._write(os.path.join(RES, "gaps_exit_summary.csv"), out)
    base = [r for r in out if abs(r["xi"] - 0.1) < 1e-9]
    reach = [r["delta"] for r in base if r["exit_leader"] >= r["bound"] - 1e-9]
    better = [r["delta"] for r in base if r["exit_leader"] > r["match_or_punish"] + 1e-9]
    print(f"  exit rule reaches the bound U(d) at {len(reach)}/{len(base)} values of d; beats match-or-punish at"
          f" {len(better)} (d = {min(better) if better else '-'} to {max(better) if better else '-'})")
    if "theory_leader" in R[0]:
        agree = sum(abs(r["theory_leader"] - r["exit_leader"]) < 1e-9 for r in R)
        print(f"  closed-form optimum over exit rules (IC and R) equals the exhaustive optimum at {agree}/{len(R)} (xi, d) pairs")
    q = os.path.join(RES, "gaps_exit_check.csv")
    if os.path.exists(q):
        print("  Prop. 2 for exit rules vs exact best responses: " + "; ".join(
            f"d={c['delta']:g}: IC {int(c['ic_agree'])}/{int(c['rules'])}, R {int(c['r_agree'])}/{int(c['r_checked'])}"
            for c in ps._read(q)))
    C = [v for v in V if v["commitment"] == "cycle"]
    if C:
        cfg, grid, PI1, PI2 = market_xi(0.4)
        L, F, P, _ = ps._leader_score(cycle_example(), PI1, PI2, grid, cfg)
        print(f"  two-period cycle example, d = 0.4: exact leader {L:.6f}, follower {F:.6f} (bound U = "
              f"{T[(0.1, 0.4)]['grim_leader']:.6f}); Q-learners (n={len(C)}): leader {np.mean([v['leader'] for v in C]):.6f},"
              f" exact BR on path {np.mean([v['follower_exact_br'] for v in C]):.0%}")
    for xi_l, d_l, a_l, b_l, ch_l, e_l in [(0.1, 0.65, 9, 13, [0, 1, 2, 3], 6), (0.1, 0.90, 8, 14, [0, 1], 10),
                                           (1.0, 0.95, 8, 13, [0, 1, 2], 0)]:
        cfg_l, grid_l, P1_l, P2_l = market_xi(d_l, xi_l)
        L_l, F_l, _, _ = ps._leader_score(ladder_rule(a_l, b_l, ch_l, e_l, cfg_l.m), P1_l, P2_l, grid_l, cfg_l)
        print(f"  1-period-memory ladder xi={xi_l:g}, d={d_l:.2f} (a={a_l}, b={b_l}, T={len(ch_l)}, e={e_l}):"
              f" leader {L_l:.3f}, follower {F_l:.3f}")


# ============================================================================================ actor-critic
def _best_rule(cfg, PI1, PI2):
    _, _, (v, (a, b, k)), _ = solve(PI1, PI2, cfg.delta)
    return ps._rule("match", a, b, k, cfg.m)


def _ac_chunk(args):
    aa, init, seeds, K = args
    cfg, grid, PI1, PI2 = ps.market()
    m = cfg.m
    kN, kM, _ = nv.grid_benchmarks(PI1)
    sN = kN * m + kN
    tilt = init == "tilt"
    rule = _best_rule(cfg, PI1, PI2)
    out = []
    for seed in seeds:
        r = dict(aa=aa, init=init, seed=int(seed))
        s0 = int(np.random.default_rng(int(seed) + 5_000_000).integers(0, m * m))
        # self-play
        T1, V1 = acm.init(PI1, cfg, True, tilt); T2, V2 = acm.init(PI2, cfg, False, tilt)
        s, T, conv = acm.run_ac_pair(int(seed) + 20_000_000, AC_CRITIC, aa, TAU0, cfg.beta, cfg.delta, PI1, PI2,
                                     T1, V1, T2, V2, m, cfg.conv_periods, MAXP)
        g1, g2 = T1.argmax(1).astype(np.int64), T2.argmax(1).astype(np.int64)
        e, cyc = ps.evaluate(g1, g2, s, PI1, PI2, grid, cfg)
        r.update({f"self_{k}": v for k, v in e.items()}); r["self_converged"] = float(conv); r["self_periods"] = T
        r["self_determinism"] = acm.determinism(T1, cyc, TAU0 * np.exp(-cfg.beta * T))
        h2 = ps.br(PI2, g1, cfg.delta, m, False)
        r["self_coerce_learner"], r["self_coerce_replier"], _ = ps.outcome(g1, h2, sN, PI1, PI2, grid, cfg)
        # vs reactive exact optimizer
        T1, V1 = acm.init(PI1, cfg, True, tilt)
        g2 = ps.br(PI2, T1.argmax(1), cfg.delta, m, False)
        s, T, conv = acm.run_ac_vs_rival(int(seed) + 21_000_000, AC_CRITIC, aa, TAU0, cfg.beta, cfg.delta, PI1, PI2,
                                         T1, V1, g2, m, cfg.conv_periods, MAXP, s0, K, True)
        h1 = T1.argmax(1).astype(np.int64)
        e, _ = ps.evaluate(h1, g2, s, PI1, PI2, grid, cfg)
        r.update({f"opt_{k}": v for k, v in e.items()}); r["opt_converged"] = float(conv); r["opt_periods"] = T
        f2 = ps.br(PI2, h1, cfg.delta, m, False)
        r["opt_coerce_learner"], r["opt_coerce_replier"], _ = ps.outcome(h1, f2, sN, PI1, PI2, grid, cfg)
        # vs planning optimizer (best match-or-punish rule)
        T1, V1 = acm.init(PI1, cfg, True, tilt)
        g2 = rule.copy()
        s, T, conv = acm.run_ac_vs_rival(int(seed) + 22_000_000, AC_CRITIC, aa, TAU0, cfg.beta, cfg.delta, PI1, PI2,
                                         T1, V1, g2, m, cfg.conv_periods, MAXP, s0, 0, False)
        h1 = T1.argmax(1).astype(np.int64)
        e, _ = ps.evaluate(h1, g2, s, PI1, PI2, grid, cfg)
        r.update(rule_learner=e["d1"], rule_leader=e["d2"], rule_price=e["price"],
                 rule_exact_br=float(e["eta1"] <= ps.TOL), rule_converged=float(conv))
        out.append(r)
    return out


def run_ac(a):
    ps._warm_up()
    cfg, grid, PI1, PI2 = ps.market()
    T1, V1 = acm.init(PI1, cfg, True); T2, V2 = acm.init(PI2, cfg, False)
    acm.run_ac_pair(0, 0.15, 0.15, 1.0, 1e-3, 0.95, PI1, PI2, T1, V1, T2, V2, cfg.m, 100, 10_000)
    g2 = np.zeros(cfg.m ** 2, np.int64)
    acm.run_ac_vs_rival(0, 0.15, 0.15, 1.0, 1e-3, 0.95, PI1, PI2, T1, V1, g2, cfg.m, 100, 10_000, 0, 1000, True)
    jobs = []
    for aa in a.aa:
        for init in a.inits:
            per = max(1, min(10, a.sessions // (4 * a.workers)))
            jobs += [(aa, init, list(c), a.K) for c in np.array_split(np.arange(a.sessions), max(a.sessions // per, 1))]
    rows = ps._parallel(_ac_chunk, jobs, a.workers, "A actor-critic", lambda j: len(j[2]))
    rows.sort(key=lambda r: (r["aa"], r["init"], r["seed"]))
    ps._write(os.path.join(RES, "gaps_ac.csv"), rows)
    summary_ac()


def summary_ac():
    p = os.path.join(RES, "gaps_ac.csv")
    if not os.path.exists(p):
        return
    R = ps._read(p)
    out = []
    print("\nA  ACTOR-CRITIC LEARNER (delta = 0.95, 15 prices; coercion = learner's gain when a fresh exact optimizer replies)")
    print(f"  {'learner':>22} {'n':>5} | {'self gain':>9} {'expl%':>6} {'coerce':>7} | {'opt gain':>8} {'learner':>8}"
          f" {'optim.':>7} {'exact':>6} {'expl%':>6} {'coerce':>7} | {'rule: learner':>13} {'leader':>7} {'price':>6} {'exact BR':>9}"
          f" | {'conv':>5}")
    q = os.path.join(RES, "suite_grid.csv")
    if os.path.exists(q):
        Q = [r for r in ps._read(q) if r["m"] == 15 and abs(r["mu"] - 0.25) < 1e-9]
        if Q:
            f = lambda k: np.mean([r[k] for r in Q])
            print(f"  {'Q-learning (reference)':>22} {len(Q):>5} | {f('qq_gain'):>9.3f}"
                  f" {100 * np.mean([r['qq_eta1'] for r in Q] + [r['qq_eta2'] for r in Q]):>6.1f} {f('qq_coerce_learner'):>7.3f} |"
                  f" {f('qo_gain'):>8.3f} {f('qo_d1'):>8.3f} {f('qo_d2'):>7.3f} {f('qo_exact'):>6.0%} {100 * f('qo_eta1'):>6.1f}"
                  f" {f('qo_coerce_learner'):>7.3f} | {'-0.031':>13} {'1.745':>7} {'1.854':>6} {'100%':>9} |")
    for key in sorted({(r["aa"], r["init"]) for r in R}):
        X = [r for r in R if (r["aa"], r["init"]) == key]
        f = lambda k: np.mean([r[k] for r in X])
        rec = dict(aa=key[0], init=key[1], sessions=len(X),
                   self_gain=f("self_gain"), self_gain_ci95=nv._ci([r["self_gain"] for r in X])[1],
                   self_expl_pct=100 * np.mean([r["self_eta1"] for r in X] + [r["self_eta2"] for r in X]),
                   self_exact=f("self_exact"), self_coerce=f("self_coerce_learner"), self_determinism=f("self_determinism"),
                   opt_gain=f("opt_gain"), opt_gain_ci95=nv._ci([r["opt_gain"] for r in X])[1], opt_learner=f("opt_d1"),
                   opt_optimizer=f("opt_d2"), opt_exact=f("opt_exact"), opt_learner_expl_pct=100 * f("opt_eta1"),
                   opt_coerce=f("opt_coerce_learner"), rule_learner=f("rule_learner"), rule_leader=f("rule_leader"),
                   rule_price=f("rule_price"), rule_exact_br=f("rule_exact_br"),
                   converged=np.mean([r["self_converged"] * r["opt_converged"] * r["rule_converged"] for r in X]))
        out.append(rec)
        lab = f"AC aa={key[0]:g}, {'Q start' if key[1] == 'tilt' else 'flat start'}"
        print(f"  {lab:>22} {len(X):>5} | {rec['self_gain']:>9.3f} {rec['self_expl_pct']:>6.1f} {rec['self_coerce']:>7.3f} |"
              f" {rec['opt_gain']:>8.3f} {rec['opt_learner']:>8.3f} {rec['opt_optimizer']:>7.3f} {rec['opt_exact']:>6.0%}"
              f" {rec['opt_learner_expl_pct']:>6.1f} {rec['opt_coerce']:>7.3f} | {rec['rule_learner']:>13.3f}"
              f" {rec['rule_leader']:>7.3f} {rec['rule_price']:>6.3f} {rec['rule_exact_br']:>9.0%} | {rec['converged']:>5.0%}")
    ps._write(os.path.join(RES, "gaps_ac_summary.csv"), out)


# ============================================================================================ figures
def figures(a=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import figures as F
    os.makedirs(FIG, exist_ok=True)
    p = os.path.join(RES, "gaps_theory.csv")
    if os.path.exists(p):
        R = [r for r in ps._read(p) if abs(r["xi"] - 0.1) < 1e-9]
        d = [r["delta"] for r in R]
        fig, ax = plt.subplots(1, 2, figsize=(F.W2 * 0.8, 2.2), gridspec_kw=dict(wspace=0.35))
        E = os.path.join(RES, "gaps_exit.csv")
        E = sorted([r for r in ps._read(E) if abs(r["xi"] - 0.1) < 1e-9], key=lambda r: r["delta"]) if os.path.exists(E) else []
        ax[0].plot(d, [r["grim_leader"] for r in R], color=F.INK2, lw=1, label="bound $U(\\delta)$, constant paths")
        if E:
            ax[0].step([r["delta"] for r in E], [r["exit_leader"] for r in E], where="post", color=F.C[0], lw=1.6,
                       label="best match-punish-exit rule")
        ax[0].step(d, [r["rule_leader"] for r in R], where="post", color=F.C[1], label="best match-or-punish rule")
        ax[0].plot(d, [r["no_threats"] for r in R], color=F.C[2], ls="--", lw=1, label="no threats")
        cfg, grid, PI1, PI2 = market_xi(0.4)
        ax[0].plot([0.4], [ps._leader_score(cycle_example(), PI1, PI2, grid, cfg)[0]], "*", color=F.C[3], ms=6,
                   label="two-period cycle example")
        ax[1].plot(d, [r["grim_learner"] for r in R], "o", ms=1.8, color=F.INK2, label="at the bound")
        if E:
            ax[1].plot([r["delta"] for r in E], [r["exit_learner"] for r in E], "o", ms=1.8, color=F.C[0],
                       label="under the best exit rule")
        ax[1].plot(d, [r["rule_learner"] for r in R], "o", ms=1.0, color=F.C[1], label="under the best match-or-punish rule")
        ax[1].axhline(R[0]["minmax"], color=F.C[3], lw=0.8, ls="-.", label="learner's minmax")
        ax[1].axhline(0, color=F.RULE, lw=0.6)
        s = os.path.join(RES, "suite_commit_summary.csv")
        if os.path.exists(s):
            S = [r for r in ps._read(s) if r["commitment"] == "sa"]
            ax[0].plot([r["delta"] for r in S], [r["exact_leader"] for r in S], "x", color=F.INK, ms=4,
                       label="annealing search (local)")
            ax[1].plot([r["delta"] for r in S], [r["exact_follower"] for r in S], "x", color=F.INK, ms=4)
        ax[0].set(xlabel="$\\delta$", ylabel="optimizer's profit gain", title="(a) What the optimizer extracts")
        ax[1].set(xlabel="$\\delta$", ylabel="learner's profit gain", title="(b) How far the learner is pushed")
        ax[0].legend(fontsize=5.0, handlelength=1.3, loc="lower right", bbox_to_anchor=(1.02, 0.07))
        ax[1].set_ylim(top=1.65)
        ax[1].legend(fontsize=5.5, loc="upper right")
        F._save(fig, FIG, "T1_extortion_theory")
    p = os.path.join(RES, "gaps_ac_summary.csv")
    if os.path.exists(p):
        R = ps._read(p)
        rows = []
        q = os.path.join(RES, "suite_grid.csv")
        if os.path.exists(q):
            Q = [r for r in ps._read(q) if r["m"] == 15 and abs(r["mu"] - 0.25) < 1e-9]
            if Q:
                f = lambda k: np.mean([r[k] for r in Q])
                rows.append(("Q-learning", f("qq_gain"), f("qo_gain"), f("qq_coerce_learner"), f("qo_coerce_learner")))
        for r in R:
            rows.append((f"AC {r['aa']:g}\n{'Q start' if r['init'] == 'tilt' else 'flat'}", r["self_gain"], r["opt_gain"],
                         r["self_coerce"], r["opt_coerce"]))
        x = np.arange(len(rows)); w = 0.36
        fig, ax = plt.subplots(1, 2, figsize=(F.W2 * 0.8, 2.1), gridspec_kw=dict(wspace=0.3))
        for j, (lab, c) in enumerate([("vs itself", F.C[0]), ("vs reactive optimizer", F.C[1])]):
            ax[0].bar(x + (j - 0.5) * w, [r[1 + j] for r in rows], w, color=c, label=lab)
            ax[1].bar(x + (j - 0.5) * w, [r[3 + j] for r in rows], w, color=c, label=f"trained {lab}")
        ax[0].set(ylabel="profit gain $\\Delta$", title="(a) Collusion")
        ax[1].set(ylabel="learner's gain vs exact reply", title="(b) Coercion index")
        for axx in ax:
            axx.set_xticks(x, [r[0] for r in rows], fontsize=5.5)
            axx.axhline(0, color=F.RULE, lw=0.6)
            axx.legend(fontsize=5.5, loc="upper right")
        F._save(fig, FIG, "A1_actor_critic")


# ============================================================================================ main
def summary(a=None):
    summary_theory(); summary_exit(); summary_ac()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["theory", "exit", "ac", "all", "summary", "figures"])
    ap.add_argument("--xi", type=float, nargs="+", default=[0.1, 0.5, 1.0])
    ap.add_argument("--check-deltas", type=float, nargs="+", default=[0.2, 0.4, 0.5, 0.65, 0.8, 0.9, 0.95])
    ap.add_argument("--sessions", type=int, default=1000)
    ap.add_argument("--aa", type=float, nargs="+", default=[0.15, 1.0])
    ap.add_argument("--inits", nargs="+", default=["tilt", "flat"], choices=["tilt", "flat"])
    ap.add_argument("--K", type=int, default=10_000)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    t0 = time.time()
    if a.cmd in ("theory", "all"):
        theory(a)
    if a.cmd in ("exit", "all"):
        run_exit(a)
    if a.cmd in ("ac", "all"):
        run_ac(a)
    if a.cmd == "summary":
        summary()
    if a.cmd in ("figures", "all"):
        figures()
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
