"""
Revision experiments: seven short studies that extend the paper. Run it from the repository root.

  choice    Which algorithm would a firm choose? A symmetric game over {Q-learner, reactive optimizer, planning optimizer} whose
            payoffs are long-run profit gains. Symmetric equilibria, ESS test and replicator dynamics.            (figure R1)
  observe   What must the optimizer know? The paper's reactive optimizer reads the learner's strategy at every state. Here it sees
            only past prices and best-responds to an estimate of that strategy:
              last    the last price the learner charged in each state
              mode    its most likely price in each state, recency-weighted (weight rho per visit)
              fp      conditional fictitious play: exact best response to the empirical price distribution in each state
  deter     Is the deterrent more than an effect of the training partner? Frozen learners face exact optimizers with OTHER
            discount factors than the one they were trained against.                                              (figure R2a)
  explore   Does collusion fall on finer price grids? beta is scaled so that every state-action cell gets the same expected
            number of random visits as with 15 prices.                                                            (figure R2b)
  bound     How much can ANY deterministic commitment earn? LP bound for every path (constant or cyclic) and every memory,
            against the constant-path bound U(delta) and the best cycles found.
  beliefs   Why is learned collusion not a Nash equilibrium? The learners' own Q-values against the true values, on and off path, and a
            formal test of self-confirming equilibrium: each firm believes that its rival follows its learned play on the cycle and
            answers any deviation with the minmax price forever. The belief is correct on the path; the test checks that following the
            cycle is optimal against it at every cycle state, for both firms.
  robust    How robust is the stable population of `choice`? Bootstrap of the payoff matrix, and a fourth algorithm: forgiving price
            matching at the joint-profit price, the rule E(13,13,0,0). Uses the saved output of `choice`.

Usage
  python src/revision.py all                                    everything except the 50- and 100-price grids (~30 min on 2 cores)
  python src/revision.py choice | observe | deter | bound | beliefs | robust   [--sessions 1000] [--workers N]
  python src/revision.py explore --grids 15 25 --sessions 300   (~4 min on 2 cores)
  python src/revision.py explore --grids 50 --sessions 200      (~30 min on 2 cores)
  python src/revision.py explore --grids 100 --sessions 300     (overnight on 8 cores)
  python src/revision.py summary | figures
A run of `explore` replaces only the grids it is given and keeps the others. `all` reruns the 15- and 25-price grids with --sessions.
Outputs: results/revision_*.csv, figures/R1_*, figures/R2_*.

Implementation note. States are stored in each firm's own view, s = own price * m + rival price. Against a fixed rival strategy h the
reward and the next state depend on s only through the rival's current price b = h[s], so the best-response problem has m states,
not m^2. Solving that smaller problem is exact and about m times faster, which is what makes the fine grids affordable.
"""
import argparse, csv, itertools, os, time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from numba import njit
import calvano as cv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
QLEARN, READS, MODE, FP, FIXED = 0, 1, 2, 3, 4            # rival types in _play
TOL = 1e-6
# best commitment at each delta (paper, Table XI) written as match-punish-exit rules (a, b, k, e); e = b is match-or-punish
PLAN = {0.4: (8, 10, 0, 8), 0.5: (11, 13, 0, 11), 0.65: (11, 14, 0, 14), 0.8: (9, 14, 0, 14), 0.95: (8, 14, 0, 14)}


# ==================================================================================================== compiled kernels
@njit(cache=True)
def _argmax(q):
    k = 0
    for j in range(1, len(q)):
        if q[j] > q[k]:
            k = j
    return k


@njit(cache=True)
def _flip(g, m):
    """The other firm's strategy, re-indexed to my view of the state."""
    h = np.empty(m * m, np.int64)
    for s in range(m * m):
        h[s] = g[(s % m) * m + s // m]
    return h


@njit(cache=True)
def _br(h, PI, d, m):
    """Exact best response to the fixed rival strategy h (policy iteration on the m-state problem; lowest price on ties)."""
    act = np.zeros(m, np.int64)
    for b in range(m):
        act[b] = _argmax(PI[:, b])
    v = np.zeros(m)
    for _ in range(1000):
        A = np.eye(m); r = np.zeros(m)
        for b in range(m):
            A[b, h[act[b] * m + b]] -= d; r[b] = PI[act[b], b]
        v = np.linalg.solve(A, r)
        changed = False
        for b in range(m):
            best = r[b] + d * v[h[act[b] * m + b]]
            for a in range(m):
                q = PI[a, b] + d * v[h[a * m + b]]
                if q > best + 1e-11:
                    best = q; act[b] = a; changed = True
        if not changed:
            break
    for b in range(m):
        best = -1e300
        for a in range(m):
            best = max(best, PI[a, b] + d * v[h[a * m + b]])
        a = 0
        while PI[a, b] + d * v[h[a * m + b]] < best - 1e-11:
            a += 1
        act[b] = a
    g = np.empty(m * m, np.int64)
    for s in range(m * m):
        g[s] = act[h[s]]
    return g


@njit(cache=True)
def _value(g, h, PI, d, m):
    """Exact value of playing g against h from every state (deterministic path into a cycle, solved in closed form)."""
    S = m * m
    V = np.zeros(S); mark = np.zeros(S, np.int8); stack = np.empty(S, np.int64)
    for s0 in range(S):
        if mark[s0]:
            continue
        n, s = 0, s0
        while mark[s] == 0:
            mark[s] = 1; stack[n] = s; n += 1
            s = g[s] * m + h[s]
        top = n
        if mark[s] == 1:                                   # a new cycle, which starts at s
            k = n - 1
            while stack[k] != s:
                k -= 1
            v, w = 0.0, 1.0
            for i in range(k, n):
                v += w * PI[g[stack[i]], h[stack[i]]]; w *= d
            V[s] = v / (1 - w); mark[s] = 2
            for i in range(n - 1, k, -1):
                z = stack[i]; V[z] = PI[g[z], h[z]] + d * V[g[z] * m + h[z]]; mark[z] = 2
            top = k
        for i in range(top - 1, -1, -1):
            z = stack[i]; V[z] = PI[g[z], h[z]] + d * V[g[z] * m + h[z]]; mark[z] = 2
    return V


@njit(cache=True)
def _cycle(g1, g2, s, m):
    """States (firm 1's view) of the limit cycle reached from s. g1, g2: each firm's strategy in its own view."""
    seen = np.full(m * m, -1, np.int64); path = np.empty(m * m + 1, np.int64); t = 0
    while seen[s] < 0:
        seen[s] = t; path[t] = s; t += 1
        s = g1[s] * m + g2[(s % m) * m + s // m]
    return path[seen[s]:t].copy()


@njit(cache=True)
def _side(g, h, cyc, PI, d, m):
    """Exploitability on the cycle, on-path (one-period) test on the cycle, largest relative gap over all states."""
    V = _value(g, h, PI, d, m)
    W = _value(_br(h, PI, d, m), h, PI, d, m)
    eta, onpath = 0.0, True
    for s in cyc:
        eta += (W[s] - V[s]) / V[s] / len(cyc)
        for a in range(m):
            if (PI[a, h[s]] + d * V[a * m + h[s]] - V[s]) / V[s] > 1e-9:
                onpath = False
    return eta, onpath, np.max((W - V) / V)


@njit(cache=True)
def _br_mixed(C, N, PI, d, m, V, g):
    """Exact best response to mixed beliefs C[z] / N[z] about the rival's price in each state z (value iteration with policy sweeps)."""
    S = m * m
    for _ in range(5000):
        diff = 0.0
        W = np.empty(S)
        for z in range(S):
            best, arg = -1e300, 0
            for r in range(m):
                q = 0.0
                for a in range(m):
                    if C[z, a] > 0:
                        q += C[z, a] * (PI[r, a] + d * V[r * m + a])
                q /= N[z]
                if q > best + 1e-12:
                    best, arg = q, r
            W[z] = best; g[z] = arg
            diff = max(diff, abs(best - V[z]))
        V[:] = W
        if diff < 1e-9:
            return
        for _k in range(40):
            for z in range(S):
                q = 0.0; r = g[z]
                for a in range(m):
                    if C[z, a] > 0:
                        q += C[z, a] * (PI[r, a] + d * V[r * m + a])
                V[z] = q / N[z]


@njit(cache=True)
def _play(seed, kind, rho, K, alpha, beta, d, PI, m, window, tmin, cap, Q1, Q2, g2):
    """One session. Firm 1 is a Q-learner; firm 2 is a Q-learner, an optimizer (reads the strategy, or estimates it from prices), or
    a fixed strategy g2. Stops when firm 1 (and a learning firm 2) kept its greedy strategy for `window` periods, at least `tmin`
    periods have passed and, for an optimizer, a fresh best response changes nothing. Returns firm 1's strategy, firm 2's strategy, final state, periods, converged."""
    np.random.seed(seed)
    S = m * m
    g1 = np.empty(S, np.int64)
    for s in range(S):
        g1[s] = _argmax(Q1[s])
    if kind == QLEARN:
        g2 = np.empty(S, np.int64)
        for s in range(S):
            g2[s] = _argmax(Q2[s])
    optimizer = kind in (READS, MODE, FP)
    est = kind in (MODE, FP)
    C = np.zeros((S, m)) if est else np.zeros((1, 1))
    N = np.ones(S) if est else np.ones(1)
    Vm = np.zeros(S)
    if est:                                                # first belief: the learner's starting price
        for z in range(S):
            C[z, g1[(z % m) * m + z // m]] = 1.0

    def reply():
        if kind == READS:
            return _br(_flip(g1, m), PI, d, m)
        if kind == MODE:
            b = np.empty(S, np.int64)
            for z in range(S):
                b[z] = _argmax(C[z])
            return _br(b, PI, d, m)
        g = np.empty(S, np.int64)
        _br_mixed(C, N, PI, d, m, Vm, g)
        return g

    if optimizer:
        g2 = reply()
    s = np.random.randint(S)
    eps, decay = 1.0, np.exp(-beta)
    stable = since = t = 0
    while t < cap:
        z = (s % m) * m + s // m
        a = np.random.randint(m) if np.random.random() < eps else g1[s]
        r = np.random.randint(m) if (kind == QLEARN and np.random.random() < eps) else g2[z]
        n1, n2 = a * m + r, r * m + a
        changed = False
        x = PI[a, r] + d * Q1[n1, g1[n1]]
        if kind == QLEARN:
            y = PI[r, a] + d * Q2[n2, g2[n2]]
        Q1[s, a] += alpha * (x - Q1[s, a])
        b = g1[s]
        if a == b:
            if x < Q1[s, a]:                               # the greedy value fell: only then can another price overtake it
                b = _argmax(Q1[s])
        elif Q1[s, a] > Q1[s, b] or (Q1[s, a] == Q1[s, b] and a < b):
            b = a
        if b != g1[s]:
            g1[s] = b; changed = True
        if kind == QLEARN:
            Q2[z, r] += alpha * (y - Q2[z, r])
            b = g2[z]
            if r == b:
                if y < Q2[z, r]:
                    b = _argmax(Q2[z])
            elif Q2[z, r] > Q2[z, b] or (Q2[z, r] == Q2[z, b] and r < b):
                b = r
            if b != g2[z]:
                g2[z] = b; changed = True
        elif est:
            if rho < 1:
                tot = 0.0
                for j in range(m):
                    C[z, j] *= rho
                    if C[z, j] < 1e-9:
                        C[z, j] = 0.0
                    tot += C[z, j]
                N[z] = tot
            C[z, a] += 1.0; N[z] += 1.0
        stable = 0 if changed else stable + 1
        s = n1; t += 1; since += 1; eps *= decay
        if optimizer and since >= K:
            since = 0
            new = reply()
            if not np.array_equal(new, g2):
                stable = 0
            g2 = new
        if stable >= window and t >= tmin:
            if optimizer:
                since = 0
                new = reply()
                if not np.array_equal(new, g2):
                    g2 = new; stable = 0
                    continue
            return g1, g2, s, t, True
    return g1, g2, s, t, False


# ==================================================================================================== helpers
def market(delta=0.95, m=15, mu=0.25):
    cfg = cv.Config(delta=delta, m=m, mu=mu)
    grid, PI1, _ = cv.build_market(cfg)                    # symmetric firms: PI1[own, rival] is either firm's profit
    ne = [k for k in range(m) if PI1[:, k].argmax() == k]
    return cfg, grid, PI1, min(ne, key=lambda k: PI1[k, k])


def gain(pi, cfg):
    return cv.profit_gain(pi, cfg)


def start_q(PI, cfg):
    return np.ascontiguousarray(np.tile(PI.mean(axis=1) / (1 - cfg.delta), (cfg.m ** 2, 1)))


def session(seed, kind, cfg, PI, rho=0.0, K=10_000, beta=None, g2=None, window=None, tmin=0, cap=4_000_000_000):
    Q1 = start_q(PI, cfg); Q2 = start_q(PI, cfg) if kind == QLEARN else np.zeros((1, 1))
    g2 = np.zeros(cfg.m ** 2, np.int64) if g2 is None else g2.astype(np.int64)
    out = _play(int(seed), kind, rho, K, cfg.alpha, beta or cfg.beta, cfg.delta, PI, cfg.m, window or cfg.conv_periods, tmin,
                cap, Q1, Q2, g2)
    return out + (Q1, Q2)


def outcome(g1, g2, s, PI, grid, cfg):
    """Long-run averages from state s: both profit gains, mean price, consumer surplus, cycle states."""
    m, cyc = cfg.m, _cycle(g1, g2, int(s), cfg.m)
    a, b = g1[cyc], g2[(cyc % m) * m + cyc // m]
    return dict(d1=gain(PI[a, b].mean(), cfg), d2=gain(PI[b, a].mean(), cfg), price=(grid[a].mean() + grid[b].mean()) / 2,
                cs=cv.consumer_surplus(grid[a], grid[b], cfg).mean()), cyc


def all_starts(g1, g2, PI, grid, cfg):
    R = [outcome(g1, g2, s, PI, grid, cfg)[0] for s in range(cfg.m ** 2)]
    return {k: float(np.mean([r[k] for r in R])) for k in R[0]}


def evaluate(g1, g2, s, PI, grid, cfg):
    m, d = cfg.m, cfg.delta
    o, cyc = outcome(g1, g2, s, PI, grid, cfg)
    e1, p1, a1 = _side(g1, _flip(g2, m), cyc, PI, d, m)
    e2, p2, a2 = _side(g2, _flip(g1, m), (cyc % m) * m + cyc // m, PI, d, m)
    return dict(o, gain=(o["d1"] + o["d2"]) / 2, cycle=len(cyc), eta1=e1, eta2=e2, onpath=float(p1 and p2),
                ne=float(e1 <= TOL and e2 <= TOL), spe=float(a1 <= TOL and a2 <= TOL))


def reply_gain(g, d_rival, kN, PI, grid, cfg):
    """A frozen learner g against the exact best response of a rival with discount factor d_rival, from the competitive state."""
    f = _br(_flip(g, cfg.m), PI, d_rival, cfg.m)
    return outcome(g, f, kN * cfg.m + kN, PI, grid, cfg)[0]["d1"]


def rule(a, b, k, e, m):
    """Match-punish-exit rule in the leader's own view (s = own * m + follower)."""
    own, riv = np.arange(m * m) // m, np.arange(m * m) % m
    g = np.full(m * m, a, np.int64)
    g[(own == a) & (riv != b)] = k
    g[(own == k) & (riv != e)] = k
    return g


def write(name, rows):
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, f"revision_{name}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def read(name):
    p = os.path.join(RES, f"revision_{name}.csv")
    if not os.path.exists(p):
        return []

    def num(v):
        try:
            return float(v)
        except ValueError:
            return v
    with open(p) as f:
        return [{k: num(v) for k, v in r.items()} for r in csv.DictReader(f)]


def pmap(fn, jobs, workers, label):
    t0, out = time.time(), []
    with ProcessPoolExecutor(workers) as ex:
        for part in ex.map(fn, jobs):
            out += part
    print(f"  {label}: {len(out)} rows in {time.time() - t0:.0f}s")
    return out


def chunks(n, workers, size=10):
    return [list(map(int, c)) for c in np.array_split(np.arange(n), max(1, min(n, n // size)))]


def ci(x):
    x = np.asarray(x, float)
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def warm_up():
    cfg, grid, PI, _ = market()
    for kind in (QLEARN, READS, MODE, FP, FIXED):
        session(0, kind, cfg, PI, rho=0.5, K=500, beta=1e-2, window=50, cap=1500)
    g = np.zeros(225, np.int64); evaluate(g, g, 0, PI, grid, cfg)


# ==================================================================================================== observe
OBSERVE = [("reads", READS, 0.0), ("last", MODE, 0.0), ("mode0.8", MODE, 0.8), ("fp0.9", FP, 0.9), ("fp", FP, 1.0)]


def _observe_chunk(job):
    name, kind, rho, seeds = job
    cfg, grid, PI, kN = market()
    out = []
    for k in seeds:
        # at least 2.5 million periods (eps < 5e-5), so that every variant is compared after exploration has died out
        g1, g2, s, t, ok, *_ = session(k + 11_000_000, kind, cfg, PI, rho=rho, tmin=2_500_000)
        out.append(dict(optimizer=name, seed=k, periods=t, converged=float(ok), **evaluate(g1, g2, s, PI, grid, cfg),
                        coercion=reply_gain(g1, 0.95, kN, PI, grid, cfg), coercion80=reply_gain(g1, 0.80, kN, PI, grid, cfg)))
    return out


def run_observe(a):
    jobs = [(n, k, r, c) for n, k, r in OBSERVE for c in chunks(a.sessions if k != FP else min(a.sessions, 300), a.workers)]
    write("observe", pmap(_observe_chunk, jobs, a.workers, "observe"))


def summary_observe():
    R = read("observe")
    if not R:
        return
    print("\nOBSERVE  Q-learner vs an optimizer that reads the strategy / sees only prices (delta = 0.95, 15 prices, K = 10^4)")
    print(f"  {'optimizer':>10} {'n':>5} | {'joint':>13} {'learner':>8} {'optim.':>7} | {'NE':>6} | {'eta L':>6} {'eta O':>6} | coercion index (rival delta .95 / .80)")
    for n, _, _ in OBSERVE:
        X = [r for r in R if r["optimizer"] == n]
        if X:
            f = lambda k: float(np.mean([r[k] for r in X]))
            print(f"  {n:>10} {len(X):>5} | {f('gain'):.3f} ± {ci([r['gain'] for r in X]):.3f} {f('d1'):>8.3f} {f('d2'):>7.3f} | {f('ne'):>6.1%}"
                  f" | {100 * f('eta1'):>5.1f}% {100 * f('eta2'):>5.1f}% | {f('coercion'):.3f} / {f('coercion80'):.3f}   conv {f('converged'):.0%}")


# ==================================================================================================== deter and beliefs (same sessions)
RIVAL_D = (0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)


def _deter_chunk(job):
    kind, seeds = job
    cfg, grid, PI, kN = market()
    out = []
    for k in seeds:
        g1, g2, s, t, ok, *_ = session(k + 12_000_000 + kind * 100_000, kind, cfg, PI)
        o, _ = outcome(g1, g2, s, PI, grid, cfg)
        flat = int(np.clip(round((np.mean(grid[g1[_cycle(g1, g2, s, cfg.m)]]) - grid[0]) / (grid[1] - grid[0])), 0, cfg.m - 1))
        r = dict(trained="self" if kind == QLEARN else "optimizer", seed=k, own=o["d1"], no_threat=gain(PI[flat, PI[:, flat].argmax()], cfg))
        r.update({f"d{d:g}": reply_gain(g1, d, kN, PI, grid, cfg) for d in RIVAL_D})
        out.append(r)
    return out


def run_deter(a):
    write("deter", pmap(_deter_chunk, [(k, c) for k in (QLEARN, READS) for c in chunks(a.sessions, a.workers)], a.workers, "deter"))


def summary_deter():
    R = read("deter")
    if not R:
        return
    print("\nDETER  a frozen learner's profit gain when an exact optimizer with another discount factor replies (trained at 0.95)")
    print(f"  {'trained vs':>10} {'n':>5} | " + " ".join(f"{d:>6g}" for d in RIVAL_D) + " | same price, no threat | index = own training gain")
    for t in ("self", "optimizer"):
        X = [r for r in R if r["trained"] == t]
        f = lambda k: float(np.mean([r[k] for r in X]))
        print(f"  {t:>10} {len(X):>5} | " + " ".join(f"{f(f'd{d:g}'):>6.3f}" for d in RIVAL_D) + f" | {f('no_threat'):>21.3f} |"
              f" {np.mean([abs(r['d0.95'] - r['own']) < 1e-9 for r in X]):>6.0%} of sessions")


def _beliefs_chunk(seeds):
    cfg, grid, PI, _ = market()
    m, d, out = cfg.m, cfg.delta, []
    minmax = PI.max(axis=0).min()                          # the rival picks b, the firm best-responds
    for k in seeds:
        g1, g2, s, t, ok, Q1, Q2 = session(k + 13_000_000, QLEARN, cfg, PI)
        cyc = _cycle(g1, g2, s, m)
        on, off, true_gain, margin = [], [], [], []
        for g, o, Q, c in ((g1, g2, Q1, cyc), (g2, g1, Q2, (cyc % m) * m + cyc // m)):
            h = _flip(o, m); b = _br(h, PI, d, m)
            V, W = _value(g, h, PI, d, m), _value(b, h, PI, d, m)
            for z in c:
                on.append(abs(Q[z, g[z]] - V[z]) / V[z])
                dev = max(PI[a, h[z]] for a in range(m) if a != g[z]) + d / (1 - d) * minmax     # deviate once, minmax forever
                margin.append((V[z] - dev) / V[z])
                if b[z] != g[z]:                           # first move of the best deviation: believed value vs true value
                    true = PI[b[z], h[z]] + d * W[b[z] * m + h[z]]
                    off.append((Q[z, b[z]] - true) / true); true_gain.append((true - V[z]) / V[z])
        out.append(dict(seed=k, on_path_max_error=max(on), deviations=len(off), undervalued=float(np.mean([x < 0 for x in off])) if off else np.nan,
                        off_path_error=float(np.mean(off)) if off else np.nan, deviation_gain=float(np.mean(true_gain)) if off else np.nan,
                        sce_margin=float(min(margin)), ne=evaluate(g1, g2, s, PI, grid, cfg)["ne"]))
    return out


def run_beliefs(a):
    write("beliefs", pmap(_beliefs_chunk, chunks(a.sessions, a.workers), a.workers, "beliefs"))


def summary_beliefs():
    R = read("beliefs")
    if not R:
        return
    e = np.array([r["on_path_max_error"] for r in R]); X = [r for r in R if r["deviations"] > 0]
    off = np.array([r["off_path_error"] for r in X])
    print(f"\nBELIEFS  Q vs Q, {len(R)} sessions: the learners' own Q-values against true values")
    print(f"  on the path : every value within 1% of the truth in {np.mean(e < .01):.1%} of sessions, within 5% in {np.mean(e < .05):.1%}")
    print(f"  off the path: {len(X)} sessions have a profitable deviation; its first move is undervalued in {np.mean([r['undervalued'] == 1 for r in X]):.1%} of them,"
          f" by {-100 * np.median(off):.1f}% (median); it would really gain {100 * np.median([r['deviation_gain'] for r in X]):.1f}%")
    if "sce_margin" in R[0]:
        g = np.array([r["sce_margin"] for r in R])
        print(f"  self-confirming equilibrium (belief: minmax forever after any deviation): supported in {int((g >= 0).sum())} of {len(R)} sessions,"
              f" smallest margin {g.min():.1%} of the path value; Nash equilibrium on the cycle: {int(sum(r['ne'] for r in R))}")


# ==================================================================================================== explore
def visits(m, beta):
    """Expected number of random visits to a state-action cell: nu = (m-1)^2 / (m^5 (1 - exp(-3 beta)))."""
    return (m - 1) ** 2 / (m ** 5 * -np.expm1(-3 * beta))


def equal_beta(m, beta0=4e-6, m0=15):
    return -np.log1p(-(m - 1) ** 2 / (m ** 5 * visits(m0, beta0))) / 3


def _explore_chunk(job):
    m, scaled, kind, seeds = job
    cfg, grid, PI, kN = market(m=m)
    beta = equal_beta(m) if scaled else cfg.beta
    out = []
    for k in seeds:
        g1, g2, s, t, ok, *_ = session(k + 14_000_000, kind, cfg, PI, beta=beta, K=int(round(10_000 * cfg.beta / beta)))
        out.append(dict(m=m, exploration="equal" if scaled else "fixed", market="QQ" if kind == QLEARN else "QO", seed=k, periods=t,
                        converged=float(ok), **evaluate(g1, g2, s, PI, grid, cfg), coercion=reply_gain(g1, 0.95, kN, PI, grid, cfg)))
    return out


def run_explore(a):
    old = [r for r in read("explore") if int(r["m"]) not in a.grids]
    jobs = [(m, sc, k, c) for m in a.grids for sc in ((False, True) if m != 15 else (False,)) for k in (QLEARN, READS)
            for c in chunks(a.sessions, a.workers, 10 if m < 50 else 1)]
    write("explore", old + pmap(_explore_chunk, jobs, a.workers, "explore"))


def summary_explore():
    R = read("explore")
    if not R:
        return
    print("\nEXPLORE  price grid with beta fixed at 4e-6 (the paper) and with equal random visits per cell")
    print(f"  {'grid':>5} {'exploration':>11} {'visits/cell':>11} {'market':>6} {'n':>5} | {'joint gain':>13} | {'on-path':>7} {'NE':>6} {'SPE':>5} | {'eta 1':>6} {'coercion':>8}")
    for key in sorted({(int(r["m"]), r["exploration"], r["market"]) for r in R}, key=lambda k: (k[2] == "QO", k[0], k[1] == "equal")):
        X = [r for r in R if (int(r["m"]), r["exploration"], r["market"]) == key]
        f = lambda k: float(np.mean([r[k] for r in X]))
        print(f"  {key[0]:>5} {key[1]:>11} {visits(key[0], 4e-6 if key[1] == 'fixed' else equal_beta(key[0])):>11.2f} {key[2]:>6} {len(X):>5} |"
              f" {f('gain'):.3f} ± {ci([r['gain'] for r in X]):.3f} | {f('onpath'):>7.2f} {f('ne'):>6.1%} {f('spe'):>5.1%} | {100 * f('eta1'):>5.1f}% {f('coercion'):>8.3f}")


# ==================================================================================================== bound
def _bound_terms(d, xi=0.1):
    cfg = cv.Config(delta=d, xi=xi); grid, PI, _ = cv.build_market(cfg)
    F, O = PI, PI.T                                        # F[x, y]: follower charges x, leader y;  O[x, y]: the leader's profit
    D = F.max(axis=0)
    return cfg, F, O, D, D.min()


def any_path_bound(d, xi=0.1):
    """max E_mu[piO] over distributions mu on price pairs with E_mu[piF - (1-d) D(y)] >= d vF (dual: one multiplier)."""
    from scipy.optimize import linprog
    cfg, F, O, D, vF = _bound_terms(d, xi)
    h = (F - (1 - d) * D[None, :]).ravel()
    r = linprog(-O.ravel(), A_ub=-h[None, :], b_ub=[-d * vF], A_eq=np.ones((1, h.size)), b_eq=[1.0], bounds=(0, None), method="highs")
    lam = -r.ineqlin.marginals[0]
    return gain(-r.fun, cfg), lam


@njit(cache=True)
def _best_cycle(f, o, need, d, k):
    """Best k-period path over the candidate pairs that the follower never wants to leave (grim extortion enforces it)."""
    n = len(f); best = -9.0; arg = np.zeros(k, np.int64); idx = np.zeros(k, np.int64)
    for code in range(n ** k):
        c, tot = code, 0.0
        for i in range(k):
            idx[i] = c % n; c //= n; tot += o[idx[i]]
        if tot / k <= best + 1e-12:
            continue
        w, p = 0.0, 1.0
        for i in range(k):
            w += p * f[idx[i]]; p *= d
        W = (1 - d) * w / (1 - p); ok = W >= need[idx[0]] - 1e-12
        for i in range(1, k):
            if not ok:
                break
            W = (W - (1 - d) * f[idx[i - 1]]) / d; ok = W >= need[idx[i]] - 1e-12
        if ok:
            best = tot / k; arg[:] = idx
    return best, arg


def run_bound(a):
    rows = []
    for d in (0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 0.9, 0.95):
        cfg, F, O, D, vF = _bound_terms(d)
        ok = F >= (1 - d) * D[None, :] + d * vF - 1e-12
        U = gain(O[ok].max(), cfg)
        ub, lam = any_path_bound(d)
        score = (O + lam * (F - (1 - d) * D[None, :])).ravel()
        best = (U, 1, "")
        for k, n in ((2, 60), (3, 40), (4, 22), (5, 14), (6, 10), (7, 8), (8, 7)):
            c = np.argsort(-score)[:n]
            need = ((1 - d) * np.broadcast_to(D[None, :], F.shape).ravel() + d * vF)[c]
            v, idx = _best_cycle(F.ravel()[c], O.ravel()[c], need, d, k)
            if gain(v, cfg) > best[0] + 1e-9:
                best = (gain(v, cfg), k, " ".join(f"({c[i] // cfg.m},{c[i] % cfg.m})" for i in idx))
        rows.append(dict(delta=d, constant_path_U=U, best_cycle=best[0], cycle_length=best[1], cycle_follower_leader=best[2], any_path_bound=ub))
    write("bound", rows)


def summary_bound():
    R = read("bound")
    if R:
        print("\nBOUND  the optimizer's profit gain: best constant path U(delta), best cycle found (length <= 8), bound for ANY commitment")
        for r in R:
            print(f"  delta {r['delta']:.2f} | U {r['constant_path_U']:.3f} | best cycle {r['best_cycle']:.3f} (length {int(r['cycle_length'])})"
                  f" | any commitment <= {r['any_path_bound']:.3f} | cycle / bound {r['best_cycle'] / r['any_path_bound']:.1%}")


# ==================================================================================================== choice
def _choice_chunk(job):
    d, kind, seeds = job
    cfg, grid, PI, _ = market(d)
    out = []
    for k in seeds:
        plan = rule(*PLAN[d], cfg.m) if kind == FIXED else None
        g1, g2, s, t, ok, *_ = session(k + 15_000_000 + kind * 100_000, kind, cfg, PI, g2=plan)
        o, _ = outcome(g1, g2, s, PI, grid, cfg)
        out.append(dict(delta=d, pair={QLEARN: "QQ", READS: "QR", FIXED: "QP"}[kind], seed=k, fixed_point=1.0, **o))
        if kind == QLEARN:                                 # two optimizers: alternate exact best responses from the learned pair
            f1, f2, done = g1.copy(), g2.copy(), False
            for _i in range(60):
                n2 = _br(_flip(f1, cfg.m), PI, d, cfg.m); n1 = _br(_flip(n2, cfg.m), PI, d, cfg.m)
                done = np.array_equal(n1, f1) and np.array_equal(n2, f2)
                f1, f2 = n1, n2
                if done:
                    break
            o, _ = outcome(f1, f2, s, PI, grid, cfg)
            out.append(dict(delta=d, pair="RR", seed=k, fixed_point=float(done), **o))
    return out


def run_choice(a):
    jobs = [(d, k, c) for d in PLAN for k in (QLEARN, READS) for c in chunks(a.sessions, a.workers)]
    jobs += [(d, FIXED, c) for d in PLAN for c in chunks(min(a.sessions, 200), a.workers)]
    rows = pmap(_choice_chunk, jobs, a.workers, "choice")
    for d in PLAN:
        cfg, grid, PI, _ = market(d)
        P = rule(*PLAN[d], cfg.m)
        R = _br(_flip(P, cfg.m), PI, d, cfg.m)             # a reactive optimizer's final reply to the commitment
        rows.append(dict(delta=d, pair="RP", seed=-1, fixed_point=1.0, **all_starts(R, P, PI, grid, cfg)))
        rows.append(dict(delta=d, pair="PP", seed=-1, fixed_point=1.0, **all_starts(P, P, PI, grid, cfg)))
    write("choice_sessions", rows)
    write("choice", [analyse(d, rows) for d in PLAN])


def payoff_matrix(d, rows):
    """A[i, j]: profit gain of a firm using algorithm i against algorithm j, order Q, R, P. C: consumer surplus."""
    f = lambda pair, key: float(np.mean([r[key] for r in rows if r["delta"] == d and r["pair"] == pair and r["fixed_point"] == 1.0]))
    sym = lambda pair: (f(pair, "d1") + f(pair, "d2")) / 2
    A = np.array([[sym("QQ"), f("QR", "d1"), f("QP", "d1")],
                  [f("QR", "d2"), sym("RR"), f("RP", "d1")],
                  [f("QP", "d2"), f("RP", "d2"), sym("PP")]])
    C = np.array([[f("QQ", "cs"), f("QR", "cs"), f("QP", "cs")], [f("QR", "cs"), f("RR", "cs"), f("RP", "cs")],
                  [f("QP", "cs"), f("RP", "cs"), f("PP", "cs")]])
    return A, C


def symmetric_equilibria(A, tol=1e-9):
    """All symmetric Nash equilibria of the symmetric game A (support enumeration) with an ESS flag."""
    n, out = len(A), []
    for r in range(1, n + 1):
        for B in itertools.combinations(range(n), r):
            M = np.zeros((r + 1, r + 1)); M[:r, :r] = A[np.ix_(B, B)]; M[:r, r] = -1; M[r, :r] = 1
            try:
                sol = np.linalg.solve(M, np.r_[np.zeros(r), 1.0])
            except np.linalg.LinAlgError:
                continue
            if (sol[:r] <= tol).any():
                continue
            x = np.zeros(n); x[list(B)] = sol[:r]
            pay = A @ x
            if pay.max() > x @ pay + 1e-9:
                continue
            best = [i for i in range(n) if pay[i] > pay.max() - 1e-9]        # ESS: x beats every other best reply y against y itself
            rng = np.random.default_rng(0)
            Y = np.zeros((4000, n)); Y[:, best] = rng.dirichlet(np.ones(len(best)), 4000)
            Y = np.vstack([Y, np.eye(n)[best]]); Y = Y[np.abs(Y - x).max(1) > 1e-6]
            ess = bool(np.all(np.einsum("ij,ij->i", x - Y, Y @ A.T) > 0)) if len(Y) else True
            out.append((x, ess))
    return out


def replicator(A, x0, T=400.0, dt=0.02):
    """x_i' = x_i [(A x)_i - x'A x]  (payoffs; with costs the sign of the bracket flips)."""
    x, path = np.array(x0, float), [np.array(x0, float)]
    f = lambda x: x * (A @ x - x @ A @ x)
    for _ in range(int(T / dt)):
        k1 = f(x); k2 = f(x + dt / 2 * k1); k3 = f(x + dt / 2 * k2); k4 = f(x + dt * k3)
        x = np.clip(x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4), 0, None); x /= x.sum(); path.append(x.copy())
    return np.array(path)


def analyse(d, rows):
    A, C = payoff_matrix(d, rows)
    E = [x for x, ess in symmetric_equilibria(A) if ess]
    x = E[0]
    rng = np.random.default_rng(1)
    ends = np.array([replicator(A, p, T=4000, dt=0.2)[-1] for p in rng.dirichlet(np.ones(3), 25)])
    return dict(delta=d, **{f"{i}{j}": A[a, b] for a, i in enumerate("QRP") for b, j in enumerate("QRP")}, n_ess=len(E), ess_Q=x[0], ess_R=x[1],
                ess_P=x[2], ess_gain=x @ A @ x, ess_cs=x @ C @ x, qq_cs=C[0, 0], replicator_to_ess=float(np.mean(np.abs(ends - x).max(1) < 1e-2)))


def summary_choice():
    R = read("choice")
    if not R:
        return
    print("\nCHOICE  row algorithm's profit gain against column algorithm (Q-learner, Reactive optimizer, Planning optimizer)")
    for r in R:
        print(f"  delta {r['delta']:.2f} |  Q: {r['QQ']:>6.3f} {r['QR']:>6.3f} {r['QP']:>6.3f}  |  R: {r['RQ']:>6.3f} {r['RR']:>6.3f} {r['RP']:>6.3f}"
              f"  |  P: {r['PQ']:>6.3f} {r['PR']:>6.3f} {r['PP']:>6.3f}  ||  ESS (Q,R,P) = ({r['ess_Q']:.2f}, {r['ess_R']:.2f}, {r['ess_P']:.2f}), {int(r['n_ess'])} ESS;"
              f" gain {r['ess_gain']:.3f} vs {r['QQ']:.3f} for two learners; CS {r['ess_cs']:.3f} vs {r['qq_cs']:.3f}; replicator -> ESS {r['replicator_to_ess']:.0%}")


# ==================================================================================================== robust
def run_robust(a):
    """Sampling error of the stable population (bootstrap over sessions) and the entry of a fourth algorithm, at delta = 0.95."""
    R = [r for r in read("choice_sessions") if r["delta"] == 0.95 and r["fixed_point"] == 1.0]
    A, _ = payoff_matrix(0.95, R)
    get = lambda pair, f: np.array([f(r) for r in R if r["pair"] == pair])
    qq, qr = get("QQ", lambda r: (r["d1"] + r["d2"]) / 2), get("QR", lambda r: (r["d1"], r["d2"]))
    rr = get("RR", lambda r: (r["d1"] + r["d2"]) / 2)
    rng = np.random.default_rng(0)
    mean = lambda x: x[rng.integers(0, len(x), len(x))].mean(axis=0)
    share, gains, hold = [], [], 0
    for _ in range(10_000):                                # entries with the planning optimizer do not vary across sessions
        B = A.copy(); B[0, 0] = mean(qq); B[0, 1], B[1, 0] = mean(qr); B[1, 1] = mean(rr)
        up, down = B[2, 0] - B[0, 0], B[0, 2] - B[2, 2]
        x = up / (up + down); share.append(x); gains.append((1 - x) * B[0, 0] + x * B[0, 2])
        hold += B[0, 0] > B[1, 0] and B[0, 1] > B[1, 1] and up > 0 and down > 0
    cfg, grid, PI, _ = market()
    m, P, F = cfg.m, rule(*PLAN[0.95], cfg.m), rule(13, 13, 0, 0, cfg.m)
    reply = all_starts(_br(_flip(F, m), PI, cfg.delta, m), F, PI, grid, cfg)                      # an exact reply to F
    L = [outcome(*session(16_000_000 + k, FIXED, cfg, PI, g2=F)[:3], PI, grid, cfg)[0] for k in range(min(a.sessions, 200))]
    learner = {k: float(np.mean([r[k] for r in L])) for k in ("d1", "d2")}
    fp, ff = all_starts(F, P, PI, grid, cfg), all_starts(F, F, PI, grid, cfg)
    B = np.zeros((4, 4)); B[:3, :3] = A
    B[3] = [learner["d2"], reply["d2"], fp["d1"], ff["d1"]]; B[:3, 3] = [learner["d1"], reply["d1"], fp["d2"]]
    x = np.zeros(4); x[2] = (A[2, 0] - A[0, 0]) / (A[2, 0] - A[0, 0] + A[0, 2] - A[2, 2]); x[0] = 1 - x[2]
    E = [(e, s) for e, s in symmetric_equilibria(B) if s]
    write("robust", [dict(planner_share=x[2], share_lo=np.percentile(share, 2.5), share_hi=np.percentile(share, 97.5), gain_lo=np.percentile(gains, 2.5),
                          gain_hi=np.percentile(gains, 97.5), conditions_hold=hold / 10_000, FQ=B[3, 0], FR=B[3, 1], FP=B[3, 2], FF=B[3, 3], QF=B[0, 3],
                          RF=B[1, 3], PF=B[2, 3], entrant_payoff=float(B[3] @ x), resident_payoff=float(x @ B @ x), n_ess=len(E),
                          matching_ess=float(any(e[3] > 1 - 1e-9 for e, _ in E)))])


def summary_robust():
    R = read("robust")
    if R:
        r = R[0]
        print(f"\nROBUST  stable population at delta = 0.95: {r['planner_share']:.1%} planners, 95% bootstrap interval {r['share_lo']:.2%} to {r['share_hi']:.2%};"
              f" mean gain {r['gain_lo']:.3f} to {r['gain_hi']:.3f}; the conditions of the proposition hold in {r['conditions_hold']:.0%} of resamples")
        print(f"  fourth algorithm, forgiving price matching E(13,13,0,0): earns {r['FQ']:.2f} against a learner, {r['FR']:.2f} against a reactive optimizer,"
              f" {r['FP']:.2f} against a planner, {r['FF']:.2f} against itself")
        print(f"  in the stable population it would earn {r['entrant_payoff']:.2f} against {r['resident_payoff']:.2f} for the residents, so it cannot enter;"
              f" a population that already uses it is {'also' if r['matching_ess'] else 'not'} evolutionarily stable ({int(r['n_ess'])} ESS in the four-strategy game)")


# ==================================================================================================== figures
def figures(a=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import figures as F
    os.makedirs(FIG, exist_ok=True)
    R = read("choice")
    if R:
        r = [x for x in R if abs(x["delta"] - 0.95) < 1e-9][0]
        A = np.array([[r[i + j] for j in "QRP"] for i in "QRP"])
        V = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3) / 2]])          # corners: Q left, R right, P top
        fig, ax = plt.subplots(1, 2, figsize=(F.W1, 1.8), gridspec_kw=dict(width_ratios=[1.1, 1.0], wspace=0.3))
        ax[0].plot(*V[[0, 1, 2, 0]].T, color=F.INK2, lw=0.9)
        for p, at in [((.92, .06, .02), .45), ((.60, .38, .02), .5), ((.28, .70, .02), .5), ((.06, .92, .02), .4), ((.02, .60, .38), .35),
                      ((.50, .25, .25), .45), ((.15, .55, .30), .4)]:
            X = replicator(A, p, T=150) @ V
            ax[0].plot(*X.T, color=F.C[0], lw=0.7)
            L = np.r_[0, np.cumsum(np.hypot(*np.diff(X, axis=0).T))]; i = min(np.searchsorted(L, at * L[-1]), len(X) - 8)
            ax[0].annotate("", X[i + 6], X[i], arrowprops=dict(arrowstyle="-|>", color=F.C[0], lw=0.6, mutation_scale=6))
        e = np.array([r["ess_Q"], r["ess_R"], r["ess_P"]]) @ V
        ax[0].plot(*e, "o", color=F.C[1], ms=4.5, zorder=5)
        ax[0].annotate(f"ESS: {r['ess_P']:.0%} planners,\n{r['ess_Q']:.0%} learners", e, xytext=(-5, 0), textcoords="offset points", ha="right", va="center",
                       fontsize=5.8, color=F.INK)
        for c, lab, off, va in zip(V, ("Q-learner", "reactive\noptimizer", "planning optimizer"), ((0, -3), (0, -3), (0, 3)), ("top", "top", "bottom")):
            ax[0].annotate(lab, c, xytext=off, textcoords="offset points", ha="center", va=va, fontsize=5.8)
        ax[0].set_aspect("equal"); ax[0].axis("off"); ax[0].set_xlim(-0.2, 1.15); ax[0].set_ylim(-0.2, 1.0)
        ax[0].set_title("(a) Replicator dynamics", pad=7, fontsize=7.5)
        d = [x["delta"] for x in R]
        ax[1].plot(d, [x["QQ"] for x in R], "-o", ms=3, color=F.C[0], label="all use Q-learning")
        ax[1].plot(d, [x["ess_gain"] for x in R], "-s", ms=3, color=F.C[1], label="firms choose (ESS)")
        ax[1].set(xlabel="$\\delta$", ylim=(0, 1.0)); ax[1].set_xticks([0.4, 0.6, 0.8, 0.95], ["0.4", "0.6", "0.8", "0.95"])
        ax[1].set_title("(b) Mean profit gain", pad=7, fontsize=7.5)
        ax[1].legend(fontsize=5.8, loc="upper left", handlelength=1.4, borderaxespad=0.1)
        F._save(fig, FIG, "R1_algorithm_choice")
    D, E = read("deter"), read("explore")
    if D and E:
        fig, ax = plt.subplots(1, 2, figsize=(F.W1, 1.6), gridspec_kw=dict(wspace=0.34))
        for t, c, lab in (("optimizer", F.C[1], "trained vs optimizer"), ("self", F.C[0], "trained vs itself")):
            X = [r for r in D if r["trained"] == t]
            ax[0].plot(RIVAL_D, [np.mean([r[f"d{q:g}"] for r in X]) for q in RIVAL_D], "-o", ms=2.5, color=c, label=lab)
        ax[0].axvline(0.95, color=F.INK2, lw=0.7, ls=":"); ax[0].set(xlabel="rival's discount factor", ylabel="profit gain", ylim=(-0.1, 1.0))
        ax[0].set_title("(a) Learner vs other rivals", pad=3, fontsize=7); ax[0].legend(fontsize=5.6, loc="upper left", borderaxespad=0.1)
        ms = sorted({int(r["m"]) for r in E})
        for x, c, lab in (("equal", F.C[2], "equal exploration"), ("fixed", F.C[0], "$\\beta$ fixed")):
            pts = [(m, [r["gain"] for r in E if int(r["m"]) == m and r["market"] == "QQ" and (r["exploration"] == x or m == 15)]) for m in ms]
            pts = [(m, g) for m, g in pts if g]
            ax[1].errorbar(range(len(pts)), [np.mean(g) for _, g in pts], yerr=[ci(g) for _, g in pts], fmt="-o", ms=2.5, lw=1.1, color=c, label=lab)
        ax[1].set_xticks(range(len(ms)), [str(m) for m in ms]); ax[1].set(xlabel="prices in the grid", ylim=(0.6, 1.0))
        ax[1].set_title("(b) Two learners, finer grids", pad=3, fontsize=7); ax[1].legend(fontsize=5.6, loc="lower left")
        F._save(fig, FIG, "R2_checks")


# ==================================================================================================== main
def summary(a=None):
    summary_beliefs(); summary_observe(); summary_deter(); summary_explore(); summary_choice(); summary_robust(); summary_bound()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["choice", "observe", "deter", "explore", "bound", "beliefs", "robust", "all", "summary", "figures"])
    ap.add_argument("--sessions", type=int, default=1000)
    ap.add_argument("--grids", type=int, nargs="+", default=[15, 25])
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    runs = dict(beliefs=run_beliefs, observe=run_observe, deter=run_deter, explore=run_explore, choice=run_choice, robust=run_robust, bound=run_bound)
    if a.cmd in runs or a.cmd == "all":
        warm_up()
        for name in (runs if a.cmd == "all" else [a.cmd]):
            runs[name](a)
    if a.cmd == "figures" or a.cmd == "all":
        figures()
    if a.cmd != "figures":
        summary() if a.cmd in ("all", "summary") else globals()[f"summary_{a.cmd}"]()


if __name__ == "__main__":
    main()
