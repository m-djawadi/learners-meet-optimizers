"""
Robustness markets and the planning optimizer (paper Sections VI and VII). Two long computations that test the
learner-vs-optimizer results of pilot_coercion.py and pilot_scratch.py.

S1 grid     Robustness to the price grid and to product differentiation. de Moraes & De Losso (2026) find that Q-vs-Q
            collusion falls as the grid gets finer. For every market we run, from scratch and with the same seeds:
              qq  Q-learner vs Q-learner (Calvano et al.)
              qo  Q-learner vs exact optimizer that re-computes its best response every K periods
              oo  rational polishing: alternating exact best responses starting from the qq strategies
            and the coercion index of each learner (its long-run profit gain when a fresh exact optimizer replies to its
            frozen strategy, starting from the competitive state). Default markets: m = 15, 25, 50 prices (mu = 0.25)
            and mu = 0.1, 0.5 (m = 15).

S2 commit   A forward-looking optimizer. Instead of best-responding to the learner's current strategy, the optimizer
            commits to the strategy that maximises its own long-run profit GIVEN that the learner ends up best-responding
            to it (a Stackelberg leader facing a learner). Search, for each delta:
              const   every constant price (commitment without threats)
              rule    two families of reactive rules indexed by (own price a, target price b for the rival, punishment
                      price k): "play a if the rival's last price was b (or >= b), else k"
              sa      simulated annealing over the full strategy (one price for each of the m^2 states), restarted from
                      the best rules and from random strategies
            Leader objective: long-run profit gain averaged over all starting states, with the follower's exact best
            response. Validation: fresh Q-learners (Calvano parameters) play each best commitment, so we see whether real
            learners deliver what the exact model predicts.

Usage
  python src/paper_suite.py grid   [--sessions 1000] [--grids 15 25 50] [--mus 0.1 0.5] [--K 10000]
  python src/paper_suite.py commit [--deltas 0.4 0.5 0.65 0.8 0.9 0.95] [--restarts 24] [--iters 200000] [--validate 1000]
  python src/paper_suite.py grid --grids 100 --mus 0.25 --sessions 300      (optional overnight run: 100 prices)
  python src/paper_suite.py all            (both, then figures)
  python src/paper_suite.py summary | figures
  add --workers N for the number of processes (default: all cores).
Outputs: results/suite_*.csv, results/suite_commit_policies.npz, figures/S1_*, S2_* (PDF + PNG).
Each market of S1 is written to disk as soon as it finishes, so an interrupted run keeps what it has done.
"""
import argparse, os, csv, time
import numpy as np
from numba import njit
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import calvano as cv
import novelty as nv

RES, FIG = nv.RES, nv.FIG
TOL = 1e-6                       # exact-equilibrium tolerance (same as novelty.py)
MAX_PERIODS = 50_000_000


# ============================================================================================ shared tools
def market(m=15, mu=0.25, delta=0.95):
    cfg = cv.Config(m=m, mu=mu, delta=delta)
    grid, PI1, PI2 = cv.build_market(cfg)
    return cfg, grid, PI1, PI2


def gain(pi, cfg):
    return cv.profit_gain(pi, cfg)


@njit(cache=True)
def _policy_value(PIown, g_own, g_rival, delta, m, own_is_row, tol):
    """Value of a deterministic own strategy against a deterministic rival strategy (Gauss-Seidel evaluation)."""
    S = m * m
    V = np.zeros(S)
    for _ in range(10_000_000):
        diff = 0.0
        for s in range(S):
            a = g_own[s]; b = g_rival[s]
            if own_is_row:
                v = PIown[a, b] + delta * V[a * m + b]
            else:
                v = PIown[b, a] + delta * V[b * m + a]
            d = abs(v - V[s])
            if d > diff:
                diff = d
            V[s] = v
        if diff < tol:
            break
    return V


@njit(cache=True)
def _all_starts(g1, g2, PI1, PI2, grid, m):
    """Long-run (limit-cycle) profits and mean price reached from EVERY starting state, in one pass over the
    functional graph s -> g1[s]*m + g2[s]."""
    S = m * m
    status = np.zeros(S, np.int64)
    pos = np.zeros(S, np.int64)
    path = np.empty(S, np.int64)
    v1 = np.zeros(S); v2 = np.zeros(S); pr = np.zeros(S)
    for s0 in range(S):
        if status[s0] == 2:
            continue
        n = 0
        s = s0
        while status[s] == 0:
            status[s] = 1; pos[s] = n; path[n] = s; n += 1
            s = g1[s] * m + g2[s]
        if status[s] == 1:                          # a new cycle closes at s
            k0 = pos[s]
            a = 0.0; b = 0.0; c = 0.0
            for i in range(k0, n):
                u = path[i]; x = g1[u]; y = g2[u]
                a += PI1[x, y]; b += PI2[x, y]; c += 0.5 * (grid[x] + grid[y])
            L = n - k0
            a /= L; b /= L; c /= L
        else:                                       # joined a path already resolved
            a = v1[s]; b = v2[s]; c = pr[s]
        for i in range(n):
            u = path[i]; v1[u] = a; v2[u] = b; pr[u] = c; status[u] = 2
    return v1, v2, pr


def br(PIown, g_rival, delta, m, own_is_row, g_cur=None):
    """Exact best-response strategy; ties are broken in favour of the current action when one is given."""
    Q = cv._best_response_values(PIown, np.ascontiguousarray(g_rival, dtype=np.int64), delta, m, own_is_row, 1e-11)
    best = Q.max(1)
    new = Q.argmax(1).astype(np.int64)
    if g_cur is not None:
        keep = Q[np.arange(m * m), g_cur] >= best - 1e-9 * np.abs(best)
        new = np.where(keep, g_cur, new).astype(np.int64)
    return new


def _side(PIown, g_own, g_rival, delta, m, row, cyc):
    """Exploitability (exact best-response gain, averaged over the cycle) and the one-shot on-path test of one firm."""
    V = _policy_value(PIown, g_own, g_rival, delta, m, row, 1e-12)
    vstar = cv._best_response_values(PIown, g_rival, delta, m, row, 1e-12).max(1)
    eta = float(np.mean((vstar[cyc] - V[cyc]) / np.abs(V[cyc])))
    acts = np.arange(m)
    ok = True
    for s in cyc:
        b = g_rival[s]
        if row:
            q = PIown[acts, b] + delta * V[acts * m + b]
        else:
            q = PIown[b, acts] + delta * V[b * m + acts]
        if (q.max() - V[s]) / abs(q.max()) > 1e-9:
            ok = False
    return eta, ok


def evaluate(g1, g2, s, PI1, PI2, grid, cfg):
    m = cfg.m
    cyc = np.array(cv.limit_cycle(g1, g2, int(s), m))
    o = cv.cycle_outcome(cyc, g1, g2, PI1, PI2, grid, m)
    e1, ok1 = _side(PI1, g1, g2, cfg.delta, m, True, cyc)
    e2, ok2 = _side(PI2, g2, g1, cfg.delta, m, False, cyc)
    d1, d2 = gain(o["pi1"], cfg), gain(o["pi2"], cfg)
    return dict(d1=d1, d2=d2, gain=(d1 + d2) / 2, price=(o["p1"] + o["p2"]) / 2, cycle=len(cyc), eta1=e1, eta2=e2,
                exact=float(e1 <= TOL and e2 <= TOL), onpath=float(ok1 and ok2)), cyc


def outcome(g1, g2, s0, PI1, PI2, grid, cfg):
    cyc = cv.limit_cycle(g1, g2, int(s0), cfg.m)
    o = cv.cycle_outcome(cyc, g1, g2, PI1, PI2, grid, cfg.m)
    return gain(o["pi1"], cfg), gain(o["pi2"], cfg), (o["p1"] + o["p2"]) / 2


def polish(g1, g2, PI1, PI2, cfg, max_it=60):
    """Alternating exact best responses until neither strategy changes (an exact equilibrium) or a repeat."""
    m, d = cfg.m, cfg.delta
    seen = set()
    for it in range(max_it):
        key = g1.tobytes() + g2.tobytes()
        if key in seen:
            return g1, g2, "cycle", it
        seen.add(key)
        n2 = br(PI2, g1, d, m, False, g2)
        n1 = br(PI1, n2, d, m, True, g1)
        if (n1 == g1).all() and (n2 == g2).all():
            return g1, g2, "equilibrium", it
        g1, g2 = n1, n2
    return g1, g2, "no fixed point", max_it


def _parallel(fn, jobs, workers, desc, units):
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex, \
            tqdm(total=sum(units(j) for j in jobs), desc=desc, unit="session", dynamic_ncols=True, smoothing=0.05) as bar:
        futs = {ex.submit(fn, j): units(j) for j in jobs}
        for f in as_completed(futs):
            rows += f.result(); bar.update(futs[f])
    return rows


def _write(path, rows, mode="w"):
    os.makedirs(RES, exist_ok=True)
    new = mode == "w" or not os.path.exists(path)
    with open(path, mode, newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if new:
            w.writeheader()
        w.writerows(rows)


def _read(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    def conv(v):
        if v in ("True", "False"):
            return float(v == "True")
        try:
            return float(v)
        except ValueError:
            return v
    return [{k: conv(v) for k, v in r.items()} for r in rows]


def _warm_up():
    nv._warm_up()
    cfg, grid, PI1, PI2 = market()
    g = np.zeros(cfg.m ** 2, np.int64)
    _policy_value(PI1, g, g, 0.95, cfg.m, True, 1e-6)
    _all_starts(g, g, PI1, PI2, grid, cfg.m)


# ============================================================================================ S1 grid robustness
def _grid_chunk(args):
    m, mu, seeds, K = args
    cfg, grid, PI1, PI2 = market(m, mu)
    kN, kM, _ = nv.grid_benchmarks(PI1)
    sN = kN * m + kN
    out = []
    for seed in seeds:
        r = dict(m=m, mu=mu, seed=int(seed))
        # qq: Calvano et al. from scratch (seeds 0..n-1 reproduce run.py's baseline at m = 15, mu = 0.25)
        Q1, Q2 = cv.initial_q(PI1, PI2, cfg)
        s, T, conv = cv.run_session(int(seed), cfg.alpha, cfg.beta, cfg.delta, PI1, PI2, Q1, Q2, m,
                                    cfg.conv_periods, MAX_PERIODS)
        g1, g2 = Q1.argmax(1).astype(np.int64), Q2.argmax(1).astype(np.int64)
        e, cyc = evaluate(g1, g2, s, PI1, PI2, grid, cfg)
        r.update({f"qq_{k}": v for k, v in e.items()}); r["qq_periods"] = T; r["qq_converged"] = float(conv)
        h2 = br(PI2, g1, cfg.delta, m, False)
        r["qq_coerce_learner"], r["qq_coerce_replier"], r["qq_coerce_price"] = outcome(g1, h2, sN, PI1, PI2, grid, cfg)
        # oo: rational polishing from the learned strategies
        p1, p2, status, it = polish(g1, g2, PI1, PI2, cfg)
        r["oo_status"], r["oo_rounds"] = status, it
        if status == "equilibrium":
            r["oo_gain"] = outcome(p1, p2, cyc[0], PI1, PI2, grid, cfg)[:2]
            r["oo_gain"] = sum(r["oo_gain"]) / 2
        else:
            r["oo_gain"] = np.nan
        # qo: fresh Q-learner vs exact optimizer re-optimising every K periods
        Q1, _ = cv.initial_q(PI1, PI2, cfg)
        g2 = br(PI2, Q1.argmax(1), cfg.delta, m, False)
        s0 = int(np.random.default_rng(int(seed) + 7_000_000).integers(0, m * m))
        s, T, conv, nbr = cv.run_vs_rival(int(seed) + 70_000_000, cfg.alpha, cfg.beta, cfg.delta, PI1, PI2, Q1, g2, m,
                                          cfg.conv_periods, MAX_PERIODS, 1.0, s0, K, True)
        h1 = Q1.argmax(1).astype(np.int64)
        e, _ = evaluate(h1, g2, s, PI1, PI2, grid, cfg)
        r.update({f"qo_{k}": v for k, v in e.items()}); r["qo_periods"] = T; r["qo_converged"] = float(conv)
        f2 = br(PI2, h1, cfg.delta, m, False)
        r["qo_coerce_learner"], r["qo_coerce_replier"], r["qo_coerce_price"] = outcome(h1, f2, sN, PI1, PI2, grid, cfg)
        out.append(r)
    return out


def run_grid(a):
    _warm_up()
    markets = [(m, 0.25) for m in a.grids] + [(15, mu) for mu in a.mus if mu != 0.25]
    path = os.path.join(RES, "suite_grid.csv")
    done = set()
    if os.path.exists(path) and not a.fresh:
        done = {(int(r["m"]), r["mu"]) for r in _read(path)}
    elif os.path.exists(path):
        os.remove(path)
    for m, mu in markets:
        if (m, mu) in done:
            print(f"  m={m}, mu={mu}: already in {path}, skipped (use --fresh to redo)")
            continue
        # every finished chunk is appended to a partial file, so an interrupted market resumes where it stopped
        part = os.path.join(RES, f"suite_grid_partial_m{m}_mu{mu:g}.csv")
        have = {int(r["seed"]) for r in _read(part)} if os.path.exists(part) and not a.fresh else set()
        if a.fresh and os.path.exists(part):
            os.remove(part)
        todo = [s for s in range(a.sessions) if s not in have]
        if have:
            print(f"  m={m}, mu={mu}: resuming, {len(have)} sessions already done")
        per = 1 if m >= 50 else max(1, min(10, a.sessions // (4 * a.workers)))   # large grids: report every session
        jobs = [(m, mu, list(c), a.K) for c in np.array_split(np.array(todo, int), max(len(todo) // per, 1))
                if len(c)]
        with ProcessPoolExecutor(max_workers=a.workers) as ex, \
                tqdm(total=a.sessions, initial=len(have), desc=f"S1 m={m} mu={mu}", unit="session",
                     dynamic_ncols=True, smoothing=0.05) as bar:
            futs = {ex.submit(_grid_chunk, j): len(j[2]) for j in jobs}
            for f in as_completed(futs):
                _write(part, f.result(), mode="a"); bar.update(futs[f])
        rows = sorted(_read(part), key=lambda r: r["seed"])
        rows = [{k: (int(v) if k in ("m", "seed") else v) for k, v in r.items()} for r in rows]
        _write(path, rows, mode="a")
        os.remove(part)
    summary_grid()


def summary_grid():
    path = os.path.join(RES, "suite_grid.csv")
    if not os.path.exists(path):
        return
    rows = _read(path)
    out = []
    print(f"\nS1  ROBUSTNESS  (gain: 0 = Nash, 1 = monopoly; coercion = learner's gain when a fresh exact optimizer replies)")
    print(f"{'market':>16}{'n':>6} |{'qq gain':>9}{'exact':>7}{'expl%':>7}{'coerce':>8} |{'qo gain':>9}{'exact':>7}"
          f"{'expl%':>7}{'coerce':>8}{'learner':>9}{'optim.':>8} |{'oo gain':>9}{'eq.':>6}")
    for key in sorted({(r["m"], r["mu"]) for r in rows}):
        R = [r for r in rows if (r["m"], r["mu"]) == key]
        f = lambda k: np.array([r[k] for r in R], float)
        rec = dict(m=int(key[0]), mu=key[1], sessions=len(R),
                   qq_gain=f("qq_gain").mean(), qq_gain_ci95=nv._ci(f("qq_gain"))[1], qq_exact=f("qq_exact").mean(),
                   qq_onpath=f("qq_onpath").mean(), qq_learner_expl_pct=100 * np.r_[f("qq_eta1"), f("qq_eta2")].mean(),
                   qq_coerce_learner=f("qq_coerce_learner").mean(), qq_coerce_replier=f("qq_coerce_replier").mean(),
                   qq_coerce_price=f("qq_coerce_price").mean(), qq_converged=f("qq_converged").mean(),
                   qo_gain=f("qo_gain").mean(), qo_gain_ci95=nv._ci(f("qo_gain"))[1], qo_exact=f("qo_exact").mean(),
                   qo_learner_expl_pct=100 * f("qo_eta1").mean(), qo_learner=f("qo_d1").mean(),
                   qo_optimizer=f("qo_d2").mean(), qo_coerce_learner=f("qo_coerce_learner").mean(),
                   qo_converged=f("qo_converged").mean(),
                   oo_gain=np.nanmean(f("oo_gain")), oo_equilibrium=np.mean([r["oo_status"] == "equilibrium" for r in R]))
        out.append(rec)
        print(f"{'m=%d mu=%.2f' % key:>16}{len(R):>6} |{rec['qq_gain']:>9.3f}{rec['qq_exact']:>7.1%}"
              f"{rec['qq_learner_expl_pct']:>7.1f}{rec['qq_coerce_learner']:>8.3f} |{rec['qo_gain']:>9.3f}"
              f"{rec['qo_exact']:>7.0%}{rec['qo_learner_expl_pct']:>7.1f}{rec['qo_coerce_learner']:>8.3f}"
              f"{rec['qo_learner']:>9.3f}{rec['qo_optimizer']:>8.3f} |{rec['oo_gain']:>9.3f}{rec['oo_equilibrium']:>6.0%}")
    _write(os.path.join(RES, "suite_grid_summary.csv"), out)


# ============================================================================================ S2 forward-looking optimizer
def _leader_score(gL, PI1, PI2, grid, cfg, V=None, gF=None):
    """Leader = firm 2 commits to gL; follower = firm 1 plays its exact best response. Returns the leader's and the
    follower's long-run profit gains and the mean price, averaged over all starting states."""
    m = cfg.m
    if V is None:
        V = np.zeros(m * m); gF = np.zeros(m * m, np.int64)
    cv._br_policy_ws(PI1, gL, cfg.delta, m, True, 1e-10, V, gF)
    v1, v2, pr = _all_starts(gF, gL, PI1, PI2, grid, m)
    return gain(v2.mean(), cfg), gain(v1.mean(), cfg), pr.mean(), gF


def _rule(kind, a, b, k, m):
    rival_last = np.arange(m * m) // m            # firm 1's last price index in each state
    hit = rival_last == b if kind == "match" else rival_last >= b
    return np.where(hit, a, k).astype(np.int64)


def _search_rules(cfg, PI1, PI2, grid):
    m = cfg.m
    best = {"const": (-np.inf, None), "rule": (-np.inf, None)}
    ranked = []
    for a in range(m):
        gL = np.full(m * m, a, np.int64)
        L, F, P, _ = _leader_score(gL, PI1, PI2, grid, cfg)
        if L > best["const"][0]:
            best["const"] = (L, gL)
    for kind in ("match", "atleast"):
        for a in range(m):
            for b in range(m):
                for k in range(m):
                    gL = _rule(kind, a, b, k, m)
                    L, F, P, _ = _leader_score(gL, PI1, PI2, grid, cfg)
                    ranked.append((L, kind, a, b, k))
    ranked.sort(key=lambda x: -x[0])
    L, kind, a, b, k = ranked[0]
    best["rule"] = (L, _rule(kind, a, b, k, m))
    return best, ranked[:20]


def _anneal(args):
    delta, start, seed, iters = args
    cfg, grid, PI1, PI2 = market(delta=delta)
    m, S = cfg.m, cfg.m ** 2
    rng = np.random.default_rng(seed)
    gL = start.copy() if start is not None else rng.integers(0, m, S).astype(np.int64)
    V = np.zeros(S); gF = np.zeros(S, np.int64)
    cur, _, _, _ = _leader_score(gL, PI1, PI2, grid, cfg, V, gF)
    best, bestg = cur, gL.copy()
    T0, T1 = 0.05, 1e-4
    for i in range(iters):
        T = T0 * (T1 / T0) ** (i / max(iters - 1, 1))
        s = int(rng.integers(0, S)); old = gL[s]; new = int(rng.integers(0, m))
        if new == old:
            continue
        Vs, gFs = V.copy(), gF.copy()
        gL[s] = new
        val, _, _, _ = _leader_score(gL, PI1, PI2, grid, cfg, V, gF)
        if val >= cur or rng.random() < np.exp((val - cur) / T):
            cur = val
            if val > best:
                best, bestg = val, gL.copy()
        else:
            gL[s] = old; V[:] = Vs; gF[:] = gFs
    return delta, seed, best, bestg


def _validate_chunk(args):
    delta, name, gL, seeds = args
    cfg, grid, PI1, PI2 = market(delta=delta)
    m = cfg.m
    out = []
    for seed in seeds:
        Q1, _ = cv.initial_q(PI1, PI2, cfg)
        g2 = gL.copy()
        s0 = int(np.random.default_rng(int(seed) + 8_000_000).integers(0, m * m))
        s, T, conv, _ = cv.run_vs_rival(int(seed) + 80_000_000, cfg.alpha, cfg.beta, cfg.delta, PI1, PI2, Q1, g2, m,
                                        cfg.conv_periods, MAX_PERIODS, 1.0, s0, 0, False)
        h1 = Q1.argmax(1).astype(np.int64)
        e, _ = evaluate(h1, g2, s, PI1, PI2, grid, cfg)
        out.append(dict(delta=delta, commitment=name, seed=int(seed), periods=T, converged=float(conv),
                        leader=e["d2"], follower=e["d1"], gain=e["gain"], price=e["price"],
                        follower_expl=e["eta1"], follower_exact_br=float(e["eta1"] <= TOL)))
    return out


def run_commit(a):
    _warm_up()
    t0 = time.time()
    search, policies = [], {}
    starts = {}
    print("S2 stage 1: constant prices and reactive rules (exhaustive)")
    for d in a.deltas:
        cfg, grid, PI1, PI2 = market(delta=d)
        best, top = _search_rules(cfg, PI1, PI2, grid)
        for name in ("const", "rule"):
            L, gL = best[name]
            Lx, F, P, _ = _leader_score(gL, PI1, PI2, grid, cfg)
            search.append(dict(delta=d, commitment=name, leader=Lx, follower=F, price=P))
            policies[f"{name}_{d}"] = gL
        L, kind, aa, b, k = top[0]
        print(f"  delta={d:.2f}: best constant price -> leader {best['const'][0]:.3f}; best rule '{kind}' "
              f"(a={aa}, b={b}, k={k}) -> leader {L:.3f}   [{time.time()-t0:.0f}s]")
        starts[d] = [_rule(kd, x, y, z, cfg.m) for _, kd, x, y, z in top[:3]]
    print("S2 stage 2: simulated annealing over full strategies")
    jobs = []
    for d in a.deltas:
        for r in range(a.restarts):
            st = starts[d][r] if r < len(starts[d]) else None
            jobs.append((d, st, 1000 * r + int(100 * d), a.iters))
    res = {}
    with ProcessPoolExecutor(a.workers) as ex, tqdm(total=len(jobs), desc="S2 anneal", unit="restart") as bar:
        for f in as_completed([ex.submit(_anneal, j) for j in jobs]):
            d, seed, val, g = f.result(); bar.update(1)
            if d not in res or val > res[d][0]:
                res[d] = (val, g)
    for d in a.deltas:
        cfg, grid, PI1, PI2 = market(delta=d)
        gL = res[d][1]
        L, F, P, gF = _leader_score(gL, PI1, PI2, grid, cfg)
        search.append(dict(delta=d, commitment="sa", leader=L, follower=F, price=P))
        policies[f"sa_{d}"] = gL
    _write(os.path.join(RES, "suite_commit_search.csv"), search)
    np.savez(os.path.join(RES, "suite_commit_policies.npz"), **policies)
    print("S2 stage 3: fresh Q-learners against each best commitment")
    jobs = []
    for d in a.deltas:
        for name in ("const", "rule", "sa"):
            for c in np.array_split(np.arange(a.validate), max(a.validate // 10, 1)):
                jobs.append((d, name, policies[f"{name}_{d}"], list(c)))
    rows = _parallel(_validate_chunk, jobs, a.workers, "S2 validate", lambda j: len(j[3]))
    rows.sort(key=lambda r: (r["delta"], r["commitment"], r["seed"]))
    _write(os.path.join(RES, "suite_commit_validate.csv"), rows)
    summary_commit()


def summary_commit():
    ps, pv = os.path.join(RES, "suite_commit_search.csv"), os.path.join(RES, "suite_commit_validate.csv")
    if not os.path.exists(ps):
        return
    S = _read(ps)
    V = _read(pv) if os.path.exists(pv) else []
    cfg, grid, PI1, PI2 = market()
    b = cfg.benchmarks
    out = []
    print(f"\nS2  FORWARD-LOOKING OPTIMIZER (commits; the follower learns a best response). "
          f"Nash price {b['p_nash']:.3f}, monopoly price {b['p_mono']:.3f}")
    print(f"{'delta':>6}{'commitment':>12} | exact follower: {'leader':>7}{'follower':>9}{'price':>7} |"
          f" Q-learners: {'leader':>7}{'follower':>9}{'price':>7}{'exact BR':>9}{'expl%':>7}")
    names = {"const": "no threats", "rule": "best rule", "sa": "annealed"}
    for r in S:
        R = [v for v in V if v["delta"] == r["delta"] and v["commitment"] == r["commitment"]]
        f = lambda k: np.array([v[k] for v in R], float)
        rec = dict(delta=r["delta"], commitment=r["commitment"], exact_leader=r["leader"],
                   exact_follower=r["follower"], exact_price=r["price"])
        line = (f"{r['delta']:>6.2f}{names[r['commitment']]:>12} | {'':>16}{r['leader']:>7.3f}{r['follower']:>9.3f}"
                f"{r['price']:>7.3f} |")
        if R:
            rec.update(learners=len(R), q_leader=f("leader").mean(), q_leader_ci95=nv._ci(f("leader"))[1],
                       q_follower=f("follower").mean(), q_price=f("price").mean(),
                       q_follower_exact_br=f("follower_exact_br").mean(), q_follower_expl_pct=100 * f("follower_expl").mean())
            line += (f" {'':>11}{rec['q_leader']:>7.3f}{rec['q_follower']:>9.3f}{rec['q_price']:>7.3f}"
                     f"{rec['q_follower_exact_br']:>9.0%}{rec['q_follower_expl_pct']:>7.1f}")
        print(line)
        out.append(rec)
    _write(os.path.join(RES, "suite_commit_summary.csv"), out)


# ============================================================================================ figures
def figures(a=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import figures as F
    os.makedirs(FIG, exist_ok=True)
    p = os.path.join(RES, "suite_grid_summary.csv")
    if os.path.exists(p):
        R = _read(p)
        R.sort(key=lambda r: (r["mu"] != 0.25, r["m"], r["mu"]))
        labels = [f"{int(r['m'])} prices" if r["mu"] == 0.25 else f"$\\mu$={r['mu']:g}" for r in R]
        x = np.arange(len(R)); w = 0.26
        fig, ax = plt.subplots(1, 3, figsize=(F.W2, 2.1), gridspec_kw=dict(wspace=0.35))
        for j, (k, lab, c) in enumerate([("qq_gain", "Q vs Q", F.C[0]), ("qo_gain", "Q vs optimizer", F.C[1]),
                                         ("oo_gain", "optimizer vs optimizer", F.C[2])]):
            ax[0].bar(x + (j - 1) * w, [r[k] for r in R], w, color=c, label=lab)
        ax[0].set(ylabel="profit gain $\\Delta$", title="(a) Collusion")
        h, l = ax[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.99), fontsize=6.5)
        for j, (k, lab, c) in enumerate([("qq_learner_expl_pct", "Q vs Q", F.C[0]),
                                         ("qo_learner_expl_pct", "Q vs optimizer", F.C[1])]):
            ax[1].bar(x + (j - 0.5) * w, [r[k] for r in R], w, color=c, label=lab)
        ax[1].set(ylabel="learner exploitability (%)", title="(b) Exploitability")
        for j, (k, lab, c) in enumerate([("qq_coerce_learner", "Q vs Q learner", F.C[0]),
                                         ("qo_coerce_learner", "Q vs optimizer learner", F.C[1])]):
            ax[2].bar(x + (j - 0.5) * w, [r[k] for r in R], w, color=c, label=lab)
        ax[2].set(ylabel="learner's gain vs exact reply", title="(c) Coercion index")
        for axx in ax:
            axx.set_xticks(x, labels, fontsize=6, rotation=40, ha="right", rotation_mode="anchor")
        F._save(fig, FIG, "S1_robustness")
    p = os.path.join(RES, "suite_commit_summary.csv")
    if os.path.exists(p):
        R = _read(p)
        fig, ax = plt.subplots(1, 2, figsize=(F.W2 * 0.8, 2.2), gridspec_kw=dict(wspace=0.35))
        cfg, grid, PI1, PI2 = market(); b = cfg.benchmarks
        styles = [("const", "no threats", F.C[2], "-", "o"), ("rule", "best rule", F.C[3], "-", "s"),
                  ("sa", "annealed", F.C[1], ":", "x")]
        for name, lab, c, ls, mk in styles:
            Rn = sorted([r for r in R if r["commitment"] == name], key=lambda r: r["delta"])
            if not Rn:
                continue
            d = [r["delta"] for r in Rn]
            q = "q_leader" in Rn[0]
            ax[0].plot(d, [r["q_leader" if q else "exact_leader"] for r in Rn], ls=ls, marker=mk, ms=3, color=c,
                       label=f"optimizer ({lab})")
            ax[0].plot(d, [r["q_follower" if q else "exact_follower"] for r in Rn], ls="--", marker=mk, ms=3,
                       color=c, mfc="white", alpha=0.8, label=f"Q-learner ({lab})")
            ax[1].plot(d, [r["q_price" if q else "exact_price"] for r in Rn], ls=ls, marker=mk, ms=3, color=c,
                       label=f"commitment: {lab}")
        # reference prices from earlier runs, if present: Q vs Q (novelty.py N2) and Q vs reactive optimizer (pilots)
        dmin = min(r["delta"] for r in R)
        refs = []
        pq = os.path.join(RES, "novelty_delta.csv")
        if os.path.exists(pq):
            Q = _read(pq)
            ds = sorted({r["delta"] for r in Q if r["delta"] >= dmin - 1e-9})
            refs.append(("Q vs Q", ds, [np.mean([(r["p1"] + r["p2"]) / 2 for r in Q if r["delta"] == x]) for x in ds], F.INK2))
        pts = []
        for fn in ("pilot_scratch_delta.csv", "pilot_scratch.csv"):
            pp = os.path.join(RES, fn)
            if os.path.exists(pp):
                pts += [r for r in _read(pp) if r.get("K") == 10000 and r.get("delta", 0.95) >= dmin - 1e-9]
        if pts:
            ds = sorted({r.get("delta", 0.95) for r in pts})
            refs.append(("Q vs reactive optimizer", ds,
                         [np.mean([(r["p1"] + r["p2"]) / 2 for r in pts if r.get("delta", 0.95) == x]) for x in ds], F.C[0]))
        for lab, ds, ys, c in refs:
            ax[1].plot(ds, ys, "-", lw=0.9, color=c, alpha=0.8, label=lab)
        for v, lab, ls in [(b["p_nash"], "Nash", "--"), (b["p_mono"], "monopoly", "-.")]:
            ax[1].axhline(v, color=F.INK2, lw=0.6, ls=ls)
            ax[1].annotate(lab, (1.0, v), xycoords=("axes fraction", "data"), xytext=(-2, 2),
                           textcoords="offset points", ha="right", fontsize=6, color=F.INK2)
        ax[0].axhline(0, color=F.RULE, lw=0.6)
        ax[0].set(xlabel="$\\delta$", ylabel="profit gain $\\Delta$", title="(a) Profits against Q-learners")
        ax[1].set(xlabel="$\\delta$", ylabel="mean market price", title="(b) Prices")
        ax[0].legend(fontsize=5.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.28))
        ax[1].legend(fontsize=5.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.28))
        F._save(fig, FIG, "S2_commitment")


# ============================================================================================ main
def summary(a=None):
    summary_grid(); summary_commit()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["grid", "commit", "all", "summary", "figures"])
    ap.add_argument("--sessions", type=int, default=1000)
    ap.add_argument("--grids", type=int, nargs="+", default=[15, 25, 50])
    ap.add_argument("--mus", type=float, nargs="+", default=[0.1, 0.5])
    ap.add_argument("--K", type=int, default=10_000)
    ap.add_argument("--fresh", action="store_true", help="S1: discard markets already on disk")
    ap.add_argument("--deltas", type=float, nargs="+", default=[0.4, 0.5, 0.65, 0.8, 0.9, 0.95])
    ap.add_argument("--restarts", type=int, default=24)
    ap.add_argument("--iters", type=int, default=200_000)
    ap.add_argument("--validate", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    t0 = time.time()
    if a.cmd in ("grid", "all"):
        run_grid(a)
    if a.cmd in ("commit", "all"):
        run_commit(a)
    if a.cmd == "summary":
        summary()
    if a.cmd in ("figures", "all"):
        figures()
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
