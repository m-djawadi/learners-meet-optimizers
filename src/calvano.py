"""
Core model for the replication of
    Calvano, Calzolari, Denicolo & Pastorello (2020),
    "Artificial Intelligence, Algorithmic Pricing, and Collusion", American Economic Review 110(10).

Everything that is a modelling choice of the paper lives in `Config` so it can be checked line by line
against the paper. Baseline values:
    n = 2 firms, logit demand with a_i = 2, a_0 = 0, mu = 0.25, marginal cost c = 1
    m = 15 prices on [p_N - xi (p_M - p_N), p_M + xi (p_M - p_N)], xi = 0.1
    one-period memory (state = last period's price pair), delta = 0.95
    Q-learning, alpha = 0.15, epsilon-greedy with epsilon_t = exp(-beta t), beta = 4e-6
    Q_0(s, a) = average one-period profit against a uniformly random rival / (1 - delta)
    convergence: every firm's greedy strategy unchanged for 100,000 consecutive periods (cap 1e9 periods)
    1,000 sessions per parameter point
"""
from dataclasses import dataclass, field
import numpy as np
from numba import njit
from scipy.optimize import minimize_scalar


# ----------------------------------------------------------------------------------------------------------------
# Market
# ----------------------------------------------------------------------------------------------------------------
@dataclass
class Config:
    a: float = 2.0            # product quality index (both firms)
    a0: float = 0.0           # outside good
    mu: float = 0.25          # horizontal differentiation
    c: float = 1.0            # marginal cost
    m: int = 15               # number of prices in the grid
    xi: float = 0.1           # grid extension beyond [p_N, p_M]
    delta: float = 0.95       # discount factor
    alpha: float = 0.15       # learning rate
    beta: float = 4e-6        # exploration decay
    conv_periods: int = 100_000
    max_periods: int = 1_000_000_000
    benchmarks: dict = field(default_factory=dict, repr=False)


def demand(p1, p2, cfg):
    e1, e2, e0 = np.exp((cfg.a - p1) / cfg.mu), np.exp((cfg.a - p2) / cfg.mu), np.exp(cfg.a0 / cfg.mu)
    tot = e1 + e2 + e0
    return e1 / tot, e2 / tot


def profit(p1, p2, cfg):
    q1, q2 = demand(p1, p2, cfg)
    return (p1 - cfg.c) * q1, (p2 - cfg.c) * q2


def consumer_surplus(p1, p2, cfg):
    """Expected consumer surplus per consumer of the logit model (log-sum formula, up to an additive constant)."""
    return cfg.mu * np.log(np.exp(cfg.a0 / cfg.mu) + np.exp((cfg.a - p1) / cfg.mu) + np.exp((cfg.a - p2) / cfg.mu))


def nash_price(cfg, tol=1e-14):
    """Symmetric static Bertrand-Nash price: FOC of logit profit gives p = c + mu / (1 - q_i(p, p))."""
    p = cfg.c + cfg.mu
    for _ in range(10_000):
        p_new = cfg.c + cfg.mu / (1 - demand(p, p, cfg)[0])
        if abs(p_new - p) < tol:
            return p_new
        p = p_new
    raise RuntimeError("Nash fixed point did not converge")


def monopoly_price(cfg):
    """Symmetric joint-profit-maximising price."""
    res = minimize_scalar(lambda p: -2 * profit(p, p, cfg)[0], bounds=(cfg.c, cfg.c + 5), method="bounded",
                          options={"xatol": 1e-12})
    return res.x


def build_market(cfg):
    pN, pM = nash_price(cfg), monopoly_price(cfg)
    piN, piM = profit(pN, pN, cfg)[0], profit(pM, pM, cfg)[0]
    grid = np.linspace(pN - cfg.xi * (pM - pN), pM + cfg.xi * (pM - pN), cfg.m)
    P1, P2 = np.meshgrid(grid, grid, indexing="ij")          # [a1, a2]
    PI1, PI2 = profit(P1, P2, cfg)
    cfg.benchmarks = dict(p_nash=pN, p_mono=pM, pi_nash=piN, pi_mono=piM)
    return grid, np.ascontiguousarray(PI1), np.ascontiguousarray(PI2)


def initial_q(PI1, PI2, cfg):
    """Paper's initialisation: discounted payoff against a rival that randomises uniformly, same for every state."""
    S = cfg.m ** 2
    Q1 = np.tile(PI1.mean(axis=1) / (1 - cfg.delta), (S, 1))
    Q2 = np.tile(PI2.mean(axis=0) / (1 - cfg.delta), (S, 1))
    return np.ascontiguousarray(Q1), np.ascontiguousarray(Q2)


# ----------------------------------------------------------------------------------------------------------------
# Learning (compiled)
# ----------------------------------------------------------------------------------------------------------------
@njit(cache=True)
def _argmax_row(Q, s, m):
    best, arg = Q[s, 0], 0
    for j in range(1, m):
        if Q[s, j] > best:
            best, arg = Q[s, j], j
    return arg


@njit(cache=True)
def run_session(seed, alpha, beta, delta, PI1, PI2, Q1, Q2, m, conv_periods, max_periods):
    """One learning session. Q1, Q2 are modified in place.
    State s = a1 * m + a2 (last period's price indices). Returns (final state, periods, converged flag)."""
    np.random.seed(seed)
    S = m * m
    g1 = np.empty(S, np.int64)
    g2 = np.empty(S, np.int64)
    for s in range(S):
        g1[s] = _argmax_row(Q1, s, m)
        g2[s] = _argmax_row(Q2, s, m)
    s = np.random.randint(S)
    decay = np.exp(-beta)
    eps = 1.0
    stable = 0
    t = 0
    while t < max_periods:
        a1 = np.random.randint(m) if np.random.random() < eps else g1[s]
        a2 = np.random.randint(m) if np.random.random() < eps else g2[s]
        s_next = a1 * m + a2
        # Q-learning updates (greedy value of next state read from the cached argmax)
        Q1[s, a1] += alpha * (PI1[a1, a2] + delta * Q1[s_next, g1[s_next]] - Q1[s, a1])
        Q2[s, a2] += alpha * (PI2[a1, a2] + delta * Q2[s_next, g2[s_next]] - Q2[s, a2])
        n1 = _argmax_row(Q1, s, m)
        n2 = _argmax_row(Q2, s, m)
        if n1 != g1[s] or n2 != g2[s]:
            stable = 0
            g1[s] = n1
            g2[s] = n2
        else:
            stable += 1
        s = s_next
        t += 1
        eps *= decay
        if stable >= conv_periods:
            return s, t, True
    return s, t, False


@njit(cache=True)
def resume_session(seed, alpha, beta, delta, PI1, PI2, Q1, Q2, m, conv_periods, max_periods,
                   eps0, s0, learn1, learn2):
    """Continue learning from given Q-matrices (used by the extension).
    Same rules as run_session, except: exploration starts at eps0 (not 1), play starts in state s0, and a firm with
    learn_i = False keeps its Q-matrix (and so its strategy) frozen while the other firm learns."""
    np.random.seed(seed)
    S = m * m
    g1 = np.empty(S, np.int64)
    g2 = np.empty(S, np.int64)
    for s in range(S):
        g1[s] = _argmax_row(Q1, s, m)
        g2[s] = _argmax_row(Q2, s, m)
    s = s0
    decay = np.exp(-beta)
    eps = eps0
    stable = 0
    t = 0
    while t < max_periods:
        a1 = np.random.randint(m) if (learn1 and np.random.random() < eps) else g1[s]
        a2 = np.random.randint(m) if (learn2 and np.random.random() < eps) else g2[s]
        s_next = a1 * m + a2
        if learn1:
            Q1[s, a1] += alpha * (PI1[a1, a2] + delta * Q1[s_next, g1[s_next]] - Q1[s, a1])
        if learn2:
            Q2[s, a2] += alpha * (PI2[a1, a2] + delta * Q2[s_next, g2[s_next]] - Q2[s, a2])
        n1 = _argmax_row(Q1, s, m)
        n2 = _argmax_row(Q2, s, m)
        if n1 != g1[s] or n2 != g2[s]:
            stable = 0
            g1[s] = n1
            g2[s] = n2
        else:
            stable += 1
        s = s_next
        t += 1
        eps *= decay
        if stable >= conv_periods:
            return s, t, True
    return s, t, False


# ----------------------------------------------------------------------------------------------------------------
# Analysis of a converged session
# ----------------------------------------------------------------------------------------------------------------
def greedy_policies(Q1, Q2):
    return Q1.argmax(axis=1), Q2.argmax(axis=1)


def limit_cycle(g1, g2, s0, m):
    """Follow greedy play from s0 until a state repeats; return the list of states on the cycle."""
    seen, path, s = {}, [], s0
    while s not in seen:
        seen[s] = len(path)
        path.append(s)
        s = g1[s] * m + g2[s]
    return path[seen[s]:]


def cycle_outcome(cycle, g1, g2, PI1, PI2, grid, m):
    """Average prices and profits over the limit cycle. Actions played in state s are (g1[s], g2[s])."""
    a1 = np.array([g1[s] for s in cycle])
    a2 = np.array([g2[s] for s in cycle])
    return dict(p1=grid[a1].mean(), p2=grid[a2].mean(), pi1=PI1[a1, a2].mean(), pi2=PI2[a1, a2].mean(),
                length=len(cycle), a1=a1, a2=a2)


def play_path(g1, g2, s_start, PI1, m, horizon=15, deviate=True):
    """Action indices played from state s_start for tau = 0..horizon.
    If deviate, firm 1 plays a one-shot deviation at tau = 0 (the static best response to the rival's current
    price, as in the paper's impulse-response analysis), then both firms follow their learned strategies."""
    s, a1s, a2s = s_start, [], []
    for tau in range(horizon + 1):
        a2 = g2[s]
        a1 = int(PI1[:, a2].argmax()) if (deviate and tau == 0) else g1[s]
        a1s.append(a1); a2s.append(a2)
        s = a1 * m + a2
    return np.array(a1s), np.array(a2s)


@njit(cache=True)
def _best_response_values(PIown, g_rival, delta, m, own_is_row, tol):
    """Exact optimal Q-function of one firm against the rival's FIXED greedy strategy (an MDP with m^2 states).
    In state s the rival plays g_rival[s]; own action a gives profit PIown[a, b] (or PIown[b, a]) and next state."""
    S = m * m
    V = np.zeros(S)
    Qs = np.zeros((S, m))
    for _ in range(100_000):
        diff = 0.0
        for s in range(S):
            b = g_rival[s]
            best = -1e300
            for a in range(m):
                if own_is_row:
                    r = PIown[a, b]; s2 = a * m + b
                else:
                    r = PIown[b, a]; s2 = b * m + a
                q = r + delta * V[s2]
                Qs[s, a] = q
                if q > best:
                    best = q
            d = abs(best - V[s])
            if d > diff:
                diff = d
            V[s] = best
        if diff < tol:
            break
    return Qs


@njit(cache=True)
def _br_policy_ws(PIown, g_rival, delta, m, own_is_row, tol, V, g_out):
    """Exact best-response POLICY against a frozen rival, by value iteration warm-started from V (updated in place).
    Writes the greedy policy into g_out and returns True if it differs from what g_out held before."""
    S = m * m
    for _ in range(100_000):
        diff = 0.0
        for s in range(S):
            b = g_rival[s]
            best = -1e300
            for a in range(m):
                if own_is_row:
                    q = PIown[a, b] + delta * V[a * m + b]
                else:
                    q = PIown[b, a] + delta * V[b * m + a]
                if q > best:
                    best = q
            d = abs(best - V[s])
            if d > diff:
                diff = d
            V[s] = best
        if diff < tol:
            break
    changed = False
    for s in range(S):
        b = g_rival[s]
        best, arg = -1e300, 0
        for a in range(m):
            if own_is_row:
                q = PIown[a, b] + delta * V[a * m + b]
            else:
                q = PIown[b, a] + delta * V[b * m + a]
            if q > best + 1e-12:
                best, arg = q, a
        if arg != g_out[s]:
            changed = True
            g_out[s] = arg
    return changed


@njit(cache=True)
def run_vs_rival(seed, alpha, beta, delta, PI1, PI2, Q1, g2, m, conv_periods, max_periods, eps0, s0, K, recompute):
    """Firm 1 is a Q-learner (explores with eps_t = eps0 * exp(-beta t), updates Q1 in place).
    Firm 2 plays the deterministic policy g2 (modified in place) and never explores.
      recompute = False: g2 stays fixed (myopic rule, frozen learned strategy, or a one-time committed best response).
      recompute = True : firm 2 re-computes its EXACT best response to firm 1's current greedy strategy every K
                         periods (K <= 0: only when firm 1 has been stable), i.e. a model-based, sophisticated rival.
    Stops when firm 1's greedy strategy has been unchanged for conv_periods AND (if recompute) a fresh best-response
    computation by firm 2 changes nothing - so a converged run is a mutual best-response pair.
    Returns (state, periods, converged, number of best-response computations)."""
    np.random.seed(seed)
    S = m * m
    g1 = np.empty(S, np.int64)
    for s in range(S):
        g1[s] = _argmax_row(Q1, s, m)
    V = np.zeros(S)
    s = s0
    decay = np.exp(-beta)
    eps = eps0
    stable = 0
    since = 0
    n_br = 0
    t = 0
    while t < max_periods:
        a1 = np.random.randint(m) if np.random.random() < eps else g1[s]
        a2 = g2[s]
        s_next = a1 * m + a2
        Q1[s, a1] += alpha * (PI1[a1, a2] + delta * Q1[s_next, g1[s_next]] - Q1[s, a1])
        n1 = _argmax_row(Q1, s, m)
        if n1 != g1[s]:
            stable = 0
            g1[s] = n1
        else:
            stable += 1
        s = s_next
        t += 1
        since += 1
        eps *= decay
        if recompute and K > 0 and since >= K:
            since = 0
            n_br += 1
            if _br_policy_ws(PI2, g1, delta, m, False, 1e-10, V, g2):
                stable = 0
        if stable >= conv_periods:
            if recompute:
                since = 0
                n_br += 1
                if not _br_policy_ws(PI2, g1, delta, m, False, 1e-10, V, g2):
                    return s, t, True, n_br
                stable = 0
            else:
                return s, t, True, n_br
    return s, t, False, n_br


def _own_problem(PIown, g_rival, m, own_is_row):
    """Reward r[s, a] and next state nxt[s, a] faced by one firm when the rival plays its fixed limit strategy."""
    S = m * m
    b = g_rival[np.arange(S)][:, None]
    a = np.arange(m)[None, :]
    if own_is_row:
        return PIown[a, b], a * m + b
    return PIown[b, a], b * m + a


def true_q(PIown, g_own, g_rival, delta, m, own_is_row):
    """The paper's "true" Q-matrix: rival fixed at its limit strategy, own continuation = own limit strategy.
    Solves the linear system V = r_g + delta P_g V exactly, then Q(s, a) = r(s, a) + delta V(next(s, a))."""
    S = m * m
    r, nxt = _own_problem(PIown, g_rival, m, own_is_row)
    idx = np.arange(S)
    P = np.zeros((S, S)); P[idx, nxt[idx, g_own]] = 1.0
    V = np.linalg.solve(np.eye(S) - delta * P, r[idx, g_own])
    return r + delta * V[nxt]


def equilibrium_check(g1, g2, cycle, PI1, PI2, delta, m, tol=1e-12):
    """Two tests of whether each learned strategy is a best response to the rival's learned strategy.

    Paper's test (Calvano et al., Section IV / Table I): true Q with own continuation fixed at the limit strategy;
      br_on_path   = the learned action maximises true Q at every state of the limit cycle,
      q_loss       = forfeited payoff in % at on-path states, (max_a Q - Q(s, learned)) / max_a Q, averaged,
      subgame-perfect = no profitable one-shot deviation at ANY state (one-shot deviation principle).
    Stricter test (exact optimal response, Bellman optimality against the frozen rival):
      opt_dev_gain = % gain from the fully optimal strategy vs. the learned one, averaged over on-path states.
    """
    out, cyc = {}, np.asarray(cycle)
    for i, (gown, grival, PI, row) in enumerate([(g1, g2, PI1, True), (g2, g1, PI2, False)], start=1):
        Q = true_q(PI, gown, grival, delta, m, row)
        best = Q.max(axis=1)
        chosen = Q[np.arange(m * m), gown]
        loss = (best - chosen) / np.abs(best)
        out[f"br_on_path_{i}"] = bool((loss[cyc] <= 1e-9).all())
        out[f"q_loss_on_path_{i}"] = float(loss[cyc].mean())
        out[f"q_loss_all_{i}"] = float(loss.mean())
        out[f"br_all_states_{i}"] = bool((loss <= 1e-9).all())
        Qstar = _best_response_values(PI, grival, delta, m, row, tol)
        vstar = Qstar.max(axis=1)
        out[f"opt_dev_gain_{i}"] = float(((vstar[cyc] - chosen[cyc]) / np.abs(chosen[cyc])).mean())
    out["nash_on_path"] = out["br_on_path_1"] and out["br_on_path_2"]
    out["subgame_perfect"] = out["br_all_states_1"] and out["br_all_states_2"]
    out["q_loss_on_path"] = (out["q_loss_on_path_1"] + out["q_loss_on_path_2"]) / 2
    out["q_loss_all"] = (out["q_loss_all_1"] + out["q_loss_all_2"]) / 2
    out["opt_dev_gain"] = (out["opt_dev_gain_1"] + out["opt_dev_gain_2"]) / 2
    return out


def deviation_analysis(g1, g2, cycle, PI1, delta, m, horizon=15):
    """Impulse response as in the paper: from EVERY state of the limit cycle, firm 1 deviates for one period to its
    static best response, then both follow their limit strategies; paths are averaged over cycle states.
    Also returns the exact (infinite-horizon) discounted gain from the deviation, averaged over cycle states."""
    dev_paths, base_paths, gains = [], [], []
    Q = true_q(PI1, g1, g2, delta, m, True)
    for s in cycle:
        d1, d2 = play_path(g1, g2, s, PI1, m, horizon, deviate=True)
        n1, n2 = play_path(g1, g2, s, PI1, m, horizon, deviate=False)
        dev_paths.append(np.stack([np.r_[g1[s], d1], np.r_[g2[s], d2]]))   # tau = -1 is pre-shock play
        base_paths.append(np.stack([np.r_[g1[s], n1], np.r_[g2[s], n2]]))
        a_dev = int(PI1[:, g2[s]].argmax())
        gains.append((Q[s, a_dev] - Q[s, g1[s]]) / abs(Q[s, g1[s]]))
    return np.array(dev_paths), np.array(base_paths), float(np.mean(gains))


def profit_gain(pi, cfg):
    b = cfg.benchmarks
    return (pi - b["pi_nash"]) / (b["pi_mono"] - b["pi_nash"])
