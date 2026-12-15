"""
Tabular softmax actor-critic for the Calvano et al. market - a policy-based learner to contrast with Q-learning
(Abada, Lambin & Tchakarov 2024 find that policy-based learners tend to compete).

Per firm: critic V(s) (TD(0), learning rate alpha_c) and actor preferences theta(s, a). In state s the firm samples a
price from softmax(theta(s, .) / tau_t), with temperature tau_t = tau0 * exp(-beta * t) (floored at TAU_MIN), so
exploration dies out at the same rate as Calvano et al.'s epsilon. TD error d = r + delta V(s') - V(s);
critic V(s) += alpha_c d; actor theta(s, a) += alpha_a d (1 - pi(a|s)), theta(s, j) -= alpha_a d pi(j|s) for j != a.
V starts at the payoff against a uniformly random rival (as Calvano's Q), theta at 0.
Convergence: the greedy policy argmax_a theta(s, a) is unchanged for conv_periods consecutive periods (as for Q).
"""
import numpy as np
from numba import njit
import calvano as cv

TAU_MIN = 1e-4


@njit(cache=True)
def _sample(theta, s, m, tau, p):
    mx = theta[s, 0]
    for j in range(1, m):
        if theta[s, j] > mx:
            mx = theta[s, j]
    tot = 0.0
    for j in range(m):
        p[j] = np.exp((theta[s, j] - mx) / tau)
        tot += p[j]
    for j in range(m):
        p[j] /= tot
    u = np.random.random()
    acc = 0.0
    for j in range(m):
        acc += p[j]
        if u <= acc:
            return j
    return m - 1


@njit(cache=True)
def _update(theta, V, s, a, r, s_next, delta, ac, aa, p, m):
    d = r + delta * V[s_next] - V[s]
    V[s] += ac * d
    for j in range(m):
        if j == a:
            theta[s, j] += aa * d * (1.0 - p[j])
        else:
            theta[s, j] -= aa * d * p[j]


@njit(cache=True)
def _greedy(theta, s, m):
    best, arg = theta[s, 0], 0
    for j in range(1, m):
        if theta[s, j] > best:
            best, arg = theta[s, j], j
    return arg


@njit(cache=True)
def run_ac_pair(seed, ac, aa, tau0, beta, delta, PI1, PI2, T1, V1, T2, V2, m, conv_periods, max_periods):
    """Actor-critic vs actor-critic from scratch. Returns (state, periods, converged)."""
    np.random.seed(seed)
    S = m * m
    g1 = np.empty(S, np.int64); g2 = np.empty(S, np.int64)
    for s in range(S):
        g1[s] = _greedy(T1, s, m); g2[s] = _greedy(T2, s, m)
    p1 = np.empty(m); p2 = np.empty(m)
    s = np.random.randint(S)
    decay = np.exp(-beta)
    tau = tau0
    stable = 0
    t = 0
    while t < max_periods:
        a1 = _sample(T1, s, m, max(tau, TAU_MIN), p1)
        a2 = _sample(T2, s, m, max(tau, TAU_MIN), p2)
        s_next = a1 * m + a2
        _update(T1, V1, s, a1, PI1[a1, a2], s_next, delta, ac, aa, p1, m)
        _update(T2, V2, s, a2, PI2[a1, a2], s_next, delta, ac, aa, p2, m)
        n1 = _greedy(T1, s, m); n2 = _greedy(T2, s, m)
        if n1 != g1[s] or n2 != g2[s]:
            stable = 0; g1[s] = n1; g2[s] = n2
        else:
            stable += 1
        s = s_next
        t += 1
        tau *= decay
        if stable >= conv_periods and tau < 1e-2:
            return s, t, True
    return s, t, False


@njit(cache=True)
def run_ac_vs_rival(seed, ac, aa, tau0, beta, delta, PI1, PI2, T1, V1, g2, m, conv_periods, max_periods, s0, K,
                    recompute):
    """Firm 1 = actor-critic learner; firm 2 plays the deterministic policy g2 (modified in place).
    recompute=False: g2 fixed (a committed rule). recompute=True: firm 2 re-computes its exact best response to the
    learner's current GREEDY policy every K periods; a converged run is a mutual best-response pair (greedy policies)."""
    np.random.seed(seed)
    S = m * m
    g1 = np.empty(S, np.int64)
    for s in range(S):
        g1[s] = _greedy(T1, s, m)
    p1 = np.empty(m)
    V = np.zeros(S)
    s = s0
    decay = np.exp(-beta)
    tau = tau0
    stable = 0
    since = 0
    t = 0
    while t < max_periods:
        a1 = _sample(T1, s, m, max(tau, TAU_MIN), p1)
        a2 = g2[s]
        s_next = a1 * m + a2
        _update(T1, V1, s, a1, PI1[a1, a2], s_next, delta, ac, aa, p1, m)
        n1 = _greedy(T1, s, m)
        if n1 != g1[s]:
            stable = 0; g1[s] = n1
        else:
            stable += 1
        s = s_next
        t += 1
        since += 1
        tau *= decay
        if recompute and since >= K:
            since = 0
            if cv._br_policy_ws(PI2, g1, delta, m, False, 1e-10, V, g2):
                stable = 0
        if stable >= conv_periods and tau < 1e-2:
            if recompute:
                since = 0
                if not cv._br_policy_ws(PI2, g1, delta, m, False, 1e-10, V, g2):
                    return s, t, True
                stable = 0
            else:
                return s, t, True
    return s, t, False


KAPPA = 0.01   # initial preference tilt: the greedy price starts where Calvano's Q-learner starts, play is ~uniform


def init(PI, cfg, row, tilt=True):
    """Critic: payoff against a uniformly random rival (as Calvano's Q). Actor: a tiny tilt towards the price that is
    best against a uniformly random rival, so the initial greedy policy equals the Q-learner's (no tie-breaking
    artefact) while the initial softmax is practically uniform."""
    S, m = cfg.m ** 2, cfg.m
    q = (PI.mean(axis=1) if row else PI.mean(axis=0)) / (1 - cfg.delta)
    theta = np.tile(KAPPA * (q - q.mean()) if tilt else np.zeros(m), (S, 1))
    return np.ascontiguousarray(theta), np.full(S, q.mean())


def determinism(theta, cyc, tau):
    """Mean probability of the greedy price on the cycle states at the final temperature."""
    out = []
    for s in cyc:
        z = (theta[s] - theta[s].max()) / max(tau, TAU_MIN)
        p = np.exp(z); p /= p.sum()
        out.append(p.max())
    return float(np.mean(out))
