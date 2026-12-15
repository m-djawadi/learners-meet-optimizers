"""
Exploitation and re-learning (paper Section V): is algorithmic collusion exploitable, and does it survive
being exploited?

The replication shows (i) a one-period undercut is unprofitable in ~96% of sessions, but (ii) the exact best
response to the rival's learned strategy earns ~16% more. That raises three questions this script answers,
each starting from the SAME 1,000 converged sessions as the baseline (same seeds):

  X1  Static exploitation. Firm 1 replaces its learned strategy by the exact best response to firm 2's frozen
      strategy (dynamic programming over the 225 states). Who gains, who loses, where do prices go?
  X2  Commitment. Firm 1 keeps that best-response strategy fixed while firm 2 re-learns (Q-learning resumes with
      exploration eps0). Does the naive learner adapt back to collusion, to competition, or to something else?
  X3  Repeated exploitation and re-learning. Round r: one firm (alternating 1, 2, 1, 2, ...) switches to its exact
      best response, then BOTH firms resume Q-learning until convergence. Does collusion return after each shock,
      or does the market drift toward the competitive (Nash) price?
  C   Control for X2/X3: both firms resume learning with the same exploration but WITHOUT any exploitation. This
      separates the effect of the exploitation from the effect of simply re-opening exploration.

Usage
  python src/extension.py run [--sessions 1000] [--rounds 4] [--eps0 0.1] [--workers N]
  python src/extension.py figures
  python src/extension.py summary [--eps0 0.1]   (re-print the summary from the saved CSV)

Output
  results/extension_sessions.csv   one row per session, every quantity below
  results/extension_summary.csv    means and 95% confidence intervals per experiment / round
  Runs with another eps0 (robustness checks) write results/extension_{sessions,summary}_eps<eps0>.csv instead,
  so they never overwrite the main run (eps0 = 0.1).
  figures/X1_static_exploitation, X2_rounds, X3_exploitability_vs_recovery  (PDF + PNG, IEEE column width)
"""
import argparse, os, csv
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import calvano as cv

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
RES, FIG = os.path.join(HERE, "results"), os.path.join(HERE, "figures")
MAX_RELEARN = 50_000_000


# ------------------------------------------------------------------------------------------------ helpers
def outcome(g1, g2, s, PI1, PI2, grid, m, cfg):
    """Limit cycle reached from state s under strategies (g1, g2), with per-firm profit gains."""
    cyc = cv.limit_cycle(g1, g2, s, m)
    o = cv.cycle_outcome(cyc, g1, g2, PI1, PI2, grid, m)
    d1, d2 = cv.profit_gain(o["pi1"], cfg), cv.profit_gain(o["pi2"], cfg)
    cs = float(np.mean(cv.consumer_surplus(grid[o["a1"]], grid[o["a2"]], cfg)))   # per period, over the cycle
    return dict(d1=d1, d2=d2, d=(d1 + d2) / 2, p1=o["p1"], p2=o["p2"], cycle=o["length"], cs=cs), cyc


def exact_br_q(i, g1, g2, PI1, PI2, cfg):
    """Optimal Q-matrix of firm i against the rival's frozen strategy (value iteration, tolerance 1e-10)."""
    if i == 1:
        return cv._best_response_values(PI1, g2, cfg.delta, cfg.m, True, 1e-10)
    return cv._best_response_values(PI2, g1, cfg.delta, cfg.m, False, 1e-10)


def _session(seed, rounds, eps0):
    cfg = cv.Config()
    grid, PI1, PI2 = cv.build_market(cfg)
    Q10, Q20 = cv.initial_q(PI1, PI2, cfg)
    m, a, b, d = cfg.m, cfg.alpha, cfg.beta, cfg.delta
    rec = dict(seed=seed)

    # ---- baseline: identical to `run.py baseline` (same seed -> same converged Q-matrices)
    Q1, Q2 = Q10.copy(), Q20.copy()
    s, T, conv = cv.run_session(seed, a, b, d, PI1, PI2, Q1, Q2, m, cfg.conv_periods, cfg.max_periods)
    g1, g2 = cv.greedy_policies(Q1, Q2)
    base, cyc = outcome(g1, g2, s, PI1, PI2, grid, m, cfg)
    s = cyc[0]
    eq = cv.equilibrium_check(g1, g2, cyc, PI1, PI2, d, m)
    rec.update(base_delta=base["d"], base_d1=base["d1"], base_d2=base["d2"], base_p1=base["p1"], base_p2=base["p2"],
               base_cycle=base["cycle"], base_exploit_gain1=eq["opt_dev_gain_1"], base_exploit_gain2=eq["opt_dev_gain_2"],
               base_cs=base["cs"])

    # ---- X1: static exploitation by firm 1
    Qs1 = exact_br_q(1, g1, g2, PI1, PI2, cfg)
    gE = Qs1.argmax(axis=1)
    x1, _ = outcome(gE, g2, s, PI1, PI2, grid, m, cfg)
    rec.update(x1_d1=x1["d1"], x1_d2=x1["d2"], x1_delta=x1["d"], x1_p1=x1["p1"], x1_p2=x1["p2"], x1_cycle=x1["cycle"],
               x1_cs=x1["cs"])

    # ---- X2: firm 1 commits to the best response, firm 2 re-learns
    QA, QB = Qs1.copy(), Q2.copy()
    s2, T2, c2 = cv.resume_session(seed + 20_000_000, a, b, d, PI1, PI2, QA, QB, m, cfg.conv_periods, MAX_RELEARN,
                                   eps0, s, False, True)
    h1, h2 = cv.greedy_policies(QA, QB)
    x2, _ = outcome(h1, h2, s2, PI1, PI2, grid, m, cfg)
    rec.update(x2_d1=x2["d1"], x2_d2=x2["d2"], x2_delta=x2["d"], x2_p1=x2["p1"], x2_p2=x2["p2"],
               x2_periods=T2, x2_converged=c2, x2_cs=x2["cs"])

    # ---- C: control - both resume learning, no exploitation
    QA, QB = Q1.copy(), Q2.copy()
    sc, Tc, cc = cv.resume_session(seed + 30_000_000, a, b, d, PI1, PI2, QA, QB, m, cfg.conv_periods, MAX_RELEARN,
                                   eps0, s, True, True)
    h1, h2 = cv.greedy_policies(QA, QB)
    xc, _ = outcome(h1, h2, sc, PI1, PI2, grid, m, cfg)
    rec.update(ctrl_d1=xc["d1"], ctrl_d2=xc["d2"], ctrl_delta=xc["d"], ctrl_periods=Tc, ctrl_converged=cc,
               ctrl_cs=xc["cs"])

    # ---- X3: rounds of exploitation (alternating firm) followed by joint re-learning
    for r in range(1, rounds + 1):
        i = 1 if r % 2 == 1 else 2
        g1, g2 = cv.greedy_policies(Q1, Q2)
        Qs = exact_br_q(i, g1, g2, PI1, PI2, cfg)
        if i == 1:
            Q1 = Qs.copy(); gE1, gE2 = Qs.argmax(1), g2
        else:
            Q2 = Qs.copy(); gE1, gE2 = g1, Qs.argmax(1)
        shock, _ = outcome(gE1, gE2, s, PI1, PI2, grid, m, cfg)
        s, Tr, cr = cv.resume_session(seed + 40_000_000 + r, a, b, d, PI1, PI2, Q1, Q2, m, cfg.conv_periods,
                                      MAX_RELEARN, eps0, s, True, True)
        g1, g2 = cv.greedy_policies(Q1, Q2)
        after, cyc = outcome(g1, g2, s, PI1, PI2, grid, m, cfg)
        s = cyc[0]
        eq = cv.equilibrium_check(g1, g2, cyc, PI1, PI2, d, m)
        rec.update({f"r{r}_exploiter": i,
                    f"r{r}_shock_dE": shock["d1"] if i == 1 else shock["d2"],
                    f"r{r}_shock_dR": shock["d2"] if i == 1 else shock["d1"],
                    f"r{r}_delta": after["d"], f"r{r}_d1": after["d1"], f"r{r}_d2": after["d2"],
                    f"r{r}_price": (after["p1"] + after["p2"]) / 2, f"r{r}_cycle": after["cycle"],
                    f"r{r}_periods": Tr, f"r{r}_converged": cr, f"r{r}_nash_on_path": eq["nash_on_path"],
                    f"r{r}_exploit_gain": eq["opt_dev_gain"], f"r{r}_cs": after["cs"]})
    return rec


def _chunk(args):
    seeds, rounds, eps0 = args
    return [_session(int(s), rounds, eps0) for s in seeds]


def _warm_up():
    cfg = cv.Config()
    grid, PI1, PI2 = cv.build_market(cfg)
    Q1, Q2 = cv.initial_q(PI1, PI2, cfg)
    cv.run_session(0, 0.15, 1e-3, 0.95, PI1, PI2, Q1, Q2, cfg.m, 100, 10_000)
    cv.resume_session(0, 0.15, 1e-3, 0.95, PI1, PI2, Q1, Q2, cfg.m, 100, 10_000, 0.1, 0, True, False)
    cv._best_response_values(PI1, Q2.argmax(1), 0.95, cfg.m, True, 1e-6)


# ------------------------------------------------------------------------------------------------ run / summary
def _tag(eps0):
    """File-name suffix: the main run (eps0 = 0.1) has none, robustness checks are tagged with their eps0."""
    return "" if abs(eps0 - 0.1) < 1e-12 else f"_eps{eps0:g}"


def run(a):
    os.makedirs(RES, exist_ok=True)
    t = _tag(a.eps0)
    _warm_up()
    seeds = np.arange(a.sessions)
    jobs = [(list(c), a.rounds, a.eps0) for c in np.array_split(seeds, max(a.sessions // 5, 1)) if len(c)]
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex, \
            tqdm(total=a.sessions, desc="extension", unit="session", dynamic_ncols=True, smoothing=0.05) as bar:
        futs = {ex.submit(_chunk, j): len(j[0]) for j in jobs}
        for f in as_completed(futs):
            rows += f.result(); bar.update(futs[f])
    rows.sort(key=lambda r: r["seed"])
    with open(os.path.join(RES, f"extension_sessions{t}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(os.path.join(RES, f"extension_settings{t}.txt"), "w") as f:
        f.write(f"sessions={a.sessions} rounds={a.rounds} eps0={a.eps0}\n")
    summary(a.eps0)


def _load(eps0=0.1):
    with open(os.path.join(RES, f"extension_sessions{_tag(eps0)}.csv")) as f:
        rows = list(csv.DictReader(f))
    conv = lambda v: (v == "True") if v in ("True", "False") else float(v)
    return {k: np.array([conv(r[k]) for r in rows]) for k in rows[0]}


def _ci(x):
    x = np.asarray(x, float)
    return x.mean(), 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def summary(eps0=0.1):
    t = _tag(eps0)
    D = _load(eps0)
    rounds = sorted({int(k[1:].split("_")[0]) for k in D if k.startswith("r") and k[1].isdigit()})
    lines = []
    def add(exp, name, x):
        m, h = _ci(x); lines.append(dict(experiment=exp, quantity=name, mean=m, ci95=h))
    add("baseline", "profit gain (both firms)", D["base_delta"])
    add("baseline", "exact-BR gain of firm 1 (%)", 100 * D["base_exploit_gain1"])
    add("baseline", "exact-BR gain, mean of both firms (%)", 50 * (D["base_exploit_gain1"] + D["base_exploit_gain2"]))
    add("X1 static", "profit gain exploiter (firm 1)", D["x1_d1"])
    add("X1 static", "profit gain rival (firm 2)", D["x1_d2"])
    add("X1 static", "profit gain (both firms)", D["x1_delta"])
    add("X1 static", "price exploiter", D["x1_p1"]); add("X1 static", "price rival", D["x1_p2"])
    if "base_cs" in D:
        cfg = cv.Config(); pN = cv.nash_price(cfg)
        add("benchmark", "consumer surplus at the Nash price", np.full(2, cv.consumer_surplus(pN, pN, cfg)))
        add("baseline", "consumer surplus", D["base_cs"])
        add("X1 static", "consumer surplus", D["x1_cs"])
        add("X1 static", "consumer surplus change vs baseline (paired)", D["x1_cs"] - D["base_cs"])
        add("X2 commitment", "consumer surplus", D["x2_cs"])
        add("C control", "consumer surplus", D["ctrl_cs"])
    add("X2 commitment", "profit gain committed firm 1", D["x2_d1"])
    add("X2 commitment", "profit gain re-learning firm 2", D["x2_d2"])
    add("X2 commitment", "profit gain (both firms)", D["x2_delta"])
    add("C control", "profit gain (both firms)", D["ctrl_delta"])
    for r in rounds:
        add(f"X3 round {r}", "profit gain at shock: exploiter", D[f"r{r}_shock_dE"])
        add(f"X3 round {r}", "profit gain at shock: rival", D[f"r{r}_shock_dR"])
        add(f"X3 round {r}", "profit gain after re-learning (both)", D[f"r{r}_delta"])
        add(f"X3 round {r}", "share passing the on-path test", D[f"r{r}_nash_on_path"])
        add(f"X3 round {r}", "exact-BR gain, mean of both firms (%)", 100 * D[f"r{r}_exploit_gain"])
        if f"r{r}_cs" in D:
            add(f"X3 round {r}", "consumer surplus", D[f"r{r}_cs"])
    with open(os.path.join(RES, f"extension_summary{t}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["experiment", "quantity", "mean", "ci95"]); w.writeheader(); w.writerows(lines)
    print(f"\n{'experiment':<16}{'quantity':<42}{'mean':>9}{'+/- 95%':>10}")
    for l in lines:
        print(f"{l['experiment']:<16}{l['quantity']:<42}{l['mean']:>9.3f}{l['ci95']:>10.3f}")
    conv_keys = [k for k in D if k.endswith("_converged")]
    print("\nconverged after re-learning:", ", ".join(f"{k.replace('_converged', '')} {D[k].mean():.1%}" for k in conv_keys))
    print(f"Saved results/extension_sessions{t}.csv and results/extension_summary{t}.csv")


# ------------------------------------------------------------------------------------------------ figures
def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import figures as fg                      # reuse the replication's style
    D = _load()
    os.makedirs(FIG, exist_ok=True)
    C, INK, INK2 = fg.C, fg.INK, fg.INK2

    # X1: who gains and who loses when firm 1 plays the exact best response
    fig, ax = plt.subplots(figsize=(fg.W1, 2.2))
    groups = [("learned\n(baseline)", D["base_d1"], D["base_d2"]), ("firm 1 plays\nexact BR (X1)", D["x1_d1"], D["x1_d2"]),
              ("firm 1 commits,\nfirm 2 re-learns (X2)", D["x2_d1"], D["x2_d2"])]
    x = np.arange(len(groups))
    for j, (lab, col) in enumerate([("firm 1", C[0]), ("firm 2", C[1])]):
        mu = [_ci(g[1 + j])[0] for g in groups]; h = [_ci(g[1 + j])[1] for g in groups]
        ax.bar(x + (j - 0.5) * 0.36, mu, 0.34, yerr=h, color=col, label=lab, capsize=2, error_kw=dict(lw=0.8))
    ax.axhline(0, color=INK, lw=0.7)
    ax.axhline(1, color=INK2, lw=0.7, ls=":")
    ax.set_xticks(x, [g[0] for g in groups], fontsize=6.5)
    ax.set(ylabel=r"profit gain $\Delta_i$", title="Exploiting the learned strategy", ylim=(-0.25, 1.75))
    ax.legend(loc="upper center", ncol=2)
    fg._save(fig, FIG, "X1_static_exploitation")

    # X2 rounds: profit gain across rounds of exploitation + re-learning, with control
    rounds = sorted({int(k[1:].split("_")[0]) for k in D if k.startswith("r") and k[1].isdigit()})
    fig, ax = plt.subplots(figsize=(fg.W1, 2.2))
    xs = [0] + rounds
    mu = [_ci(D["base_delta"])[0]] + [_ci(D[f"r{r}_delta"])[0] for r in rounds]
    h = [_ci(D["base_delta"])[1]] + [_ci(D[f"r{r}_delta"])[1] for r in rounds]
    ax.errorbar(xs, mu, yerr=h, fmt="-o", ms=3.5, color=C[0], capsize=2, lw=1.3, label="after exploitation + re-learning")
    sh = [_ci(D[f"r{r}_shock_dR"])[0] for r in rounds]
    ax.plot(rounds, sh, "v", ms=4, color=C[1], label="exploited firm, at the shock")
    m_c, h_c = _ci(D["ctrl_delta"])
    ax.axhspan(m_c - h_c, m_c + h_c, color=INK2, alpha=0.15, lw=0)
    ax.axhline(m_c, color=INK2, lw=0.9, ls="--", label="control: re-learning only")
    ax.axhline(0, color=INK, lw=0.7)
    ax.set_xticks(xs, ["learned"] + [f"round {r}\n(firm {1 if r % 2 else 2})" for r in rounds], fontsize=6.5)
    ax.set(ylabel=r"profit gain $\Delta$", title="Does collusion survive repeated exploitation?")
    ax.set_ylim(-0.12, 1.0)
    ax.legend(loc="center", fontsize=6)
    fg._save(fig, FIG, "X2_rounds")

    # X3: does a more exploitable session lose more collusion?
    gain = 100 * (D["base_exploit_gain1"] + D["base_exploit_gain2"]) / 2
    drop = D["base_delta"] - D[f"r{rounds[0]}_delta"]
    fig, ax = plt.subplots(figsize=(fg.W1, 2.2))
    ax.plot(gain, drop, "o", ms=1.8, alpha=0.4, color=C[3], mec="none")
    if len(gain) > 2:
        k, c0 = np.polyfit(gain, drop, 1)
        xx = np.linspace(gain.min(), gain.max(), 50)
        ax.plot(xx, k * xx + c0, color=INK, lw=1)
        r = np.corrcoef(gain, drop)[0, 1]
        ax.annotate(f"correlation r = {r:.2f}", (0.02, 0.92), xycoords="axes fraction", fontsize=6.5, color=INK2)
    ax.axhline(0, color=INK2, lw=0.7)
    ax.set(xlabel="exploitability of the learned strategies (exact-BR gain, %)",
           ylabel=r"$\Delta$ before $-$ $\Delta$ after round 1", title="Exploitability vs. loss of collusion")
    fg._save(fig, FIG, "X3_exploitability_vs_recovery")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--sessions", type=int, default=1000)
    r.add_argument("--rounds", type=int, default=4)
    r.add_argument("--eps0", type=float, default=0.1, help="exploration level when learning resumes")
    r.add_argument("--workers", type=int, default=os.cpu_count())
    sub.add_parser("figures")
    sm = sub.add_parser("summary")
    sm.add_argument("--eps0", type=float, default=0.1, help="which run to summarize")
    a = ap.parse_args()
    {"run": run, "figures": lambda _: figures(), "summary": lambda x: summary(x.eps0)}[a.cmd](a)
