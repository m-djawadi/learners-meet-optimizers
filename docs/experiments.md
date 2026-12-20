# Experiments and results

This guide documents every experiment in the repository: what it does, how to run it, how long it takes, and the numbers it produces. All commands are run from the repository root. It starts with the full replication of *Artificial Intelligence, Algorithmic Pricing, and Collusion* (Calvano, Calzolari, Denicolò & Pastorello, AER 2020): two independent tabular Q-learners setting prices in a logit duopoly.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

No data is needed. The market is simulated, as in Calvano et al. (2020).

## Commands

| Command | What it does | Laptop time (8 cores) |
|---|---|---|
| `python src/run.py baseline` | 1,000 sessions at Calvano et al.'s baseline (α = 0.15, β = 4×10⁻⁶) with the full equilibrium and deviation analysis | ~1 min (≈ 3.5 min on 2 cores) |
| `python src/run.py grid` | Profit gain over a 10 × 10 (α, β) grid, 100 sessions per point (10,000 sessions) | ~2–4 min (≈ 8 min on 2 cores) |
| `python src/run.py grid --n-alpha 100 --n-beta 100 --sessions 1000` | Calvano et al.'s full 100 × 100 × 1,000 grid (10 million sessions) | cluster job: about 2–4 days on 8 cores |
| `python src/run.py figures` | Builds every figure from the saved results | seconds |

Use `--workers N` to set the number of processes. Results are reproducible because each session has a fixed seed.

## What is replicated

| Element | Paper | This code |
|---|---|---|
| Market | logit demand, a = 2, a₀ = 0, μ = 0.25, c = 1, n = 2 | same (`calvano.Config`) |
| Price grid | 15 prices on [p_N − ξ(p_M − p_N), p_M + ξ(p_M − p_N)], ξ = 0.1 | same |
| Learning | Q-learning, one-period memory, δ = 0.95, ε-greedy with ε_t = e^(−βt) | same (compiled with numba) |
| Initial Q | discounted payoff against a uniformly randomizing rival | same |
| Convergence | strategies unchanged for 100,000 periods, cap 10⁹ | same |
| Sessions | 1,000 per parameter point | same |
| Outcomes | profit gain Δ over the limit cycle | same |
| Equilibrium check | "true" Q given the rival's limit strategy (linear system), best response on path, Q-loss, subgame perfection | same (`equilibrium_check`) |
| Impulse response | one-period deviation to the static best response, averaged over every state of the limit cycle | same (`deviation_analysis`) |
| Heat map | Δ over α ∈ [0.025, 0.25] and β ∈ (0, 2×10⁻⁵] | same ranges; resolution set by flags |

## Results from the run in this folder (baseline, 1,000 sessions)

| Quantity | Paper (Table I) | This replication |
|---|---|---|
| Average profit gain Δ | 0.849 | 0.849 |
| Constant prices / 2-cycles / ≥3-cycles | 0.643 / 0.238 / 0.119 | 0.613 / 0.274 / 0.113 |
| Both strategies best responses on path | 0.505 | 0.491 |
| Same, 2-cycles / ≥3-cycles | 0.294 / 0.025 | 0.270 / 0.044 |
| Q-loss on path / all states | 0.002 / 0.018 | 0.0018 / 0.0181 |
| Subgame perfect | "very rarely" | 0.000 |
| Deviation to static best response unprofitable | > 95% | 95.7% |

The small gaps in cycle shares and equilibrium frequency are within the run-to-run variation you'd expect from 1,000 sessions. Calvano et al.'s numbers come from a separate draw of random seeds.

**Beyond Calvano et al.'s test.** Their best-response test keeps each firm's own future play fixed at its learned strategy. `opt_dev_gain` instead solves the firm's exact optimal response to the rival's frozen strategy. That response would earn about 16% more on average, so the learned strategies are far from exact best responses even though one-period deviations are unprofitable. This matches an October 2026 audit paper (de Moraes & De Losso, arXiv 2610.21867), which reports a 17.5% gain from the optimal deviation.

## Files

- `src/calvano.py`: model, compiled learning kernel, limit-cycle, equilibrium and deviation analysis
- `src/run.py`: parallel driver (`baseline`, `grid`, `figures`)
- `src/figures.py`: IEEE-sized figures (3.5 in single column), PDF + PNG
- `results/baseline_sessions.csv`: one row per session (seed, periods, convergence, cycle length, prices, profits, Δ, equilibrium tests, deviation gains)
- `results/table_I_replication.csv`: Calvano et al.'s Table I
- `results/baseline_paths.npz`: impulse-response price paths for every session
- `results/grid.csv`: one row per (α, β) point

## Figures

| File | Content | Paper counterpart |
|---|---|---|
| `D1_profit_gain_hist` | distribution of Δ across 1,000 sessions | Section IV |
| `D2_impulse_response` | average prices after a one-period undercut, 95% CI | Figure 4 |
| `D3_deviation_gains` | static-BR deviation gain vs exact optimal-response gain | extension |
| `D4_cycles_equilibrium` | limit-cycle lengths and equilibrium play | Table I |
| `D5_grid_heatmap` | Δ over the (α, β) grid | Figure 1 |

## Exploitation and re-learning (`extension.py`): is the collusion exploitable, and does it survive?

`extension.py` starts from the same 1,000 converged sessions (same seeds, identical to `run.py baseline`) and asks three questions:

| Experiment | What happens | Question |
|---|---|---|
| **X1 static exploitation** | Firm 1 switches to the exact best response to firm 2's frozen learned strategy (dynamic programming over all 225 states) | Who gains, who loses, where do prices go? |
| **X2 commitment** | Firm 1 keeps that best response fixed; firm 2 resumes Q-learning (exploration restarts at ε₀ = 0.1) | Does the learner adapt back to collusion or to competition? |
| **X3 repeated exploitation** | 4 rounds: one firm (alternating) switches to its exact best response, then both resume learning until convergence | Does collusion come back after each shock, or erode toward the Nash price? |
| **C control** | Both resume learning with the same exploration, without any exploitation | Separates the effect of exploitation from simply re-opening exploration |

```bash
python src/extension.py run              # 1,000 sessions x (baseline + X1 + X2 + C + 4 rounds), ~4 min on 2 cores
python src/extension.py figures          # X1_static_exploitation, X2_rounds, X3_exploitability_vs_recovery
python src/extension.py summary          # re-print the table from the saved CSV
```

Options: `--rounds 4`, `--eps0 0.1` (exploration when learning resumes), `--sessions 1000`, `--workers N`. A run with another `--eps0` writes `results/extension_sessions_eps<eps0>.csv` and `extension_summary_eps<eps0>.csv`, so the robustness checks (`--eps0 0.05` and `--eps0 0.2`) never overwrite the main run.
Outputs: `results/extension_sessions.csv` (one row per session), `results/extension_summary.csv` (means and 95% CIs).

**Reference results (1,000 sessions, ε₀ = 0.1):**

| | Firm 1 Δ | Firm 2 Δ | Both Δ |
|---|---|---|---|
| Learned strategies (baseline) | 0.849 | 0.850 | 0.849 |
| X1: firm 1 plays exact best response | **1.340** | **0.082** | 0.711 |
| X2: firm 1 commits, firm 2 re-learns | **0.026** | **1.209** | 0.618 |
| C: re-learning only | | | 0.825 |
| X3 after rounds 1 / 2 / 3 / 4 | | | 0.874 / 0.891 / 0.886 / 0.886 |

Consumer surplus per period (logit log-sum, up to a constant; 0.715 at the Nash price): learned 0.434, X1 0.463, X2 0.503, C 0.446, X3 after round 1 0.421 and after round 4 0.412.

Exploitability (exact-BR gain, mean of both firms) rises from 15.9% to 18.5% over the four rounds; the share of sessions passing the on-path test falls from 0.49 to about 0.30. All re-learning phases converged.

**Exploration checks** (`--eps0 0.05` and `--eps0 0.2`, `results/extension_summary_eps0.05.csv` and `_eps0.2.csv`): re-learning only gives 0.840 and 0.800; after four rounds of exploitation and re-learning, 0.895 and 0.875. The ordering (exploited markets end more collusive than the control) holds at every ε₀.

## Novelty experiments (`novelty.py`)

These four experiments target what Calvano et al. (2020) and the closest recent paper (de Moraes & De Losso, arXiv 2610.21867, Oct 2026) do **not** report.

```bash
python src/novelty.py validate      # N1, seconds
python src/novelty.py delta         # N2, 1,000 sessions x 11 discount factors (~11 min on 2 cores)
python src/novelty.py rival         # N3, 1,000 sessions x 7 rival types (~4 min on 2 cores)
python src/novelty.py trajectory    # N4, 1,000 sessions with checkpoints (~2 min on 2 cores)
python src/novelty.py figures       # N1_validation, N2_discount_factor, N3_heterogeneous_rival, N4_trajectory
python src/novelty.py summary       # re-print every table from the saved CSVs
# or all at once: python src/novelty.py all
```

Outputs: `results/novelty_*.csv` (per session) and `results/novelty_*_summary.csv` (tables).

### Reference results (1,000 sessions each)

**N1: the exploitability test recognizes a real equilibrium.** Grim trigger on the price grid (collude at the joint-profit price 1.931, revert forever to the lower grid Nash price 1.466; the grid has a second symmetric Nash price at 1.505) is subgame perfect exactly when δ ≥ δ* = 0.395. The test returns exploitability 0 and "subgame perfect" at every δ ≥ δ*, and exploitability > 0 at every δ < δ*. "Always Nash" passes at every δ. The learned Q-strategies (16% exploitable, never subgame perfect) therefore fail a test that real equilibria pass.

**N2: discount factor.** This replicates Calvano et al.'s Figure 3 (Δ = 0.158 at δ = 0.35; they report "a modest 16%"; it rises again at low δ) and adds the equilibrium comparison:

| δ | 0 | 0.15 | 0.3 | 0.35 | 0.4 | 0.5 | 0.65 | 0.8 | 0.95 |
|---|---|---|---|---|---|---|---|---|---|
| Learned Δ | 0.215 | 0.196 | 0.166 | 0.158 | 0.167 | 0.212 | 0.324 | 0.502 | 0.850 |
| Max Δ as SPE (grim trigger) | 0.117 | 0.608 | 0.926 | 0.969 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| Exploitability (%) | 1.0 | 1.7 | 2.3 | 2.7 | 3.6 | 6.4 | 14.3 | 18.0 | 15.9 |
| On-path test (Calvano et al.) | 0.06 | 0.06 | 0.20 | 0.27 | 0.27 | 0.34 | 0.35 | 0.44 | 0.49 |
| NE on the cycle | 0.057 | 0.055 | 0.096 | 0.081 | 0.072 | 0.027 | 0.005 | 0.003 | 0.003 |

- For δ between 0.3 and 0.5, the game supports near-monopoly equilibria (Δ ≥ 0.93), yet the learners reach only 0.16–0.21. The fall in collusion as δ falls is **not** explained by a shrinking equilibrium set.
- At δ = 0 (no future at all), 83% of sessions price **above every equilibrium** (the best stage-game Nash price gives Δ = 0.117).
- Exploitability grows with δ, from 1% to 16–18%, and the two equilibrium tests move in opposite directions: the share passing Calvano et al.'s on-path test broadly rises with δ (peaking at 0.53 at δ = 0.9), while the share of Nash equilibria on the cycle falls from 5–10% at δ ≤ 0.4 to 0.3%. No session passes the SPE test at any δ.

**Three equilibrium tests.** The *on-path test* of Calvano et al. only rules out one-period deviations with the firm's own learned strategy as continuation. The *NE test on the cycle* (both firms' exploitability = 0) rules out every deviation, of any length, from every state of the limit cycle. The *SPE test* requires the same from all 225 states. They differ when the learned strategy is sub-optimal off path. At the baseline, 49% of sessions pass the on-path test, at most 0.3% pass the NE test (0.3% in one set of 1,000 seeds, none in another) and none passes the SPE test. In the CSV files the on-path test is the column `nash_on_path` (Calvano et al.'s name for it), the NE test is `exact` or `eta1, eta2 <= 1e-6`, and the SPE test is `spe` or `subgame_perfect`.

**N3: Q-learner against different rivals.** This answers Calvano et al.'s call for "player heterogeneity". Firm 1 keeps Q-learning; firm 2 switches type:

| Firm 2 becomes | Learner Δ₁ | Rival Δ₂ | Joint Δ | On-path test | NE on the cycle |
|---|---|---|---|---|---|
| Q-learner (control) | 0.827 | 0.830 | 0.828 | 0.58 | 0.013 |
| Frozen learned strategy | 0.971 | 0.573 | 0.772 | 0.45 | 0.000 |
| Myopic best response to last price | 0.164 | 0.854 | 0.509 | 0.69 | 0.002 |
| Exact best response, committed once | 1.210 | 0.021 | 0.615 | 0.06 | 0.012 |
| Exact best response, re-computed when learner settles | 0.745 | 0.865 | 0.805 | 0.34 | 0.129 |
| Exact best response every 10⁵ periods | 0.745 | 0.843 | 0.794 | 0.39 | 0.161 |
| Exact best response every 10⁴ periods | 0.824 | 0.769 | 0.797 | 0.79 | **0.401** |

- A fully rational rival that keeps re-optimizing does **not** restore competition. Joint profit gain drops only 0.02–0.03 below the control (paired 95% CI ±0.011). With frequent re-optimization, 40% of sessions end in a Nash equilibrium on the cycle, with mean Δ = 0.81, against 1.3% for two Q-learners. The hybrid dynamics often find collusive **equilibria**, whereas two Q-learners find exploitable non-equilibria.
- Committing to a one-time exploit backfires (rival 0.02), as in the extension.
- A simple myopic rival ends up as a price follower. In 999 of 1,000 sessions, the learner learns to lead with a high price (1.699), the myopic firm undercuts (1.583), and the follower earns 5× more. Prices stay well above Nash (joint Δ = 0.51).

**N4: exploitability during learning.**

| Period (millions) | 0.1 | 0.4 | 0.7 | 1.0 | 1.3 | 1.9 | 3.3 |
|---|---|---|---|---|---|---|---|
| Exploration ε | 0.67 | 0.20 | 0.06 | 0.02 | 0.006 | 0.001 | 0 |
| Median Δ | 0.31 | 0.41 | 0.32 | 0.79 | 0.85 | 0.87 | 0.87 |
| Median exploitability (%) | 24 | 46 | 40 | 21 | 17 | 16 | 16 |
| On-path test | 0.01 | 0.01 | 0.04 | 0.27 | 0.42 | 0.47 | 0.48 |
| NE on the cycle | 0 | 0 | 0 | 0.002 | 0.002 | 0.002 | 0.002 |

Collusion appears suddenly (Δ from 0.32 to 0.79 between 0.7M and 1.0M periods) while strategies are still about 20% exploitable. Exploitability then falls but freezes at about 16% once exploration has died out (ε < 0.001). Strategies settle as exploration decays, while they are still exploitable. The checkpoints show this association; they do not isolate the effect of exploration decay.

## Learner vs optimizer: the paper's main results

An *exact optimizer* computes its dynamic-programming best response to the rival's strategy. A *reactive* optimizer re-computes it every K periods against the learner's current strategy. A *planning* optimizer commits to the strategy that maximizes its own profit, given that the learner will learn a best response to it. The *coercion index* is the learner's long-run profit gain when a fresh exact optimizer replies to its frozen strategy, starting from competitive prices. A high value means the learner's strategy deters exploitation.

### Commands

| Command | What it does | Time on an 8–10 core laptop |
|---|---|---|
| `python src/pilot_coercion.py` | Optimal exploitation of frozen Q-learners; alternating exact best responses ("polishing") | ~5 s |
| `python src/pilot_scratch.py --sessions 1000 --K 1000 10000 100000 0` | Q-learner vs reactive optimizer from scratch, for several update frequencies K | ~15 s |
| `python src/pilot_scratch.py --sessions 300 --delta 0 0.3 0.45 0.65 0.8 --out pilot_scratch_delta` | Same, across discount factors | seconds |
| `python src/pilot_scratch.py --sessions 300 --init calvano flat --selfplay --out pilot_scratch_init` | Same, from Calvano's and from a flat Q starting point, with Q vs Q for comparison | ~1 min |
| `python src/paper_suite.py grid` | S1 robustness: 15, 25, 50 prices and μ = 0.1, 0.5 (1,000 sessions each) | ~15 min |
| `caffeinate -i python src/paper_suite.py grid --grids 100 --mus 0.25 --sessions 300` | S1 at 100 prices (resumes if interrupted) | ~2.3 h |
| `python src/paper_suite.py commit` | S2 planning optimizer: exhaustive rules, simulated annealing, 1,000 learners per commitment | ~1 min |
| `python src/gaps.py theory` | Commitment theory for match-or-punish rules, checked against exact best responses for every rule | seconds |
| `python src/gaps.py exit` | Match–punish–exit rules: all 47,250 scored exactly for δ = 0, 0.01, …, 0.99, Proposition 3 checked for every rule, best rules and a two-period cycle example played against 1,000 Q-learners each | ~3 min |
| `python src/gaps.py ac` | Actor-critic learner (`src/actor_critic.py`), 4 settings × 1,000 sessions | ~2 min |
| `python src/paper_suite.py summary`, `python src/paper_suite.py figures`, `python src/gaps.py figures` | Tables and figures S1, S2, T1, A1 from saved results | seconds |

### 1. Who meets whom (δ = 0.95, 15 prices, 1,000 sessions)

| Market | Collusion Δ | Mean price | Learner | Rival | NE on the cycle | Learner exploitability |
|---|---|---|---|---|---|---|
| Q vs Q | 0.85 | 1.79 | 0.85 | 0.85 | ≤ 0.3% | 15.9% |
| Q vs reactive optimizer (K = 10⁴) | 0.71 | 1.71 | 0.72 | 0.71 | 65% | 2.9% |
| Q vs planning optimizer | 0.86 | 1.85 | −0.03 | 1.74 | – | 0 |
| Optimizer vs optimizer | 0.14 | 1.51 | – | – | 99.7% | 0 |

Nash price 1.473, monopoly (joint-profit) price 1.925. Against the planning optimizer the learner plays an exact best response in every session; the optimizer commits instead of best-responding, so the NE column does not apply. Exploiting a frozen Q-learner optimally keeps the mean price at 1.78: the optimizer earns 1.34 and the learner 0.08, a joint gain of 0.71 (the learner's figure is 0.10 when averaged over which of the two firms is exploited, as in `pilot_coercion.csv`). Consumer surplus per period (logit log-sum, up to a constant) rises from 0.434 to 0.463 (paired difference 0.029 ± 0.005), about a tenth of the way to the competitive level 0.715.

### 2. Robustness (S1, `results/suite_grid_summary.csv`, figure S1)

| Market | Q vs Q | Q vs optimizer | Optimizer vs optimizer | Coercion: learner trained vs itself → vs optimizer | NE on the cycle (Q vs opt.) |
|---|---|---|---|---|---|
| 15 prices | 0.85 | 0.71 | 0.14 | 0.11 → 0.72 | 65% |
| 25 prices | 0.81 | 0.71 | 0.07 | −0.31 → 0.55 | 20% |
| 50 prices | 0.71 | 0.72 | 0.05 | 0.05 → 0.44 | 8% |
| 100 prices (300 sessions) | 0.70 | 0.72 | 0.05 | 0.13 → 0.48 | 25% |
| μ = 0.1 | 0.83 | 0.78 | 0.10 | 0.06 → 0.67 | 27% |
| μ = 0.5 | 0.86 | 0.67 | 0.04 | 0.02 → 0.66 | 66% |

All runs converged. Starting point of the Q-learner (`pilot_scratch_init.csv`): from a flat start, Q vs optimizer gives 0.56 (vs 0.71) and coercion 0.16 → 0.55, so deterrence survives.

### 3. Planning optimizer and theory (S2, T1, Section VII of the paper)

| δ | 0.4 | 0.5 | 0.65 | 0.8 | 0.9 | 0.95 |
|---|---|---|---|---|---|---|
| Optimizer | 0.97 | 1.22 | 1.46 | 1.68 | 1.68 | 1.74 |
| Learner | 0.68 | 0.61 | 0.49 | 0.14 | 0.14 | −0.03 |
| Mean price | 1.76 | 1.82 | 1.91 | 1.87 | 1.87 | 1.85 |

- The best commitment found by the rule searches and by simulated annealing is a match-or-punish rule: "charge a if the learner's last price was b, otherwise the lowest price". Annealing is a local search and missed better rules (below).
- A constant price (no threats) gives the optimizer only 0.16.
- Q-learners comply exactly in 1,000/1,000 sessions at every δ.
- Proposition 3's closed-form compliance condition (and return condition whenever compliance holds) agree with exact best responses for all 3,375 match-or-punish rules at seven δ values and reproduce the exhaustive search exactly.

**Match–punish–exit rules** (`results/gaps_exit*.csv`). The optimizer's own last price can record that punishment is under way, so the learner can be asked to leave punishment at a price e different from the target b. Proposition 3 holds for these rules with r = π_F(e, k) and D_k = max over x ≠ e of π_F(x, k), and agrees with exact best responses for all 47,250 rules at seven δ values. Chaining several distinct low leader prices in one-period memory as a multi-step punishment counter reaches U(δ) even at δ = 0.65 (1.535) and δ = 0.90 (1.745), and reaches 2.43 / −0.93 at ξ = 1.0, δ = 0.95.

| δ | 0.4 | 0.5 | 0.65 | 0.8 | 0.9 | 0.95 |
|---|---|---|---|---|---|---|
| Best exit rule (a, b, k, e) | (8,10,0,8) | (11,13,0,11) | no gain | no gain | no gain | no gain |
| Optimizer | 1.14 | 1.31 | 1.46 | 1.68 | 1.68 | 1.74 |
| Learner | 0.56 | 0.66 | 0.49 | 0.14 | 0.14 | −0.03 |
| Constant-path bound U(δ) | 1.14 | 1.31 | 1.54 | 1.68 | 1.74 | 1.74 |

- Exit rules beat match-or-punish rules at 59 of the 60 values of δ from 0.01 to 0.6 and reach the bound U(δ) at 79 of 100 values.
- 1,000 fresh Q-learners per δ end exactly at the predicted outcome.
- A two-period cycle beats the constant-path bound: at δ = 0.4 the optimizer alternates 9 and 10 while the learner charges 11 (and charges 0 until the learner charges 8 after any other price), earning 1.160 > U(0.4) = 1.144. All 1,000 Q-learners settle on that cycle. The best one-period-memory commitment is therefore not characterized.

### 4. Actor-critic learner (A1, `src/gaps.py ac`)

| Actor-critic | vs itself | vs reactive optimizer | Coercion: self-trained → optimizer-trained | vs extortion rule (optimizer / compliance) |
|---|---|---|---|---|
| rate 0.15, flat start | 0.32 | 0.07 | 0.19 → 0.05 | 1.745 / 100% |
| rate 0.15, Q start | 0.31 | 0.40 | 0.22 → 0.44 | 1.745 / 100% |
| rate 1.0, flat start | 0.43 | 0.01 | 0.20 → −0.01 | 1.44 / 63% |
| rate 1.0, Q start | 0.43 | 0.39 | 0.20 → 0.51 | 1.39 / 58% |

### Conclusions

1. **Extortion by a planning optimizer.** Exact compliance and return conditions for match-or-punish and match–punish–exit rules, verified for every rule in both families; extortion holds for both learners and raises prices.
2. **At δ = 0.95 and with Q-learners, prices approach the competitive level only when both firms are reactive optimizers.** Holds in all six markets. Exceptions: at low δ (≤ 0.45) a learner facing a reactive optimizer also ends near the stage Nash equilibrium (at δ = 0, at a grid Nash price in all 300 sessions), and an actor-critic from a flat start is driven to competition.
3. **Deterrence on demand.** Holds for Q-learning in all markets and from both starting points. For actor-critic it depends on the starting point.

### Result files

`results/` holds the outputs behind these tables (one row per session, except `grid.csv` which stores one summary row per (α, β) cell and `spe_markets_summary.csv` which stores summary SPE re-checks for the 50- and 100-price grids alongside their per-session rows in `suite_grid.csv`). All seeds are fixed; in our checks, rerunning a sample of the commands reproduced the saved rows.

## Equilibrium status: NE on the cycle and SPE (`spe_check.py`)

Every reported profile is tested in two ways:

- **NE (cycle):** Nash equilibrium of the game that starts on the limit cycle. From every state of long-run play, no deviation of any length, through any states, is profitable (both exploitabilities are 0).
- **SPE:** the same holds from all 225 states. By the one-shot deviation principle, this is the all-states test of Calvano et al.

Both tests are exact and cover every possible deviation, because the best response to a one-period-memory rival is a Markov decision process. SPE implies NE (cycle), but not the reverse.

```bash
python src/spe_check.py summary                                    # shares from the saved files (seconds)
python src/spe_check.py all                                        # re-run the 15/25-price and mu markets, actor-critic, commitment (~5 min)
python src/spe_check.py markets --grids 50 --mus 0.25              # 50 prices (~10 min)
python src/spe_check.py markets --grids 100 --mus 0.25 --sessions 300   # 100 prices (~2 h)
```

Each re-run uses the same seeds and code path as the original experiment. It reports the NE share next to the value in the original file, and the two must agree.

Main result: almost no profile that contains a learner passes the SPE test (5 of the 300 flat-start Q-learner–optimizer sessions and 1 of 4,000 actor-critic–optimizer sessions; none in any other experiment that records the SPE test), while many learner–optimizer profiles pass the NE test. A learner stops exploring, so its actions at states it never revisits are never optimized. Fixed points of alternating exact best responses (two optimizers) pass the SPE test in every case.

## Extended theoretical & empirical checks (`revision.py`)

`src/revision.py` runs seven focused studies covering Sections V, VI, VII, and IX of the paper (`results/revision_*.csv`, `figures/R1_algorithm_choice.*`, `figures/R2_checks.*`):

```bash
python src/revision.py summary                                  # print all tables from saved CSVs (seconds)
python src/revision.py figures                                  # regenerate R1_algorithm_choice and R2_checks (seconds)
python src/revision.py beliefs | observe | deter | bound | choice | robust   [--sessions 1000] [--workers N]
python src/revision.py explore --grids 15 25 --sessions 300
python src/revision.py explore --grids 50 --sessions 200
```

1. **Self-confirming beliefs (`beliefs`, Section V):** Compares each learner's converged *Q*-values with true values against its rival's final policy across 1,000 Q-vs-Q sessions. On the cycle, every *Q*-value is within 1% of the truth in 97.3% of sessions; off the cycle, the first move of the best deviation is undervalued in all 999 sessions with a profitable deviation (median −17.5%, true deviation gain +16.8%; greedy play alone implies 14.4%, see `checks.py floor`); the remaining session (seed 387) is a Nash equilibrium on its cycle. The column `sce_margin` is the formal test of whether play can be rationalized as a self-confirming equilibrium (a weak requirement, see `checks.py sce`): each firm believes that its rival follows its learned play on the cycle and answers any deviation with the minmax price forever. Following the cycle is optimal against that belief, at every cycle state and for both firms, in 1,000 of 1,000 sessions (smallest margin 11.7% of the path value).
2. **Observability (`observe`, Table VII, Section VI):** Replaces full-policy inspection by price-only inference (`last` price seen, recency-weighted `mode0.8`, conditional fictitious play `fp0.9` and `fp`). Joint collusion weakens yet survives (0.434–0.708), while the coercion index drops from 0.721 to at most 0.271 and the NE share from 65.4% to at most 29.9%.
3. **Unfamiliar rivals (`deter`, Fig. 3a, Section VI):** Freezes self-trained and optimizer-trained learners (trained at δ = 0.95) and tests exact optimizers with rival discount factors δ ∈ [0, 0.99] from the competitive state. Optimizer-trained learners keep their deterrent against patient rivals (0.603 vs 0.064 at rival δ = 0.80; 0.436 vs 0.073 at δ = 0.60). It fades as the rival becomes less patient (0.283 at δ = 0.40, 0.141 at δ = 0.20, 0.042 at δ = 0). Benchmark without threats (the learner charges its mean price in every state and the rival best-responds): 0.104.
4. **Equal exploration on finer grids (`explore`, Fig. 3b, Section VI):** Scales β (and *K* proportionally) so that ν = (*m* − 1)² / [*m*⁵(1 − e^(−3β))] = 21.51 matches the 15-price baseline. Two-learner collusion remains high (0.881 at 25 prices, 0.865 at 50, vs 0.807 and 0.708 with β fixed), while 0% of Q-vs-Q sessions pass the NE test.
5. **General LP bound for any commitment (`bound`, Proposition 2, Section VII):** Solves the linear-programming upper bound *Ū*(δ) over all deterministic commitments (any memory, constant or cyclic) and searches short cycles of length ≤ 8 enforced by grim extortion, attaining 96.3–99.9% of *Ū*(δ) across δ ∈ [0.20, 0.95] (*Ū*(0.40) = 1.204, 3-cycle 1.179; *Ū*(0.95) = 1.761, 1-memory rule 1.745).
6. **Evolutionary algorithm-choice game (`choice`, Table XII, Proposition 4 & Fig. 5, Section IX):** Evaluates the 3 × 3 symmetric population game over {*Q*, *R*, *P*} across δ ∈ {0.4, 0.5, 0.65, 0.8, 0.95}. At δ = 0.95, *R* is eliminated and (*Q*, *P*) = (13.3%, 86.7%) is the unique ESS and global interior attractor of the replicator dynamics, reducing mean profit gain from 0.839 to 0.085 and raising consumer surplus from 0.439 to 0.670. The low average comes from planners punishing each other at the lowest grid price (75% of matches), not from competitive pricing. Proposition 4's conditions hold at every δ tested except 0.8, where A_QQ = 0.501 < A_RQ = 0.511; there the unique ESS (79.1% *P*, 20.4% *Q*, 0.45% *R*) is found numerically.
7. **Robustness of the stable population (`robust`, Section IX):** Bootstraps the payoff matrix over sessions (planner share 86.65–86.84%, mean gain 0.083–0.086, sampling error only: see `checks.py grid` for the dependence on the price grid; the conditions of Proposition 4 hold in all 10,000 resamples) and adds a fourth algorithm, forgiving price matching at the joint-profit price, *E*(13,13,0,0). It earns 1.00 against a learner, a reactive optimizer and itself, and −0.62 against a planner, so it would earn −0.40 in the stable population and cannot enter; a population that already uses it is also evolutionarily stable.

## Supporting checks (`checks.py`)

`src/checks.py` supports the interpretation of results in Sections V, VII and IX (`results/checks_*.csv`; all at δ = 0.95 unless stated):

```bash
python src/checks.py sce      # self-confirming condition on 10,000 random policy pairs (seconds)
python src/checks.py floor    # undervaluation implied by greedy play alone, from results/revision_beliefs.csv (seconds)
python src/checks.py grim     # one-period-memory grim rule vs U(δ) at six δ (seconds)
python src/checks.py grid     # algorithm-choice game at ξ = 0.1, 0.5, 1; 1,000 sessions per learner pairing (about 7 min on 2 cores)
```

1. **`sce`:** 91.2% of random policy pairs satisfy the self-confirming condition, so passing it is weak evidence about learning.
2. **`floor`:** with exact on-path values, greedy play alone implies a median undervaluation of 14.4% of the best deviation (observed: 17.5%).
3. **`grim`:** a rule that never leaves the minmax price attains *U*(δ) from the target state at all six δ, but earns less on average over the 225 initial states (e.g. 1.515 vs 1.745 at δ = 0.95).
4. **`grid`:** the stable planner share is 86.6% at ξ = 0.1 (independent seeds; 86.7% in Table XII), 59.1% at ξ = 0.5 and 43.1–84.5% at ξ = 1, where several planner rules are equally profitable against a best-responding follower. Reactive optimizers are excluded in every case.
