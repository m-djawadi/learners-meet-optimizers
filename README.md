# Learners Meet Optimizers

**Equilibrium, deterrence and extortion in algorithmic pricing.**

Independent Q-learning pricing algorithms are known to sustain supra-competitive prices ([Calvano et al., 2020](https://doi.org/10.1257/aer.20190623)). This repository asks two game-theoretic questions about that result:

1. Is the learned collusion an equilibrium of the game the firms play?
2. Does it survive a competitor that *optimizes* instead of learning?

The firms condition only on last period's prices. A best response to any fixed rival strategy is therefore a finite Markov decision process (225 states) that can be solved exactly. This makes exact equilibrium tests and exact optimizers possible. The repository contains the full replication, every experiment, saved session and summary results, the figures, and the paper.

## Main findings

At δ = 0.95 with 15 prices (1,000 sessions each). Profit gain Δ: 0 = competitive (Nash), 1 = monopoly.

| Market | Collusion Δ | Mean price | Learner | Rival | NE on the cycle | SPE |
|---|---|---|---|---|---|---|
| Q-learner vs Q-learner | 0.85 | 1.79 | 0.85 | 0.85 | ≤ 0.3% | 0% |
| Q-learner vs reactive optimizer (re-optimizes every 10⁴ periods) | 0.71 | 1.71 | 0.72 | 0.71 | 65% | 0% |
| Q-learner vs planning optimizer (commits, anticipating the learner) | 0.86 | 1.85 | −0.03 | 1.74 | – | – |
| Optimizer vs optimizer (alternating exact best responses) | 0.14 | 1.51 | – | – | 99.7% | 99.7% |

Nash price 1.473, monopoly (joint-profit) price 1.925.

The two equilibrium tests differ in the starting states they cover:

- **NE on the cycle:** no deviation of any length, through any states, pays from any state of long-run play.
- **SPE (subgame perfect):** the same holds from every one of the 225 states.

Both are exact computations, and both test against all deviations, because a best response to a one-period-memory rival is a Markov decision process.

- **Learned collusion is almost never a Nash equilibrium. It can be rationalized as a self-confirming equilibrium, but that is a weak requirement.**
  - In the baseline sample of 1,000 pairs of Q-learners, 491 pass the on-path test used in the literature, but none is a Nash equilibrium on its limit cycle and none is subgame perfect (3 of 1,000 pass the NE test in a second sample). On a 100-price grid, 70% pass the on-path test and none the NE test.
  - Comparing each learner's own *Q*-values with true values against its rival's final policy shows why: on the cycle every *Q*-value is within 1% of the truth in 97% of sessions, whereas the first step of the best deviation is undervalued in all 999 sessions that have a profitable one (median −17.5%, vs +16.8% true deviation gain). Greedy play alone implies most of that undervaluation (14.4%), so the informative finding is the on-path accuracy. Every learned pair can be rationalized as a *self-confirming equilibrium*: if each firm believes that any deviation is answered with the minmax price forever, a belief that is correct on the path of play, then following the learned path is optimal for both firms in all 1,000 sessions. The condition is weak, however: 91% of 10,000 random policy pairs also satisfy it.
  - Scaling exploration decay β so that every state–action cell receives the same expected visits (ν = 21.5) keeps two-learner collusion high on finer grids (0.88 at 25 prices, 0.87 at 50, vs 0.81 and 0.71 with β fixed), while 0% of two-learner sessions pass the NE test.
  - Exploiting a frozen learner moves profit to the exploiter (profit gain 1.34 for the exploiter and 0.08 for the learner, 0.71 jointly). The mean price barely moves (1.78 vs 1.79), and consumer surplus rises only from 0.434 to 0.463 (competitive level 0.715).
- **Reactive optimizers don't restore competition.**
  - A learner facing a firm that keeps best-responding every 10⁴ periods settles at Δ ≈ 0.71–0.72 on every grid from 15 to 100 prices (δ = 0.95). The pair is a Nash equilibrium on the cycle in 65% of sessions at 15 prices (8–25% on finer grids) but almost never subgame perfect, because the learner's actions at states it stopped visiting are not optimized.
  - The learner acquires a deterrent it lacks in self-play. Its *coercion index* rises from 0.11 to 0.72, and carries over to unfamiliar exact optimizers that are patient (0.60 vs 0.06 at rival δ = 0.8; 0.44 vs 0.07 at δ = 0.6). It fades as the rival becomes less patient (0.28 at δ = 0.4; 0.04 for a myopic rival, below the 0.10 a learner gets without any threat). If the optimizer sees only realized prices rather than the full policy, collusion persists (0.43–0.71) but the deterrent and cycle-NE share drop sharply (coercion ≤ 0.27, NE ≤ 30%).
- **Planning optimizers extort, and a linear-programming bound limits how much.**
  - A firm that commits to a strategy while anticipating the learner's best response reaches Δ = 1.74 at δ = 0.95 and holds the learner just below Nash profit (−0.03). Prices rise.
  - For *match-or-punish* rules and an extension with a separate exit price (*match–punish–exit* rules), exact conditions under which the learner complies and returns after a deviation are derived and verified against exact best responses for every rule in both families (3,375 and 47,250 rules).
  - Exit rules beat match-or-punish rules at moderate δ (1.14 vs 0.97 at δ = 0.4) and reach the constant-path bound *U*(δ) at 79 of 100 values; multi-step one-period-memory punishment ladders reach *U*(δ) at δ = 0.65 and 0.90 as well. Averaging the follower's permanent-deviation constraint yields a general LP upper bound *Ū*(δ) on *any* deterministic commitment (of any memory, constant or cyclic); cycles of length ≤ 8 achieve 96–99.9% of *Ū*(δ) at the eight δ values tested (at δ = 0.95, *Ū* = 1.761 vs 1.745 from one-period memory).
- **At δ = 0.95, every fixed pairing with a Q-learner stays collusive; among the fixed pairings in the table above, only two reactive optimizers approach the competitive level** (Δ = 0.04–0.14 in every market, at subgame-perfect equilibria).
- **Beyond Q-learning:**
  - Extortion carries over to an actor-critic learner.
  - The deterrent does so only from a favourable starting point. From a flat start, an optimizer drives the actor-critic to competition (Δ = 0.01–0.07).
- **Endogenous algorithm choice (evolutionary meta-game):**
  - When firms choose among Q-learning (*Q*), reactive optimization (*R*) and planning optimization (*P*) at δ = 0.95, reactive optimization is eliminated and planners and learners play Hawk–Dove. The unique evolutionarily stable strategy (87% planners, 13% learners) attracts every interior trajectory of the replicator dynamics and lowers the mean industry profit gain to 0.08 (consumer surplus 0.670 vs 0.439 under universal Q-learning).
  - This is not competitive pricing. In 75% of matches two planners punish each other at the lowest grid price (1.43, below Nash), and in 23% a planner extorts a learner at a mean price of 1.85.
  - The mix depends on the price grid. The 95% bootstrap interval for the planner share (86.7–86.8%) covers sampling error only: the share is 59% at ξ = 0.5 and 43–85% at ξ = 1, depending on which of several equally profitable planner rules is used.
  - At the other four δ tested the stable mix is also unique, with 58–79% planners and at most 0.45% reactive optimizers. At δ = 0.8 this is a numerical result, because the first condition of Proposition 4 fails there (0.501 < 0.511).
  - A fourth algorithm, forgiving price matching, would earn −0.40 in this population and cannot enter it, but a population that already uses it is also evolutionarily stable, at near-monopoly profits.

![Robustness across markets](figures/S1_robustness.png)

![Optimal commitment against a best-responding learner](figures/T1_extortion_theory.png)

## Repository layout

```
src/                 code (run every command from the repository root)
  calvano.py         market, compiled Q-learning kernel, exact best responses, equilibrium tests
  run.py             replication of Calvano et al. (2020): baseline and (alpha, beta) grid
  extension.py       exploitation and re-learning experiments
  novelty.py         equilibrium audit: validation, discount factor, rival types, learning trajectory
  pilot_coercion.py  optimal exploitation of frozen learners; alternating exact best responses
  pilot_scratch.py   Q-learner vs reactive optimizer from scratch (update interval, delta, starting point)
  paper_suite.py     robustness across markets; planning optimizer (commitment search)
  gaps.py            commitment theory, match-punish-exit rules; actor-critic experiments
  actor_critic.py    tabular softmax actor-critic learner
  spe_check.py       equilibrium status of every reported profile: NE on the cycle and SPE
  checks.py          supporting checks: random-policy benchmark, undervaluation floor, grim rule, wider price grids
  revision.py        self-confirming equilibrium test, price-only observability, unfamiliar rivals, equal exploration, LP commitment bound, evolutionary algorithm-choice game
  figures.py         figure style (IEEE column widths)
results/             saved outputs (one row per session, plus summaries for the (alpha, beta) grid and 50/100-price SPE re-checks)
figures/             every figure, PDF and PNG
paper/               the paper (LaTeX source, figures, PDF)
docs/experiments.md  full guide: every command, run time and result table
```

## Quick start

```bash
git clone https://github.com/m-djawadi/learners-meet-optimizers.git
cd learners-meet-optimizers
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/run.py baseline        # replication of Calvano et al., 1,000 sessions, about 1 minute on 8 cores
```

## Reproducing the paper

All seeds are fixed. In our checks, rerunning a sample of the commands with the same seeds reproduced the saved results (tested with Python 3.13, NumPy 2.5, Numba 0.68, SciPy 1.18, Matplotlib 3.11). Times are for an 8–10 core laptop.

| Paper section | Command | Time |
|---|---|---|
| IV Replication | `python src/run.py baseline` and `python src/run.py grid` | ~1 min, ~3 min |
| V Equilibrium audit | `python src/novelty.py all` and `python src/extension.py run` (checks: `--eps0 0.05`, `--eps0 0.2`) | ~2 min, ~1 min each |
| VI Reactive optimizers | `python src/pilot_coercion.py` | seconds |
| | `python src/pilot_scratch.py --sessions 1000 --K 1000 10000 100000 0` | ~15 s |
| | `python src/pilot_scratch.py --sessions 300 --delta 0 0.3 0.45 0.65 0.8 --out pilot_scratch_delta` | seconds |
| | `python src/pilot_scratch.py --sessions 300 --init calvano flat --selfplay --out pilot_scratch_init` | ~1 min |
| | `python src/paper_suite.py grid` (15, 25, 50 prices; μ = 0.1, 0.5; add `--fresh` to recompute markets already saved) | ~15 min |
| | `python src/paper_suite.py grid --grids 100 --mus 0.25 --sessions 300` | ~2.5 h |
| VII Planning optimizer | `python src/paper_suite.py commit`, `python src/gaps.py theory` and `python src/gaps.py exit` | ~1 min, seconds, ~3 min |
| VIII Actor-critic | `python src/gaps.py ac` | ~2 min |
| V–IX Beliefs, observability, unfamiliar rivals, equal exploration, LP bound & algorithm choice | `python src/revision.py beliefs`, `observe`, `deter`, `bound`, `choice`, `robust`; `python src/revision.py explore --grids 15 25 --sessions 300`; `python src/revision.py explore --grids 50 --sessions 200` | ~30 min + ~30 min |
| V, VII, IX Supporting checks | `python src/checks.py all` (after `revision.py beliefs`) | ~7 min on 2 cores |
| NE and SPE shares | `python src/spe_check.py all`, then `python src/spe_check.py markets --grids 50 --mus 0.25` and `python src/spe_check.py markets --grids 100 --mus 0.25 --sessions 300` | ~5 + 10 min + 2 h |
| Figures and tables (after the simulations) | `python src/run.py figures`, `python src/extension.py figures`, `python src/novelty.py figures`, `python src/paper_suite.py figures`, `python src/gaps.py figures`, `python src/revision.py figures` | seconds |

Use `--workers N` to set the number of processes. Long runs show a progress bar, and `paper_suite.py grid` resumes where it stopped if interrupted. [`docs/experiments.md`](docs/experiments.md) describes every experiment and gives all result tables.

## The paper

[`paper/main.pdf`](paper/main.pdf) is built from [`paper/main.tex`](paper/main.tex) (IEEE two-column). To compile it, upload the `paper/` folder to Overleaf, or run `pdflatex main.tex` twice with a TeX distribution that includes `IEEEtran`.

## Citation

If you use this code, please cite it as in [`CITATION.cff`](CITATION.cff):

> M. Javadi, *Learners Meet Optimizers: Equilibrium, Deterrence and Extortion in Algorithmic Pricing*, 2026. https://github.com/m-djawadi/learners-meet-optimizers

## License

The code is released under the MIT License (see [`LICENSE`](LICENSE)). The paper, figures and results are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Acknowledgements

This work began as a course project for ECE1657 *Game Theory and Evolutionary Games* at the University of Toronto. The market model and learning protocol follow Calvano, Calzolari, Denicolò and Pastorello (2020).
