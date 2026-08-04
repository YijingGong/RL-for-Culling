# RL-for-Culling

Code for **"Optimizing Dairy Cow Replacement Decisions Using Deep Reinforcement Learning in an Evolving Stochastic Environment"** (Gong, da Silva, Cabrera; University of Wisconsin–Madison, Department of Animal Science).

A Deep Q-Network (DQN) agent is trained to make monthly keep-vs-replace decisions for individual dairy cows, with the goal of maximizing the expected discounted sum of net returns over a 15-year horizon. The agent is trained from scratch under five economic scenarios and evaluated against the dairy replacement literature.

> **This branch (`dp-benchmark`)** adds an *exact* dynamic-programming (DP) solution of the same MDP, used as ground truth for a direct DP-vs-DRL comparison. See [Dynamic-programming (DP) benchmark](#dynamic-programming-dp-benchmark) below.

## Project layout

```
RL-for-Culling/
├── cow_environment2.py         # Simulated dairy-cow MDP environment (state, transitions, reward)
├── animal_constants_2025.py    # Economic + biological parameters: 2025 baseline (BL)
├── animal_constants_OG.py      # Oversupply heifer market, good milk market
├── animal_constants_OB.py      # Oversupply heifer market, bad milk market
├── animal_constants_UG.py      # Undersupply heifer market, good milk market
├── animal_constants_UB.py      # Undersupply heifer market, bad milk market
├── utility.py                  # State-validity helpers (possible_state, possible_state2)
│
├── dqn_learning.py             # DQN training loop (entry point on CHTC)
├── evaluate_dqn.py             # Single-model Monte Carlo policy evaluation
│
├── run_dqn.sh                  # CHTC executable: unpack, train one (scenario, seed)
├── dqn_jobs.sub                # HTCondor submit file: 25 jobs (5 scenarios × 5 seeds)
├── arg_matrix.csv              # (scenario, seed) pairs consumed by dqn_jobs.sub
│
├── local_evaluate.py           # Batch Monte Carlo evaluation of all 25 trained Q-tables
├── aggregate_results.py        # Aggregate _eval files into long-format CSV + paper tables
├── visualize_summary.py        # 4-panel cross-scenario summary figure
├── visualize_scenario.py       # Per-scenario figures (policy maps, parity dist, etc.)
├── run_local_pipeline.sh       # Driver: extract → evaluate → aggregate → plot
│
├── dp_solver.py                # Exact DP (value iteration) — ground-truth benchmark
├── build_comparison.py         # DP-vs-DRL summary table (dp_results/dp_vs_dqn_summary.md)
├── compare_dp_dqn.py           # State-by-state DP–DQN agreement, aggregated over seeds
├── dp_pregVal_CMCost_literature/
│   └── compute_dp_literature.py  # Literature-exact preg value / CM cost from DP Q-tables
│
├── dp_results/                 # DP solutions + per-cell tables (gitignored)
├── DQN vs DP preg CM value/    # DP-vs-DQN pregnancy / CM comparison CSVs (gitignored)
└── outputs/                    # Local training/eval artifacts (gitignored)
```

## MDP formulation

| Component | Definition |
|---|---|
| **State** | `(parity, MAC, MIP, CM)` where parity ∈ {0…12}, month after calving (MAC) ∈ {0…20}, month in pregnancy (MIP) ∈ {0…9}, clinical mastitis (CM) ∈ {0, 1} |
| **Action** | `keep` or `replace` |
| **Reward** | Monthly net return: milk + calf − feed − breeding − mastitis treatment, with replacement reward = slaughter − heifer cost |
| **Transitions** | Stochastic: conception, mastitis incidence/recovery, on-farm mortality (parity- and CM-dependent) |
| **Forced replacement** | (1) on-farm mortality, (2) parity > 12 at calving, (3) MAC > 20 while open |
| **Horizon / discount** | 180 months (15 yr) per episode, γ = 0.95 |

The agent is trained tabula rasa — it does not observe the underlying transition probabilities, only `(s, a, r, s')` tuples sampled from the environment. Exploration is ε-greedy with ε decayed from 1.0 to 0.01.

## Scenarios

Five economic scenarios are evaluated. The 2025 baseline (BL) uses 12-month average USDA market prices (Nov 2024 – Oct 2025). The four hypothetical scenarios cross heifer supply (over vs under) with milk market quality (good vs bad):

| Code | Heifer supply | Milk market |
|---|---|---|
| `2025` | baseline (USDA) | baseline (USDA) |
| `OG` | oversupply | good |
| `OB` | oversupply | bad |
| `UG` | undersupply | good |
| `UB` | undersupply | bad |

Five random seeds per scenario (42, 123, 456, 789, 1024) ⇒ 25 independent training runs.

## How to run

### 1. Train on CHTC (UW–Madison Center for High Throughput Computing)

The training is parallelized as 25 batch jobs. Each job runs `run_dqn.sh` with one `(scenario, seed)` pair from `arg_matrix.csv` and trains for 500,000 episodes.

Bundle the project once:

```bash
tar -czf project.tar.gz cow_environment2.py utility.py dqn_learning.py evaluate_dqn.py animal_constants_*.py
```

You also need a `packages.tar.gz` containing the Python deps used on the execute node (numpy, scipy, torch). Then on the CHTC submit node:

```bash
condor_submit dqn_jobs.sub
```

Each job emits `DQN_<SCENARIO>_seed<SEED>_results.tar.gz` containing the trained Q-table, model weights, and run log.

### 2. Local post-processing pipeline

After downloading all 25 result tarballs from CHTC into a single directory, run:

```bash
bash run_local_pipeline.sh /path/to/tarballs/
```

This script (idempotent — safe to re-run):

1. Extracts tarballs into `collected/`
2. Verifies all 25 Q-tables are present
3. Runs Monte Carlo policy evaluation (`local_evaluate.py`) — 1,000 overall episodes + 500 per starting parity per Q-table
4. Aggregates results across seeds (`aggregate_results.py`) → `outputs/aggregated_results.csv` + paper-ready tables in `outputs/tables/`
5. Builds a cross-scenario summary figure (`visualize_summary.py`)
6. Builds per-scenario figures (`visualize_scenario.py`)

Useful flags:

```bash
bash run_local_pipeline.sh .                # cached extraction + cached eval
bash run_local_pipeline.sh . --force        # re-evaluate all Q-tables
bash run_local_pipeline.sh . --re-extract   # re-extract tarballs from scratch
```

### 3. Run a single training locally (for debugging)

```bash
python3 dqn_learning.py \
    --filename outputs/DQN_2025_seed42.pkl \
    --episodes 500000 \
    --scenario 2025 \
    --seed 42 \
    --restart
```

Argument summary:

| Flag | Description |
|---|---|
| `--scenario` | One of `2025`, `OG`, `OB`, `UG`, `UB` |
| `--seed` | Random seed for numpy / torch / Python |
| `--episodes` | Training episodes (default 1,000,000; CHTC runs use 500,000) |
| `--filename` | Output `.pkl` (also drives the `_model.pth` and `_run.log` paths) |
| `--restart` | Ignore any existing checkpoint and start fresh |

## Outputs of evaluation

For each trained Q-table the pipeline produces:

- `*_eval.csv` — overall metrics (annualized stall value, culling rates, parity distribution, mastitis cost by lactation stage)
- `*_eval.pkl` — full evaluation artifacts (per-parity discounted values, steady-state distributions, etc.)

`aggregate_results.py` then collapses the five seeds per scenario into mean ± 95% CI for every metric, and writes the per-paper tables:

- `table_cross_scenario_summary.csv`
- `table_culling_rates.csv` (voluntary / death / forced / total)
- `table_parity_distribution.csv`
- `table_replacement_distribution.csv`
- `table_pregnancy_value_<SC>.csv` — economic value of pregnancy per parity
- `table_mastitis_cost_<SC>.csv` — cost of CM by lactation stage

## Dynamic-programming (DP) benchmark

An **exact** dynamic-programming solution of the same dairy-cow replacement MDP that the DQN learns, used as ground truth for a direct DP-vs-DRL comparison.

### What it does

`dp_solver.py` solves the infinite-horizon discounted MDP (γ = 0.95) by value iteration. It is consistent with the DQN by construction:

- imports the **same parameters** (`animal_constants_*.py`) and the **same reward functions** (`CowEnv.calculate_milk_income`, `calculate_feed_cost`, `calculate_slaughter_income`);
- reproduces the **exact transition logic of `CowEnv.step()`** analytically (every stochastic branch and forced-replacement rule enumerated with its probability), giving the exact optimal value function `V*`, action-value function `Q*`, and greedy policy;
- saves `Q*` in the **same dict format** as the DQN `q_table`, so the two are directly comparable.

**State space:** 2,209 valid states (`possible_state2`, DNB window 3–10). Value iteration converges in ~420 sweeps (final Bellman residual < 1e-7) in a few seconds per scenario.

### Definition of derived quantities

All economic quantities are computed from the **cow value = retention payoff = Q(s, keep) − Q(s, replace)** (manuscript **Eqn 4**), so the DP and the DRL use one identical definition:

| Quantity | Definition | Reference |
|---|---|---|
| **Cow value / retention payoff** | Q(s, keep) − Q(s, replace) | Van Arendonk (1985); De Vries (2006); Cabrera (2012) |
| **Value of a new pregnancy** | cow value(pregnant) − cow value(open), same month | De Vries (2006) |
| **Cost of clinical mastitis** | cow value(healthy) − cow value(CM), same month | Bar et al. (2008); Cha et al. (2011) |

`compute_dp_literature.py` additionally reproduces the *literature-exact* screens: pregnancy value (De Vries 2006) and CM cost (Cha et al. 2014) reported only where both compared states have positive retention payoff.

### How to reproduce

```bash
python dp_solver.py --scenario all --outdir dp_results   # exact DP, all 5 scenarios
python build_comparison.py                               # writes dp_results/dp_vs_dqn_summary.md
python compare_dp_dqn.py --scenario 2025 --dp dp_results/dp_2025_qtable.pkl   # state-by-state, 5 seeds
python dp_pregVal_CMCost_literature/compute_dp_literature.py                  # literature-exact tables
```

Data sources produced (all gitignored): `dp_results/dp_summary.json` (all DP values), `dp_results/dp_vs_dqn_summary.md` (side-by-side table), `dp_results/dp_<scn>_pregnancy.csv` and `dp_<scn>_cm_cost.csv` (per-cell).

### Results (exact DP)

**Economic performance and herd structure**

| Scenario | Annual return / stall | Annual culling rate | Mean parity | Productive life |
|---|---|---|---|---|
| BL (2025) | $3,101 | 26.3% | 2.69 | 3.80 yr |
| OG | $3,824 | 19.4% | 3.40 | 5.16 yr |
| OB | $1,061 | 19.1% | 3.39 | 5.23 yr |
| UG | $4,580 | 20.0% | 3.31 | 4.99 yr |
| UB | $1,829 | 21.1% | 3.15 | 4.73 yr |

**Value of a new pregnancy** (healthy cows, average over conception MAC 3–10)

| Scenario | Parity 1 | Parity 2 | Parity 3 |
|---|---|---|---|
| BL (2025) | $416 | $284 | $196 |
| OG | $474 | $511 | $507 |
| OB | $353 | $395 | $374 |
| UG | $837 | $758 | $658 |
| UB | $765 | $653 | $529 |

**Cost of clinical mastitis** (open cows, by lactation stage)

| Scenario | Early (MAC 1–3) | Mid (MAC 4–6) | Late (MAC 7–9) | Extended (MAC ≥10) |
|---|---|---|---|---|
| BL (2025) | $399 | $346 | $243 | $132 |
| OG | $585 | $562 | $410 | $210 |
| OB | $399 | $383 | $288 | $156 |
| UG | $497 | $470 | $324 | $151 |
| UB | $307 | $291 | $205 | $94 |

### Validation: exact DP vs. DRL

**Baseline (2025) — DP vs. DRL, one identical definition**

| Quantity | DP (exact) | DRL (manuscript) | Difference |
|---|---|---|---|
| Annual return / stall | $3,101 | $3,082 | 0.6% |
| Annual culling rate | 26.3% | 28.5% | 2.2 pp* |
| Mean parity | 2.69 | 2.7 | ~0 |
| Productive life | 3.80 yr | 3.5 yr | 0.3 yr |
| Pregnancy value, parity 1 | $416 | $418 | 0.5% |
| Pregnancy value, parity 2 | $284 | $313 | ~10% |
| Pregnancy value, parity 3 | $196 | $231 | ~18% |
| CM cost, early (MAC 1–3) | $399 | $387 | 3% |
| CM cost, mid (MAC 4–6) | $346 | $339 | 2% |
| CM cost, late (MAC 7–9) | $243 | $293 | ~20% |
| CM cost, extended (≥10) | $132 | $147 | 11% |

\* Annual culling rate is defined **identically** on both sides (voluntary + mortality + involuntary exits per cow-year); the DP value is computed exactly from the policy's stationary distribution, the DRL value by Monte-Carlo simulation. The ~2 pp gap is a genuine, small policy-approximation difference (the DRL policy culls slightly more than the exact optimum), not a bookkeeping artifact.

**State-by-state DP–DRL agreement** (mean ± SD over 5 seeds per scenario). Policy agreement = fraction of states where DQN and DP choose the same keep/replace action; cow-value correlation / MAE compare Q_keep − Q_replace across all 2,209 common states.

| Scenario | Policy agreement | Cow-value corr. | Cow-value MAE |
|---|---|---|---|
| BL (2025) | 93.5% ± 2.0 | 0.874 ± 0.018 | $152 ± 31 |
| OB | 94.7% ± 0.8 | 0.977 ± 0.005 | $52 ± 10 |
| OG | 94.8% ± 1.0 | 0.973 ± 0.004 | $92 ± 18 |
| UB | 93.3% ± 2.1 | 0.950 ± 0.018 | $129 ± 35 |
| UG | 94.5% ± 1.5 | 0.950 ± 0.014 | $165 ± 45 |

Across all scenarios and every seed the DQN agrees with the exact optimal action on **~93–95%** of states, with cow-value correlation **0.87–0.98**. The larger residuals in late-lactation and high-parity cells reflect genuine DRL approximation error in rarely-visited state–action pairs, not a definitional mismatch.

## Dependencies

- Python 3.9+
- `numpy`, `scipy`, `matplotlib`, `pickle` (stdlib)
- `torch` (PyTorch) — used by `dqn_learning.py`
- HTCondor (only for CHTC training)

## Reproducibility

All randomness (Python, numpy, torch CPU/CUDA) is seeded in `dqn_learning.py` via `set_all_seeds(seed)`. PyTorch is forced into deterministic mode (`cudnn.deterministic=True`, `cudnn.benchmark=False`). With the same `(scenario, seed)` pair, training is reproducible.

## Citation

If you use this code, please cite:

> Gong, Y., da Silva, L. H., & Cabrera, V. E. *Optimizing Dairy Cow Replacement Decisions Using Deep Reinforcement Learning in an Evolving Stochastic Environment.*

## License

MIT — see [LICENSE](LICENSE).

## Contact

Yijing Gong — gong44@wisc.edu — Department of Animal Science, University of Wisconsin–Madison.
