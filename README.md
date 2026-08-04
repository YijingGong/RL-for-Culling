# RL-for-Culling — production-level (5-state) model

Code for **"Optimizing Dairy Cow Replacement Decisions Using Deep Reinforcement Learning in an Evolving Stochastic Environment"** (Gong, da Silva, Cabrera; University of Wisconsin–Madison, Department of Animal Science).

A Deep Q-Network (DQN) agent makes monthly keep-vs-replace decisions for individual dairy cows, maximizing the expected discounted sum of net returns over a 15-year horizon, trained under five economic scenarios.

> **Branch note.** This `production-state-variable` branch extends the manuscript model (branch `main`) with a **fifth state variable: a persistent per-cow production level**. Because that variable is *continuous*, the DQN takes it as a network input and generalizes over it, whereas an exact tabular DP would have to discretize it — the intended demonstration of the curse-of-dimensionality advantage of DRL over DP. Everything else about the MDP, reward, and DQN is unchanged from `main`.

## MDP formulation

| Component | Definition |
|---|---|
| **State** | `(parity, MAC, MIP, CM, prod_level)` — parity ∈ {0…12}, month after calving (MAC) ∈ {0…20}, month in pregnancy (MIP) ∈ {0…9}, clinical mastitis (CM) ∈ {0, 1}, and **`prod_level`** = continuous per-cow milk-yield multiplier ∈ [0.67, 1.33] |
| **Action** | `keep` or `replace` |
| **Reward** | Monthly net return: milk + calf − feed − breeding − mastitis treatment; replacement reward = slaughter − heifer cost |
| **Transitions** | Stochastic: conception, mastitis incidence/recovery, on-farm mortality (parity- and CM-dependent) |
| **Forced replacement** | (1) on-farm mortality, (2) parity > 12 at calving, (3) MAC > 20 while open |
| **Horizon / discount** | 180 months (15 yr) per episode, γ = 0.95 |

The agent is trained tabula rasa — it observes only `(s, a, r, s')` tuples, not the transition probabilities. Exploration is ε-greedy with ε decayed 1.0 → 0.01.

## The production level (5th state variable)

- `prod_level` is a **persistent per-cow multiplier** on the whole Wood's lactation curve.
- Drawn once when a cow enters the herd from a truncated **Normal(mean = 1.0, SD = 0.11)**, held **constant for her whole life**, and **resampled for each replacement heifer**.
- SD = 0.11 is the between-cow (animal) variance component of 305-d milk yield in US Holsteins (Li et al., 2022) — the persistent within-herd spread (repeatability ≈ 0.47). No within-lactation noise, no genetic gain in this version.
- `prod_level` scales monthly milk, and therefore both **milk income** and **DMI/feed cost**. Slaughter value, conception, and mortality are unaffected (v1 simplification).

**Network vs. Q-table.** Because `prod_level` is continuous, the trained **network weights (`<name>_model.pth`) are the source of truth** and are used for all policy evaluation. The pickled `<name>.pkl` "Q-table" is only a *gridded convenience artifact* — the network evaluated at five discrete production levels (0.7, 0.85, 1.0, 1.15, 1.3) for tabular analysis. Do not look policies up in the gridded `.pkl` for a continuous state.

## Repository layout

```
RL-for-Culling/  (branch: production-state-variable)
├── cow_environment2.py        # Dairy-cow MDP environment (5-tuple state, transitions, reward, prod_level)
├── animal_constants_2025.py   # Economic + biological params: 2025 baseline (BL)  [+ PRODUCTION_MULT_*]
├── animal_constants_OG.py     # Oversupply heifer market, good milk market
├── animal_constants_OB.py     # Oversupply heifer market, bad  milk market
├── animal_constants_UG.py     # Undersupply heifer market, good milk market
├── animal_constants_UB.py     # Undersupply heifer market, bad  milk market
├── utility.py                 # State-validity helpers (validates first 4 fields; accepts 5-tuples)
│
├── dqn_learning.py            # DQN training loop (state_dim = 5; network is the policy)
├── net_utils.py               # Backend-agnostic loader for the trained network (QFunction) — source of truth
├── evaluate_dqn.py            # Single-model Monte Carlo evaluation (network-based, continuous prod_level)
├── local_evaluate.py          # Batch Monte Carlo evaluation of all trained models
├── aggregate_results.py       # Aggregate _eval files → long-format CSV + paper tables
│
├── visualize_summary.py       # Cross-scenario summary figure
├── visualize_scenario.py      # Per-scenario policy figures (heatmaps, boundary, line plots)
├── visualize_production.py    # Production-level figures (queries the network; continuous prod_level)
├── visualize_single.py        # Quick single-model visualization for the 5-state DQN
│
├── run_dqn_prod.sh            # CHTC executable: unpack + train one (scenario, seed)
├── dqn_jobs_prod.sub          # HTCondor submit file (5 scenarios × 5 seeds)
├── arg_matrix.csv             # (scenario, seed) pairs consumed by the submit file
├── run_local_pipeline.sh      # Local driver: extract → evaluate → aggregate → plot
├── extract_runtimes.sh        # Collect per-job runtimes from result logs
│
└── prod_outputs/, collected*/, outputs*/   # Results & intermediate artifacts (gitignored, regenerated)
```

## Scenarios

The 2025 baseline (BL) uses 12-month average USDA prices (Nov 2024 – Oct 2025); the four hypothetical scenarios cross heifer supply (over/under) with milk market quality (good/bad):

| Code | Heifer supply | Milk market |
|---|---|---|
| `2025` | baseline (USDA) | baseline (USDA) |
| `OG` | oversupply | good |
| `OB` | oversupply | bad |
| `UG` | undersupply | good |
| `UB` | undersupply | bad |

Five random seeds per scenario (42, 123, 456, 789, 1024) ⇒ 25 independent training runs.

## How to run

### Train one scenario/seed (locally, for debugging)

```bash
python dqn_learning.py --filename outputs/DQN_prod_2025_seed42.pkl \
    --episodes 500000 --scenario 2025 --seed 42
```

| Flag | Description |
|---|---|
| `--scenario` | One of `2025`, `OG`, `OB`, `UG`, `UB` |
| `--seed` | Random seed (numpy / torch / Python) |
| `--episodes` | Training episodes (CHTC runs use 500,000) |
| `--filename` | Output `.pkl` (also drives `_model.pth` and `_run.log`) |

### Train on CHTC (UW–Madison Center for High Throughput Computing)

25 batch jobs, one `(scenario, seed)` pair each from `arg_matrix.csv`:

```bash
condor_submit dqn_jobs_prod.sub
```

Each job emits `DQN_prod_<SCENARIO>_seed<SEED>_results.tar.gz` (network weights, gridded Q-table, run log).

### Local post-processing

After downloading the result tarballs into one directory:

```bash
bash run_local_pipeline.sh /path/to/tarballs/      # extract → evaluate → aggregate → plot
bash run_local_pipeline.sh . --force               # re-evaluate all models
```

Evaluation uses the trained **network** (continuous `prod_level`), aggregates the five seeds per scenario into mean ± 95% CI, and writes paper tables and figures into `prod_outputs/` (gitignored).

## Dependencies

- Python 3.9+
- `numpy`, `scipy`, `matplotlib`
- `torch` (PyTorch) — training, and network-based evaluation/visualization (`net_utils.py` also has a NumPy-only fallback for the forward pass)
- HTCondor (only for CHTC training)

## Reproducibility

All randomness (Python, numpy, torch CPU/CUDA) is seeded in `dqn_learning.py`; PyTorch is forced deterministic. Given the same `(scenario, seed)`, training is reproducible.

## Citation

> Gong, Y., da Silva, L. H., & Cabrera, V. E. *Optimizing Dairy Cow Replacement Decisions Using Deep Reinforcement Learning in an Evolving Stochastic Environment.*

## License

MIT — see [LICENSE](LICENSE).

## Contact

Yijing Gong — gong44@wisc.edu — Department of Animal Science, University of Wisconsin–Madison.
