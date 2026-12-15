"""
Evaluation script for DQN transfer learning results (2025 -> UB).

Mirrors local_evaluate.py exactly — same 3 evaluation types, same episode
counts, same CSV/PKL output format — but hardcoded to the UB scenario.

Evaluation types (matching local_evaluate.py):
  1. Overall Monte Carlo evaluation + steady-state (eval_episodes, default 1000)
     evaluate_policy() — random starts, tracks parity dist + culling categories
  2. Per-parity evaluation (parity_episodes per parity, default 500)
     evaluate_by_starting_parity() — fixed start per parity

The steady-state distribution is derived from evaluate_policy() (same as
local_evaluate.py — there is no separate evaluate_steady_state_distribution()
call; that function is kept for reference but not used in the pipeline).

Usage:
    # Evaluate all available seeds in collected_transfer/
    python3 transfer_evaluate.py --collected_dir collected_transfer/

    # Evaluate a single file
    python3 transfer_evaluate.py --single collected_transfer/DQN_prod_transfer_2025_to_UB_seed42.pkl

    # Skip already-evaluated files
    python3 transfer_evaluate.py --collected_dir collected_transfer/ --skip_existing
"""

import argparse
import numpy as np
import pickle
import os
import csv
import time
import glob
import random

import cow_environment2
import utility
from net_utils import QFunction   # trained network = policy (handles continuous prod_level)

parity_range = range(13)
mim_range = range(21)
mip_range = range(10)
disease_range = range(2)

# Evaluation is always under the UB scenario (Phase 2 target)
EVAL_SCENARIO = "UB"


def load_q_table(pkl_path):
    """Load the Q-table from a saved .pkl file."""
    with open(pkl_path, 'rb') as f:
        q_table, rewards_per_episode, epsilon = pickle.load(f)
    return q_table, rewards_per_episode


def get_action(qf, state):
    """Greedy action from the trained network, which takes the continuous
    production level as input (the gridded Q-table cannot be looked up for a
    continuous prod_level, so the network is the source of truth)."""
    q_keep, q_replace = qf.q(state)
    return 'keep' if q_keep >= q_replace else 'replace'


def classify_replacement(event):
    """
    Classify the replacement event reported by CowEnv.step() in env.last_event.

    The environment knows which branch it took, so this replaces the earlier
    inference from (state, next_state), which missed replacements that no longer
    pass through the springer state and counted deaths in boundary states as
    involuntary.

    Args:
        event (str or None): env.last_event after a step: None, 'voluntary',
            'death', 'forced_parity' or 'forced_mac'.

    Returns:
        str or None: 'voluntary', 'death', 'involuntary', or None (no replacement)
    """
    if event == 'voluntary':
        return 'voluntary'
    if event == 'death':
        return 'death'
    if event in ('forced_parity', 'forced_mac'):
        return 'involuntary'
    return None


def evaluate_policy(qf, env, num_episodes=1000, max_steps=180, gamma=0.95,
                    seed=None, burn_in=120):
    """
    Evaluate a policy by running Monte Carlo episodes from random starts.
    Also tracks parity distribution and replacement events (steady-state).
    Identical to local_evaluate.py.
    Returns: (overall_results, steady_state_results)
    
    Each episode first follows the policy for burn_in months without recording
    (120 by default), so the herd reaches its steady state, and then records
    max_steps months (180, i.e. 15 years). A random-start herd holds too many old
    cows; without the burn-in the culling rate is overstated by about 2-3 points.
    """
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)

    episode_rewards = []
    discounted_rewards = []

    parity_counts = {p: 0 for p in range(13)}
    replacement_parity_counts = {p: 0 for p in range(13)}
    vol_parity_counts = {p: 0 for p in range(13)}
    death_parity_counts = {p: 0 for p in range(13)}
    invol_parity_counts = {p: 0 for p in range(13)}

    total_replacements = 0
    total_voluntary = 0
    total_death = 0
    total_involuntary = 0
    total_steps = 0
    prod_sum = 0.0          # accumulates production level of the cow occupying the stall
    replacements_per_ep = []

    for ep in range(num_episodes):
        state = env.reset()
        # Burn-in: follow the policy without recording, so the herd reaches its steady state
        for _ in range(burn_in):
            state, _ = env.step(get_action(qf, state))
        total_reward = 0.0
        total_discounted = 0.0
        discount = 1.0
        ep_replacements = 0

        for step in range(max_steps):
            current_parity = state[0]
            total_steps += 1

            action = get_action(qf, state)
            next_state, reward = env.step(action)
            total_reward += reward
            total_discounted += discount * reward
            discount *= gamma

            repl_type = classify_replacement(env.last_event)   # event reported by the environment
            # Herd structure: count the animal occupying the stall this month. After a voluntary
            # replacement or a death (both at the beginning of the month) that is the replacement
            # heifer, counted as parity 0 (springer).
            heifer_month = repl_type in ('voluntary', 'death')
            parity_counts[0 if heifer_month else current_parity] += 1
            prod_sum += next_state[4] if heifer_month else state[4]   # production level of the animal in the stall
            if repl_type is not None:
                replacement_parity_counts[current_parity] += 1
                total_replacements += 1
                ep_replacements += 1

                if repl_type == 'voluntary':
                    vol_parity_counts[current_parity] += 1
                    total_voluntary += 1
                elif repl_type == 'death':
                    death_parity_counts[current_parity] += 1
                    total_death += 1
                elif repl_type == 'involuntary':
                    invol_parity_counts[current_parity] += 1
                    total_involuntary += 1

            if not (next_state[0] in parity_range and
                    next_state[1] in mim_range and
                    next_state[2] in mip_range):
                break

            state = next_state

        episode_rewards.append(total_reward)
        discounted_rewards.append(total_discounted)
        replacements_per_ep.append(ep_replacements)

    parity_fractions = {}
    replacement_fractions = {}
    for p in range(13):
        parity_fractions[p] = parity_counts[p] / total_steps if total_steps > 0 else 0
        replacement_fractions[p] = (replacement_parity_counts[p] / total_replacements
                                    if total_replacements > 0 else 0)

    mean_parity = sum(p * parity_counts[p] for p in range(13)) / total_steps if total_steps > 0 else 0
    mean_production = prod_sum / total_steps if total_steps > 0 else 0   # time-averaged production level
    mean_replacement_parity = (sum(p * replacement_parity_counts[p] for p in range(13)) / total_replacements
                               if total_replacements > 0 else 0)

    replacements_per_15yr = np.mean(replacements_per_ep)
    std_replacements = np.std(replacements_per_ep)

    total_cow_years = total_steps / 12
    annual_culling_rate_total = total_replacements / total_cow_years if total_cow_years > 0 else 0
    annual_culling_rate_voluntary = total_voluntary / total_cow_years if total_cow_years > 0 else 0
    annual_culling_rate_death = total_death / total_cow_years if total_cow_years > 0 else 0
    annual_culling_rate_involuntary = total_involuntary / total_cow_years if total_cow_years > 0 else 0

    parity_annual_rate_total = {}
    parity_annual_rate_voluntary = {}
    parity_annual_rate_death = {}
    parity_annual_rate_involuntary = {}

    for p in range(13):
        cow_years_at_p = parity_counts[p] / 12 if parity_counts[p] > 0 else 0
        if cow_years_at_p > 0:
            parity_annual_rate_total[p] = replacement_parity_counts[p] / cow_years_at_p
            parity_annual_rate_voluntary[p] = vol_parity_counts[p] / cow_years_at_p
            parity_annual_rate_death[p] = death_parity_counts[p] / cow_years_at_p
            parity_annual_rate_involuntary[p] = invol_parity_counts[p] / cow_years_at_p
        else:
            parity_annual_rate_total[p] = 0.0
            parity_annual_rate_voluntary[p] = 0.0
            parity_annual_rate_death[p] = 0.0
            parity_annual_rate_involuntary[p] = 0.0

    overall_results = {
        'num_episodes': num_episodes,
        'mean_reward': float(np.mean(episode_rewards)),
        'std_reward': float(np.std(episode_rewards)),
        'se_reward': float(np.std(episode_rewards) / np.sqrt(num_episodes)),
        'median_reward': float(np.median(episode_rewards)),
        'min_reward': float(np.min(episode_rewards)),
        'max_reward': float(np.max(episode_rewards)),
        'mean_discounted': float(np.mean(discounted_rewards)),
        'std_discounted': float(np.std(discounted_rewards)),
        'se_discounted': float(np.std(discounted_rewards) / np.sqrt(num_episodes)),
        'episode_rewards': episode_rewards,
        'discounted_rewards': discounted_rewards,
    }

    steady_state_results = {
        'parity_counts': parity_counts,
        'parity_fractions': parity_fractions,
        'replacement_parity_counts': replacement_parity_counts,
        'replacement_parity_fractions': replacement_fractions,
        'vol_parity_counts': vol_parity_counts,
        'death_parity_counts': death_parity_counts,
        'invol_parity_counts': invol_parity_counts,
        'mean_parity': float(mean_parity),
        'mean_production': float(mean_production),
        'mean_replacement_parity': float(mean_replacement_parity),
        'replacements_per_episode': float(replacements_per_15yr),
        'std_replacements_per_episode': float(std_replacements),
        'total_replacements': total_replacements,
        'total_voluntary': total_voluntary,
        'total_death': total_death,
        'total_involuntary': total_involuntary,
        'annual_culling_rate_total': float(annual_culling_rate_total),
        'annual_culling_rate_voluntary': float(annual_culling_rate_voluntary),
        'annual_culling_rate_death': float(annual_culling_rate_death),
        'annual_culling_rate_involuntary': float(annual_culling_rate_involuntary),
        'parity_annual_rate_total': parity_annual_rate_total,
        'parity_annual_rate_voluntary': parity_annual_rate_voluntary,
        'parity_annual_rate_death': parity_annual_rate_death,
        'parity_annual_rate_involuntary': parity_annual_rate_involuntary,
    }

    return overall_results, steady_state_results


def evaluate_by_starting_parity(qf, env, num_episodes_per_parity=500,
                                max_steps=180, gamma=0.95, seed=None):
    """
    Evaluate the policy starting from each parity level.
    Identical to local_evaluate.py.
    """
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)

    parity_results = {}

    for p in range(0, 13):
        ep_rewards = []
        disc_rewards = []

        for ep in range(num_episodes_per_parity):
            # 5-state env: append a per-cow production level, drawn the same way
            # env.reset() / evaluate_policy sample it (truncated normal around 1.0).
            prod_level = env.sample_production_level()
            if p == 0:
                state = (0, 0, 9, 0, prod_level)
            else:
                state = (p, 1, 0, 0, prod_level)

            env.state = state
            total_reward = 0.0
            total_discounted = 0.0
            discount = 1.0

            for step in range(max_steps):
                action = get_action(qf, state)
                next_state, reward = env.step(action)
                total_reward += reward
                total_discounted += discount * reward
                discount *= gamma

                if not (next_state[0] in parity_range and
                        next_state[1] in mim_range and
                        next_state[2] in mip_range):
                    break

                state = next_state

            ep_rewards.append(total_reward)
            disc_rewards.append(total_discounted)

        parity_results[p] = {
            'mean_reward': float(np.mean(ep_rewards)),
            'std_reward': float(np.std(ep_rewards)),
            'se_reward': float(np.std(ep_rewards) / np.sqrt(num_episodes_per_parity)),
            'mean_discounted': float(np.mean(disc_rewards)),
            'std_discounted': float(np.std(disc_rewards)),
            'se_discounted': float(np.std(disc_rewards) / np.sqrt(num_episodes_per_parity)),
        }

    return parity_results


def save_evaluation_csv(results, parity_results, csv_path, steady_state=None):
    """Save evaluation CSV. Identical format to local_evaluate.py."""
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)

        writer.writerow(['metric', 'value'])
        writer.writerow(['mean_reward', results['mean_reward']])
        writer.writerow(['std_reward', results['std_reward']])
        writer.writerow(['se_reward', results['se_reward']])
        writer.writerow(['median_reward', results['median_reward']])
        writer.writerow(['min_reward', results['min_reward']])
        writer.writerow(['max_reward', results['max_reward']])
        writer.writerow(['mean_discounted', results['mean_discounted']])
        writer.writerow(['std_discounted', results['std_discounted']])
        writer.writerow(['se_discounted', results['se_discounted']])
        writer.writerow([])

        writer.writerow(['parity', 'mean_reward', 'std_reward', 'se_reward',
                         'mean_discounted', 'std_discounted', 'se_discounted'])
        for p in sorted(parity_results.keys()):
            pr = parity_results[p]
            writer.writerow([p, pr['mean_reward'], pr['std_reward'],
                             pr['se_reward'], pr['mean_discounted'],
                             pr['std_discounted'], pr['se_discounted']])

        if steady_state is not None:
            writer.writerow([])
            writer.writerow(['parity', 'fraction_of_time', 'months_count',
                             'replacement_fraction', 'replacement_count',
                             'voluntary_count', 'death_count', 'involuntary_count'])
            for p in range(13):
                writer.writerow([
                    p,
                    steady_state['parity_fractions'][p],
                    steady_state['parity_counts'][p],
                    steady_state['replacement_parity_fractions'][p],
                    steady_state['replacement_parity_counts'][p],
                    steady_state['vol_parity_counts'][p],
                    steady_state['death_parity_counts'][p],
                    steady_state['invol_parity_counts'][p],
                ])
            writer.writerow([])
            writer.writerow(['steady_state_metric', 'value'])
            writer.writerow(['mean_parity', steady_state['mean_parity']])
            writer.writerow(['mean_replacement_parity', steady_state['mean_replacement_parity']])
            writer.writerow(['replacements_per_15yr', steady_state['replacements_per_episode']])
            writer.writerow(['std_replacements_per_15yr', steady_state['std_replacements_per_episode']])
            writer.writerow(['total_replacements', steady_state['total_replacements']])
            writer.writerow(['total_voluntary', steady_state['total_voluntary']])
            writer.writerow(['total_death', steady_state['total_death']])
            writer.writerow(['total_involuntary', steady_state['total_involuntary']])
            writer.writerow(['annual_culling_rate_total', steady_state['annual_culling_rate_total']])
            writer.writerow(['annual_culling_rate_voluntary', steady_state['annual_culling_rate_voluntary']])
            writer.writerow(['annual_culling_rate_death', steady_state['annual_culling_rate_death']])
            writer.writerow(['annual_culling_rate_involuntary', steady_state['annual_culling_rate_involuntary']])

            writer.writerow([])
            writer.writerow(['parity', 'annual_rate_total', 'annual_rate_voluntary',
                             'annual_rate_death', 'annual_rate_involuntary'])
            for p in range(13):
                writer.writerow([
                    p,
                    steady_state['parity_annual_rate_total'][p],
                    steady_state['parity_annual_rate_voluntary'][p],
                    steady_state['parity_annual_rate_death'][p],
                    steady_state['parity_annual_rate_involuntary'][p],
                ])


def save_evaluation_pkl(results, parity_results, rewards_per_episode,
                        output_path, steady_state=None):
    """Save all evaluation results to a single .pkl file. Same format as local_evaluate.py."""
    eval_data = {
        'overall': results,
        'by_parity': parity_results,
        'training_rewards': rewards_per_episode,
    }
    if steady_state is not None:
        eval_data['steady_state'] = steady_state

    with open(output_path, 'wb') as f:
        pickle.dump(eval_data, f)


def evaluate_single(pkl_path, eval_episodes=1000, parity_episodes=500, eval_seed=99999):
    """
    Run full evaluation on a single transfer Q-table under the UB scenario.
    Mirrors local_evaluate.py evaluate_single() exactly.
    """
    cow_environment2.set_scenario(EVAL_SCENARIO)

    q_table, rewards_per_episode = load_q_table(pkl_path)   # rewards + saved artifact only
    model_path = pkl_path.replace('.pkl', '_model.pth')
    qf = QFunction(model_path)                              # the actual policy (continuous prod_level)
    print(f"  Loaded network {os.path.basename(model_path)}; "
          f"trained for {len(rewards_per_episode)} episodes")

    env = cow_environment2.CowEnv(parity_range, mim_range, mip_range, disease_range)

    print(f"  Running overall evaluation + steady-state ({eval_episodes} episodes)...", end='', flush=True)
    start = time.time()
    results, steady_state = evaluate_policy(qf, env, num_episodes=eval_episodes,
                                            max_steps=180, gamma=0.95, seed=eval_seed, burn_in=120)
    print(f" {time.time()-start:.1f}s")

    print(f"  Running per-parity evaluation ({parity_episodes} ep/parity)...", end='', flush=True)
    start = time.time()
    parity_results = evaluate_by_starting_parity(qf, env,
                                                  num_episodes_per_parity=parity_episodes,
                                                  max_steps=180, gamma=0.95,
                                                  seed=eval_seed + 1)
    print(f" {time.time()-start:.1f}s")

    base = pkl_path.replace('.pkl', '')
    csv_path = f"{base}_eval.csv"
    pkl_out_path = f"{base}_eval.pkl"

    save_evaluation_csv(results, parity_results, csv_path, steady_state)
    save_evaluation_pkl(results, parity_results, rewards_per_episode,
                        pkl_out_path, steady_state)

    print(f"  Saved: {csv_path}")
    print(f"  Saved: {pkl_out_path}")

    return results, parity_results, steady_state


def print_summary(results, parity_results, steady_state):
    """Print a compact summary. Identical to local_evaluate.py."""
    print(f"    Mean Reward:      ${results['mean_reward']:>12,.2f} ± ${results['se_reward']:,.2f}")
    print(f"    Mean Discounted:  ${results['mean_discounted']:>12,.2f} ± ${results['se_discounted']:,.2f}")
    print(f"    Mean Herd Parity: {steady_state['mean_parity']:.2f}")
    print(f"    Mean Repl Parity: {steady_state['mean_replacement_parity']:.2f}")
    print(f"    Replacements/15yr: {steady_state['replacements_per_episode']:.1f}")
    avg_lifespan = (180 / steady_state['replacements_per_episode']
                    if steady_state['replacements_per_episode'] > 0 else float('inf'))
    print(f"    Avg Cow Lifespan: {avg_lifespan:.1f} months ({avg_lifespan/12:.1f} years)")
    print(f"    --- Culling Rates (annual) ---")
    print(f"    Total:       {steady_state['annual_culling_rate_total']*100:.1f}%")
    print(f"    Voluntary:   {steady_state['annual_culling_rate_voluntary']*100:.1f}%")
    print(f"    Death:        {steady_state['annual_culling_rate_death']*100:.1f}%")
    print(f"    Involuntary: {steady_state['annual_culling_rate_involuntary']*100:.1f}%")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate DQN transfer Q-tables under the UB scenario")
    parser.add_argument("--collected_dir", type=str, default=None,
                        help="Directory containing DQN_prod_transfer_2025_to_UB_seed*.pkl files")
    parser.add_argument("--single", type=str, default=None,
                        help="Path to a single .pkl file to evaluate")
    parser.add_argument("--eval_episodes", type=int, default=1000)
    parser.add_argument("--parity_episodes", type=int, default=500)
    parser.add_argument("--eval_seed", type=int, default=99999)
    parser.add_argument("--skip_existing", action="store_true",
                        help="Skip evaluation if _eval.csv and _eval.pkl already exist")
    args = parser.parse_args()

    if args.single:
        print(f"\n{'='*70}")
        print(f"Evaluating: {args.single} (scenario: {EVAL_SCENARIO})")
        print(f"{'='*70}")
        results, parity_results, steady_state = evaluate_single(
            args.single,
            eval_episodes=args.eval_episodes,
            parity_episodes=args.parity_episodes,
            eval_seed=args.eval_seed
        )
        print_summary(results, parity_results, steady_state)

    elif args.collected_dir:
        print(f"\n{'='*70}")
        print(f"BATCH EVALUATION — Transfer Learning (2025 -> UB)")
        print(f"Directory: {args.collected_dir}")
        print(f"Eval scenario: {EVAL_SCENARIO}")
        print(f"Settings: {args.eval_episodes} eval eps (also used for steady-state), "
              f"{args.parity_episodes} parity eps")
        print(f"{'='*70}")

        total_start = time.time()
        completed = 0
        failed = 0

        pattern = os.path.join(args.collected_dir, "DQN_prod_transfer_2025_to_UB_seed*.pkl")
        all_pkls = sorted([p for p in glob.glob(pattern) if '_eval' not in p])

        if not all_pkls:
            print(f"  WARNING: No DQN_prod_transfer_2025_to_UB_seed*.pkl files found in {args.collected_dir}")
            return

        print(f"  Found {len(all_pkls)} Q-table(s): {[os.path.basename(p) for p in all_pkls]}")
        print()

        for pkl_path in all_pkls:
            base = pkl_path.replace('.pkl', '')
            eval_csv = f"{base}_eval.csv"
            eval_pkl = f"{base}_eval.pkl"

            print(f"\n[{completed+1}/{len(all_pkls)}] {os.path.basename(pkl_path)}")

            if args.skip_existing and os.path.exists(eval_csv) and os.path.exists(eval_pkl):
                print(f"  SKIPPING: _eval files already exist (use without --skip_existing to re-evaluate)")
                completed += 1
                continue

            try:
                results, parity_results, steady_state = evaluate_single(
                    pkl_path,
                    eval_episodes=args.eval_episodes,
                    parity_episodes=args.parity_episodes,
                    eval_seed=args.eval_seed
                )
                print_summary(results, parity_results, steady_state)
                completed += 1
            except Exception as e:
                print(f"  ERROR: {e}")
                import traceback
                traceback.print_exc()
                failed += 1

        total_time = time.time() - total_start
        print(f"\n{'='*70}")
        print(f"BATCH EVALUATION COMPLETE")
        print(f"  Completed: {completed}/{len(all_pkls)}")
        print(f"  Failed:    {failed}")
        print(f"  Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
        print(f"{'='*70}")
        print(f"\nNext step: run visualize_transfer.py to generate figures and tables")
        print(f"  python3 visualize_transfer.py --collected_dir {args.collected_dir}")

    else:
        parser.error("Either --collected_dir or --single is required")


if __name__ == "__main__":
    main()
