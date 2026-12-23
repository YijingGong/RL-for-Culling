"""
Visualization and aggregation for DQN transfer learning (2025 -> UB).

Mirrors visualize_scenario.py + aggregate_results.py exactly for a single
scenario.  Produces:

Figures (in outputs_transfer/figures/transfer/):
  transfer_policy_overview.png          -- 6-panel Option D (heatmaps, boundary, line plots)
  transfer_heatmap_parity_mac.png       -- standalone parity x MAC heatmaps
  transfer_heatmap_mip_mac.png          -- standalone MIP x MAC heatmaps
  transfer_line_plots_all.png           -- all 12 parities, healthy vs mastitis
  transfer_pregnancy_value.png          -- new-pregnancy value vs MAC at conception
  transfer_mastitis_cost.png            -- mastitis cost vs MAC
  transfer_training_curve.png           -- full 1M-episode training curve (Phase 1 + 2)

Tables (in outputs_transfer/tables/):
  table_transfer_summary.csv
  table_transfer_culling_rates.csv
  table_transfer_parity_distribution.csv
  table_transfer_replacement_distribution.csv
  table_transfer_per_parity_culling_breakdown.csv
  table_pregnancy_value_transfer.csv
  table_mastitis_cost_transfer.csv

Usage:
    python3 visualize_transfer.py --collected_dir collected_transfer/
"""

import argparse
import csv
import glob
import os
import pickle
import sys
from pathlib import Path
from scipy.ndimage import uniform_filter1d
from scipy import stats

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
# JDS: axes and tick marks black and at least 1 pt thick
plt.rcParams.update({"axes.linewidth": 1.0, "xtick.major.width": 1.0, "ytick.major.width": 1.0,
                     "xtick.minor.width": 1.0, "ytick.minor.width": 1.0})
from matplotlib.ticker import MaxNLocator, MultipleLocator
import numpy as np

import utility

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
FIGURES_ROOT = Path("outputs_transfer") / "figures"
TABLES_ROOT  = Path("outputs_transfer") / "tables"

SCENARIO_CODE = "transfer"
SCENARIO_NAME = "Policy Adaptation from BL to UB"

# State-space ranges (must match training)
parity_range  = range(13)
mac_range     = range(21)
mip_range     = range(10)
disease_range = range(2)

# Track starting MACs for line plots (same as visualize_scenario.py)
TRACK_START_MACS = [4, 7, 10]
PREG_LEGEND_LABELS = {
    4:  "Conceived MAC 3",
    7:  "Conceived MAC 6",
    10: "Conceived MAC 9",
}


# =============================================================================
# I/O helpers
# =============================================================================

def load_pkl(filename):
    """Load a training .pkl file: returns (q_table, rewards, epsilon)."""
    with open(filename, "rb") as f:
        q_table, rewards, epsilon = pickle.load(f)
    return q_table, rewards, epsilon


def project_to_prod_level(q_table, prod_level=1.0):
    """Collapse 5-tuple (parity, mac, mip, disease, prod_level) states to the
    4-tuple keys the extraction code expects, keeping only the given production
    level (1.0 = average producer). 4-tuple tables are returned unchanged."""
    if not q_table:
        return q_table
    sample_key = next(iter(q_table))
    if len(sample_key) == 5:
        projected = {k[:4]: v for k, v in q_table.items() if k[4] == prod_level}
        if not projected:
            raise ValueError(
                f"No states found at production level={prod_level}. "
                f"Available levels: {sorted({k[4] for k in q_table})}")
        return projected
    return q_table


def load_eval_pkl(filename):
    """Load an _eval.pkl file produced by transfer_evaluate.py."""
    with open(filename, "rb") as f:
        data = pickle.load(f)
    return data


def auto_discover_files(collected_dir):
    """Find all DQN_prod_transfer_2025_to_UB_seed*.pkl training files (excluding _eval)."""
    pattern = os.path.join(collected_dir, "DQN_prod_transfer_2025_to_UB_seed*.pkl")
    files = sorted([p for p in glob.glob(pattern) if '_eval' not in p])
    return files


def auto_discover_eval_files(collected_dir):
    """Find all _eval.pkl files in collected_dir."""
    pattern = os.path.join(collected_dir, "DQN_prod_transfer_2025_to_UB_seed*_eval.pkl")
    return sorted(glob.glob(pattern))


# =============================================================================
# Q-table analysis helpers  (identical to visualize_scenario.py)
# =============================================================================

def compute_q_diff_stats(q_tables, state):
    """Mean +/- SE of Q(keep) - Q(replace) across seeds for a given state."""
    diffs = []
    for qt in q_tables:
        if state in qt:
            diffs.append(qt[state]['keep'] - qt[state]['replace'])
    if not diffs:
        return np.nan, np.nan, np.nan
    n    = len(diffs)
    mean = np.mean(diffs)
    se   = np.std(diffs, ddof=1) / np.sqrt(n) if n > 1 else 0.0
    return mean, se, n


def compute_q_keep_stats(q_tables, state):
    """Mean +/- SE of Q(keep) across seeds for a given state."""
    vals = []
    for qt in q_tables:
        if state in qt:
            vals.append(qt[state]['keep'])
    if not vals:
        return np.nan, np.nan, np.nan
    n    = len(vals)
    mean = np.mean(vals)
    se   = np.std(vals, ddof=1) / np.sqrt(n) if n > 1 else 0.0
    return mean, se, n


def extract_heatmap_parity_mac(q_tables, disease_status=0, mip_fixed=0):
    """Parity x MAC heatmap of mean Q(keep) - Q(replace)."""
    parities = list(range(1, 13))
    macs     = list(range(1, 21))
    heatmap  = np.full((len(parities), len(macs)), np.nan)
    for i, p in enumerate(parities):
        for j, m in enumerate(macs):
            state = (p, m, mip_fixed, disease_status)
            if utility.possible_state2(state, parity_range, mac_range,
                                       mip_range, disease_range):
                mean, _, _ = compute_q_diff_stats(q_tables, state)
                heatmap[i, j] = mean
    return heatmap, parities, macs


def extract_heatmap_mip_mac(q_tables, fixed_parity=1, disease_status=0):
    """MIP x MAC heatmap of mean Q(keep) - Q(replace)."""
    mips    = list(range(0, 10))
    macs    = list(range(1, 21))
    heatmap = np.full((len(mips), len(macs)), np.nan)
    for i, mip in enumerate(mips):
        for j, m in enumerate(macs):
            state = (fixed_parity, m, mip, disease_status)
            if utility.possible_state2(state, parity_range, mac_range,
                                       mip_range, disease_range):
                mean, _, _ = compute_q_diff_stats(q_tables, state)
                heatmap[i, j] = mean
    return heatmap, mips, macs


def find_culling_boundary(q_tables, disease=0, mip=0):
    """For each parity, find the first MAC where mean Q(keep) < Q(replace)."""
    boundaries = {}
    for p in range(1, 13):
        boundary = None
        for m in range(1, 21):
            state = (p, m, mip, disease)
            if utility.possible_state2(state, parity_range, mac_range,
                                       mip_range, disease_range):
                mean, _, _ = compute_q_diff_stats(q_tables, state)
                if not np.isnan(mean) and mean < 0:
                    boundary = m
                    break
        boundaries[p] = boundary
    return boundaries


def track_pregnant_cow(q_tables, parity, start_mac, disease):
    """Track a pregnant cow from start_mac (MIP=1) forward."""
    mac_list, mip_list, mean_list, se_list = [], [], [], []
    mac = start_mac
    mip = 1
    while mac <= 20 and mip <= 9:
        state = (parity, mac, mip, disease)
        if not utility.possible_state2(state, parity_range, mac_range,
                                       mip_range, disease_range):
            break
        mean, se, _ = compute_q_diff_stats(q_tables, state)
        if np.isnan(mean):
            break
        mac_list.append(mac)
        mip_list.append(mip)
        mean_list.append(mean)
        se_list.append(se)
        mac += 1
        mip += 1
    return mac_list, mip_list, mean_list, se_list


def track_open_cow(q_tables, parity, disease):
    """Track an open cow (MIP=0) across all valid MACs."""
    mac_list, mean_list, se_list = [], [], []
    for mac in range(1, 21):
        state = (parity, mac, 0, disease)
        if not utility.possible_state2(state, parity_range, mac_range,
                                       mip_range, disease_range):
            continue
        mean, se, _ = compute_q_diff_stats(q_tables, state)
        if np.isnan(mean):
            continue
        mac_list.append(mac)
        mean_list.append(mean)
        se_list.append(se)
    return mac_list, mean_list, se_list


# =============================================================================
# Shared plotting helpers  (identical to visualize_scenario.py)
# =============================================================================

def add_subplot_label(ax, label, fontsize=16, x=-0.08, y=1.05):
    ax.text(x, y, f"({label})", transform=ax.transAxes,
            fontsize=fontsize, fontweight='bold', va='top', ha='left')


def compute_ci(data, confidence=0.95):
    data = np.array(data)
    n    = len(data)
    mean = np.mean(data, axis=0)
    if n > 1:
        sem = stats.sem(data, axis=0)
        ci  = sem * stats.t.ppf((1 + confidence) / 2., n - 1)
    else:
        ci = np.zeros_like(mean)
    return mean, mean - ci, mean + ci


def plot_heatmap(ax, heatmap, parities, macs, title, cmap="RdYlGn",
                 ylabel="Parity", xlabel="Month After Calving (MAC)",
                 cbar_label="Q(Keep) \u2212 Q(Replace)", symmetric=True,
                 fs_scale=1.0, font_size=None, xtick_every=4, title_size=None,
                 title_weight="bold", ytick_every=1):
    """Shared heatmap plotting. fs_scale shrinks/grows all font sizes together;
    font_size, if given, sets every text element to that size (pt)."""
    f_lab = font_size or 10 * fs_scale
    f_tick = font_size or 9 * fs_scale
    f_rng = font_size or max(8, 8.5 * fs_scale)
    if np.any(~np.isnan(heatmap)):
        if symmetric:
            vmax = np.nanmax(np.abs(heatmap))
            vmin = -vmax
        else:
            vmin = np.nanmin(heatmap)
            vmax = np.nanmax(heatmap)
    else:
        vmin, vmax = -1, 1

    im = ax.imshow(heatmap, aspect="auto", cmap=cmap, origin="lower",
                   vmin=vmin, vmax=vmax)
    ax.set_xlabel(xlabel, fontsize=f_lab)
    ax.set_ylabel(ylabel, fontsize=f_lab)
    ax.set_title(title, fontsize=title_size or f_lab, fontweight=title_weight)
    ax.set_xticks(np.arange(len(macs)))
    ax.set_xticklabels([m if m % xtick_every == 0 else "" for m in macs], fontsize=f_tick)
    ax.set_yticks(np.arange(len(parities)))
    ax.set_yticklabels([p if p % ytick_every == 0 else "" for p in parities], fontsize=f_tick)
    cbar = plt.colorbar(im, ax=ax, shrink=0.85, fraction=0.05, pad=0.03)
    cbar.set_label(cbar_label, fontsize=f_tick)
    cbar.ax.tick_params(labelsize=f_tick)
    cbar.locator = MaxNLocator(nbins=7)   # denser colour-bar ticks
    cbar.update_ticks()

    # Add range text box in upper-left corner
    actual_min = np.nanmin(heatmap)
    actual_max = np.nanmax(heatmap)
    range_text = f"Range: [{actual_min:.0f}, {actual_max:.0f}]"
    ax.text(0.02, 0.98, range_text, transform=ax.transAxes,
            fontsize=f_rng, verticalalignment='top', horizontalalignment='left',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='lightyellow',
                     edgecolor='black', alpha=0.7))

    return im


def plot_line_chart_combined(q_tables, parity, title, ax, smooth=False,
                             fs_scale=1.0, ylabel="Q(Keep) − Q(Replace)",
                             legend=True, lw=2, ms=3.5, grid=True, xtick_step=2,
                             font_size=None, title_size=None, title_weight="bold"):
    """Line plot with healthy (solid) and mastitis (dashed) overlaid.

    fs_scale shrinks/grows all font sizes together; ylabel overrides the y-axis label.
    """
    track_colors = ["#1f77b4", "#e377c2", "#f28e2b"]
    open_color = "black"     # JDS: avoid gray lines

    disease_styles = {
        0: ("-",  "o", "full",  1.0),
        1: ("--", "o", "none",  0.70),
    }

    for disease in [0, 1]:
        ls, marker, fillstyle, alpha = disease_styles[disease]
        health_label = ", no CM" if disease == 0 else ", CM"

        # Pregnant cow tracks
        for i, start_mac in enumerate(TRACK_START_MACS):
            mac_list, mip_list, mean_list, se_list = track_pregnant_cow(
                q_tables, parity, start_mac, disease)
            if len(mac_list) == 0:
                continue

            color = track_colors[i % len(track_colors)]
            means = np.array(mean_list)
            ses = np.array(se_list)

            if smooth and len(means) > 3:
                smoothed = uniform_filter1d(means, size=3, mode="nearest")
            else:
                smoothed = means

            conceived_mac = start_mac - 1
            label = PREG_LEGEND_LABELS.get(start_mac, f"Conceived MAC {conceived_mac}")
            label += health_label

            ax.plot(mac_list, smoothed, linestyle=ls, marker=marker,
                    fillstyle=fillstyle, linewidth=lw, markersize=ms,
                    color=color, alpha=alpha, label=label)
            ax.fill_between(mac_list, smoothed - ses, smoothed + ses,
                           alpha=0.08 if disease == 1 else 0.12, color=color)

        # Open cow track
        mac_list, mean_list, se_list = track_open_cow(q_tables, parity, disease)
        if len(mac_list) > 0:
            means = np.array(mean_list)
            ses = np.array(se_list)

            if smooth and len(means) > 3:
                smoothed = uniform_filter1d(means, size=3, mode="nearest")
            else:
                smoothed = means

            label = "Open" + health_label
            ax.plot(mac_list, smoothed, linestyle=ls, marker='s',
                    fillstyle=fillstyle, linewidth=lw, markersize=ms,
                    color=open_color, alpha=1.0, label=label)
            ax.fill_between(mac_list, smoothed - ses, smoothed + ses,
                           alpha=0.06 if disease == 1 else 0.08, color=open_color)

    ax.axhline(y=0, color="black", linestyle=":", linewidth=min(1.0, lw))
    f_lab = font_size or 10 * fs_scale
    f_tick = font_size or 9 * fs_scale
    ax.set_xlabel("Month After Calving (MAC)", fontsize=f_lab)
    ax.set_xticks(range(0, 21, xtick_step))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=10, steps=[1, 2, 2.5, 5, 10]))
    ax.set_xlim(0.5, 20.5)
    ax.set_ylabel(ylabel, fontsize=f_lab)
    ax.set_title(title, fontsize=title_size or f_lab, fontweight=title_weight)
    ax.tick_params(labelsize=f_tick)
    if legend:
        ax.legend(fontsize=6.5 * fs_scale, loc="best", ncol=2, columnspacing=0.8,
                  handlelength=2.5, handletextpad=0.4)
    if grid:
        ax.grid(True, alpha=0.3)
    # ax.text(0.98, 0.02,
    #         "Solid = Healthy | Dashed = Mastitis\nAbove 0: Keep | Below 0: Cull",
    #         transform=ax.transAxes, fontsize=7,
    #         verticalalignment="bottom", horizontalalignment="right",
    #         bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.4))


# =============================================================================
# Main figure: Option D (6-panel)
# =============================================================================

def plot_option_d(q_tables, output_dir, scenario_code=SCENARIO_CODE):
    """Option D: 6-panel Policy + Value Overview."""
    n_seeds = len(q_tables)

    # Drawn at JDS full-page width (19 cm = 7.48 in), with the original 2 x 3 layout
    # and proportions; all text >= 8 pt as the JDS guideline asks.
    FONT = 8           # axis labels, ticks, legends, pt
    TITLE_FS = 8       # panel titles (bold), pt
    PANEL_FS = 9       # (a)-(f) corner labels, bold
    CBAR_LABEL = ""
    LW, MS = 1.0, 2.2  # line width (JDS: >= 1 pt) and marker size

    # Constrained layout packs the panels as close as their labels allow;
    # W_PAD / H_PAD (inches) are the only white space left between panels.
    W_PAD, H_PAD = 0.02, 0.04
    # 7.3 in canvas + savefig's 0.1 in margins = 19 cm saved width
    fig = plt.figure(figsize=(7.3, 4.4), layout="constrained")
    fig.get_layout_engine().set(w_pad=W_PAD, h_pad=H_PAD, wspace=0.0, hspace=0.0)
    gs_rows = fig.add_gridspec(2, 1)
    top = gs_rows[0].subgridspec(1, 3, width_ratios=[1.1, 1.1, 1.0])
    bottom = gs_rows[1].subgridspec(1, 3)

    # (a) Replacement Heatmap: Healthy
    ax_a = fig.add_subplot(top[0])
    heatmap_h, parities, macs = extract_heatmap_parity_mac(q_tables, disease_status=0)
    plot_heatmap(ax_a, heatmap_h, parities, macs, "Open, no CM",
                 cbar_label=CBAR_LABEL, font_size=FONT, xtick_every=4, title_size=TITLE_FS,
                 ytick_every=2)

    # (b) Replacement Heatmap: Mastitis
    ax_b = fig.add_subplot(top[1])
    heatmap_d, parities, macs = extract_heatmap_parity_mac(q_tables, disease_status=1)
    plot_heatmap(ax_b, heatmap_d, parities, macs, "Open, CM",
                 cbar_label=CBAR_LABEL, font_size=FONT, xtick_every=4, title_size=TITLE_FS,
                 ytick_every=2)

    # (c) Replacement Boundary Line Plot
    ax_c = fig.add_subplot(top[2])

    bound_healthy_open = find_culling_boundary(q_tables, disease=0)
    bound_mastitis_open = find_culling_boundary(q_tables, disease=1)

    parities_plot = list(range(1, 13))

    def get_bv(boundaries, plist):
        vals, valid_p = [], []
        for p in plist:
            if boundaries.get(p) is not None:
                vals.append(boundaries[p])
                valid_p.append(p)
        return valid_p, vals

    styles = [
        (bound_healthy_open, '#2ca02c', '-o', 'No CM, open'),
        (bound_mastitis_open, '#d62728', '-s', 'CM, open'),
    ]
    for bounds, color, style, label in styles:
        p_vals, b_vals = get_bv(bounds, parities_plot)
        if p_vals:
            ax_c.plot(p_vals, b_vals, style, color=color, linewidth=LW,
                      markersize=MS + 0.5, label=label)

    ax_c.set_xlabel("Parity", fontsize=FONT)
    ax_c.set_ylabel("Month After Calving", fontsize=FONT)
    ax_c.set_title("Replacement Boundary", fontsize=TITLE_FS, fontweight="bold")
    ax_c.set_xticks(parities_plot)
    ax_c.set_xticklabels([str(p) if p % 2 else "" for p in parities_plot])
    ax_c.tick_params(labelsize=FONT)
    ax_c.set_ylim(0, ax_c.get_ylim()[1] * 1.4)    # headroom so the legend sits above the lines
    ax_c.set_yticks(range(0, int(ax_c.get_ylim()[1]) + 1, 2))
    ax_c.legend(fontsize=FONT, loc="upper right", handlelength=1.6)

    # (d)(e)(f) Line plots: Parity 1, 3, 5
    bottom_axes = []
    for col, (parity, title) in enumerate([(1, "Parity 1"), (3, "Parity 3"), (5, "Parity 5")]):
        ax = fig.add_subplot(bottom[col])
        plot_line_chart_combined(q_tables, parity, title, ax, smooth=False,
                                 ylabel="Cow value ($)", legend=False, lw=LW, ms=MS,
                                 grid=False, xtick_step=4, font_size=FONT,
                                 title_size=TITLE_FS)
        bottom_axes.append(ax)

    # (d)-(f) share one y range, so cow values compare directly across parities;
    # ticks every $500.
    lo = min(a.get_ylim()[0] for a in bottom_axes)
    hi = max(a.get_ylim()[1] for a in bottom_axes)
    step = 500
    lo, hi = step * np.floor(lo / step), step * np.ceil(hi / step)
    for a in bottom_axes:
        a.set_ylim(lo, hi)
        a.yaxis.set_major_locator(MultipleLocator(step))

    # Run the layout once, then freeze it and put each panel letter at the
    # top-left corner of its panel's labels, level with the panel title.
    fig.canvas.draw()
    fig.set_layout_engine("none")
    renderer = fig.canvas.get_renderer()
    to_fig = fig.transFigure.inverted()
    for ax_p, letter in zip([ax_a, ax_b, ax_c] + bottom_axes, "abcdef"):
        bb = ax_p.get_tightbbox(renderer)
        x0, y1 = to_fig.transform((bb.x0, bb.y1))
        fig.text(x0, y1, f"({letter})", fontsize=PANEL_FS, fontweight="bold",
                 va="top", ha="left")

    # One shared legend for (d)-(f) below the figure, so it does not cover the lines
    handles, labels = ax.get_legend_handles_labels()
    order = [0, 4, 1, 5, 2, 6, 3, 7]   # columns pair each no-CM entry with its CM entry
    order = [i for i in order if i < len(handles)]
    fig.legend([handles[i] for i in order], [labels[i] for i in order],
               loc="upper center", bbox_to_anchor=(0.5, 0.0),
               ncol=4, fontsize=FONT, frameon=False, columnspacing=1.5,
               handlelength=2.5)

    path = output_dir / f"{scenario_code}_policy_overview.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")
    return path


# =============================================================================
# Supplementary figures
# =============================================================================

def plot_standalone_heatmaps(q_tables, output_dir):
    """Standalone parity x MAC and MIP x MAC heatmaps."""
    n_seeds = len(q_tables)

    fig1, axes1 = plt.subplots(1, 2, figsize=(18, 7))
    for ax_idx, (disease, disease_label) in enumerate([(0, "Healthy"), (1, "Mastitis")]):
        heatmap, parities, macs = extract_heatmap_parity_mac(q_tables, disease_status=disease)
        plot_heatmap(axes1[ax_idx], heatmap, parities, macs, f"Open Cows, {disease_label}")
        add_subplot_label(axes1[ax_idx], chr(ord('a') + ax_idx))
    fig1.suptitle(f"{SCENARIO_NAME} -- Replacement Decision Heatmaps\n"
                  f"(Mean across {n_seeds} seeds)",
                  fontsize=14, fontweight="bold", y=1.02)
    fig1.tight_layout()
    path1 = output_dir / f"{SCENARIO_CODE}_heatmap_parity_mac.png"
    fig1.savefig(path1, dpi=300, bbox_inches="tight")
    plt.close(fig1)
    print(f"  Saved: {path1}")

    selected_parities = [1, 3, 5, 8]
    fig2, axes2 = plt.subplots(1, len(selected_parities),
                                figsize=(5 * len(selected_parities), 5))
    for ax_idx, par in enumerate(selected_parities):
        heatmap_mip, mips, macs_mip = extract_heatmap_mip_mac(q_tables, fixed_parity=par)
        plot_heatmap(axes2[ax_idx], heatmap_mip, mips, macs_mip,
                     f"Parity {par}, Healthy",
                     ylabel="Month In Pregnancy (MIP)")
        add_subplot_label(axes2[ax_idx], chr(ord('a') + ax_idx))
    fig2.suptitle(f"{SCENARIO_NAME} -- Pregnancy Effect on Replacement Decisions\n"
                  f"(Mean across {n_seeds} seeds)",
                  fontsize=14, fontweight="bold", y=1.02)
    fig2.tight_layout()
    path2 = output_dir / f"{SCENARIO_CODE}_heatmap_mip_mac.png"
    fig2.savefig(path2, dpi=300, bbox_inches="tight")
    plt.close(fig2)
    print(f"  Saved: {path2}")


def plot_standalone_line_plots(q_tables, output_dir):
    """All 12 parities, healthy vs mastitis."""
    n_seeds = len(q_tables)
    fig, axes = plt.subplots(4, 3, figsize=(18, 20))
    for idx, parity in enumerate(range(1, 13)):
        plot_line_chart_combined(q_tables, parity, f"Parity {parity}",
                                 axes.flatten()[idx], smooth=False)
    fig.suptitle(f"{SCENARIO_NAME} -- Replacement Decision: Healthy vs Mastitis\n"
                 f"(Mean +/- SE across {n_seeds} seeds)",
                 fontsize=16, fontweight="bold", y=1.01)
    fig.tight_layout()
    path = output_dir / f"{SCENARIO_CODE}_line_plots_all.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# =============================================================================
# Pregnancy value and mastitis cost figures
# =============================================================================

_PREG_FIG_PARITIES = [
    (1, 'o', '#1f77b4', 'Parity 1'),
    (2, 's', '#2ca02c', 'Parity 2'),
    (3, '^', '#d62728', 'Parity 3'),
    (4, 'D', '#9467bd', 'Parity 4'),
    (5, 'v', '#8c564b', 'Parity 5'),
]

_MAST_FIG_PARITIES = [
    (1,  'o', '#1f77b4', 'Parity 1'),
    (3,  's', '#2ca02c', 'Parity 3'),
    (5,  '^', '#d62728', 'Parity 5'),
    (8,  'D', '#9467bd', 'Parity 8'),
    (10, 'v', '#8c564b', 'Parity 10'),
    (12, 'P', '#7f7f7f', 'Parity 12'),
]


def compute_pregnancy_value_by_mac(q_tables, parity):
    conceived_macs, means, ses = [], [], []
    for conceived_mac in range(3, 11):
        mac = conceived_mac + 1
        diffs = []
        for disease in range(0, 2):
            state_preg = (parity, mac, 1, disease)
            state_open = (parity, mac, 0, disease)
            if (not utility.possible_state2(state_preg, parity_range, mac_range,
                                            mip_range, disease_range) or
                    not utility.possible_state2(state_open, parity_range, mac_range,
                                                mip_range, disease_range)):
                continue
            mean_p, _, _ = compute_q_keep_stats(q_tables, state_preg)
            mean_o, _, _ = compute_q_keep_stats(q_tables, state_open)
            if np.isnan(mean_p) or np.isnan(mean_o):
                continue
            diffs.append(mean_p - mean_o)
        if not diffs:
            continue
        conceived_macs.append(conceived_mac)
        means.append(np.mean(diffs))
        ses.append(np.std(diffs) / np.sqrt(len(diffs)) if len(diffs) > 1 else 0)
    return np.array(conceived_macs), np.array(means), np.array(ses)


def compute_mastitis_cost_by_mac(q_tables, parity):
    macs_out, means, ses = [], [], []
    for mac in range(1, 21):
        diffs = []
        for mip in range(0, 10):
            state_h = (parity, mac, mip, 0)
            state_d = (parity, mac, mip, 1)
            if (not utility.possible_state2(state_h, parity_range, mac_range,
                                            mip_range, disease_range) or
                    not utility.possible_state2(state_d, parity_range, mac_range,
                                                mip_range, disease_range)):
                continue
            mean_h, _, _ = compute_q_keep_stats(q_tables, state_h)
            mean_d, _, _ = compute_q_keep_stats(q_tables, state_d)
            if np.isnan(mean_h) or np.isnan(mean_d):
                continue
            diffs.append(mean_h - mean_d)
        if not diffs:
            continue
        macs_out.append(mac)
        means.append(np.mean(diffs))
        ses.append(np.std(diffs) / np.sqrt(len(diffs)) if len(diffs) > 1 else 0)
    return np.array(macs_out), np.array(means), np.array(ses)


def plot_pregnancy_value_figure(q_tables, output_dir):
    fig, ax = plt.subplots(figsize=(9, 6))
    for parity, marker, color, label in _PREG_FIG_PARITIES:
        conceived_macs, means, ses = compute_pregnancy_value_by_mac(q_tables, parity)
        if not len(conceived_macs):
            continue
        ax.plot(conceived_macs, means, marker=marker, color=color,
                linewidth=2, markersize=7, label=label)
        ax.fill_between(conceived_macs, means - ses, means + ses,
                        color=color, alpha=0.12)
    ax.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.6)
    ax.set_xlabel('Month After Calving at Conception (MAC)', fontsize=12)
    ax.set_ylabel('Value of New Pregnancy ($)', fontsize=12)
    ax.set_title(f'Value of a New Pregnancy by Conception Timing\n'
                 f'{SCENARIO_NAME} (Mean +/- SE across seeds)',
                 fontsize=13, fontweight='bold')
    ax.set_xticks(range(3, 11))
    ax.legend(fontsize=10, loc='upper right', framealpha=0.8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = output_dir / f'{SCENARIO_CODE}_pregnancy_value.png'
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved: {path}')


def plot_mastitis_cost_figure(q_tables, output_dir):
    fig, ax = plt.subplots(figsize=(9, 6))
    for parity, marker, color, label in _MAST_FIG_PARITIES:
        macs, means, ses = compute_mastitis_cost_by_mac(q_tables, parity)
        if not len(macs):
            continue
        ax.plot(macs, means, marker=marker, color=color,
                linewidth=2, markersize=7, label=label)
        ax.fill_between(macs, means - ses, means + ses,
                        color=color, alpha=0.12)
    ax.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.6)
    ax.set_xlabel('Month After Calving (MAC)', fontsize=12)
    ax.set_ylabel('Cost of Clinical Mastitis ($)', fontsize=12)
    ax.set_title(f'Cost of Clinical Mastitis by Lactation Stage\n'
                 f'{SCENARIO_NAME} (Mean +/- SE across seeds)',
                 fontsize=13, fontweight='bold')
    ax.set_xticks(range(1, 21, 2))
    ax.legend(fontsize=10, loc='upper right', framealpha=0.8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = output_dir / f'{SCENARIO_CODE}_mastitis_cost.png'
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved: {path}')


# =============================================================================
# Training curve  (Phase 1 + Phase 2 boundary marked)
# =============================================================================

def plot_training_curve(all_rewards, output_dir, shock_episode=500000,
                        half_window=5000, ma_window=100):
    """Figure 6: cumulative reward per episode in the 5,000 episodes either side of
    the shock (BL to UB at episode 500,000), as the mean across seeds of a trailing
    100-episode moving average, with its 95% CI. A trailing average uses only past
    episodes, so the curve does not start to fall before the shock."""
    lo_ep, hi_ep = shock_episode - half_window, shock_episode + half_window
    ma_list = []
    for rewards in all_rewards:
        arr = np.asarray(rewards, dtype=float)
        if len(arr) < hi_ep:
            continue
        seg = arr[lo_ep - ma_window + 1:hi_ep]
        csum = np.concatenate([[0.0], np.cumsum(seg)])
        ma_list.append((csum[ma_window:] - csum[:-ma_window]) / ma_window)

    if not ma_list:
        print(f"  WARNING: Fewer than {hi_ep:,} episodes of reward data; "
              "training curve not plotted.")
        return

    aligned = np.array(ma_list)                  # seeds x episodes lo_ep .. hi_ep-1
    mean, lo, hi = compute_ci(aligned, confidence=0.95)
    episodes = np.arange(lo_ep, hi_ep)

    FS = 8
    fig, ax = plt.subplots(figsize=(7.3, 2.8))
    ax.axvspan(lo_ep, shock_episode, alpha=0.08, color='#2ca02c', lw=0, label='Phase 1 (BL)')
    ax.axvspan(shock_episode, hi_ep, alpha=0.08, color='#e377c2', lw=0, label='Phase 2 (UB)')
    ax.axvline(x=shock_episode, color='black', linestyle='--', linewidth=1.0, alpha=0.7)
    color = "#5B8DB8"
    ax.fill_between(episodes, lo, hi, color=color, alpha=0.3, lw=0, zorder=1)
    ax.plot(episodes, mean, linewidth=1.0, color=color, zorder=2,
            label=f"Mean \u00b1 95% CI ({len(ma_list)} seeds)")

    ax.set_xlim(lo_ep, hi_ep)
    ax.margins(y=0.08)
    ticks = np.arange(lo_ep, hi_ep + 1, 1000)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t // 1000}k" for t in ticks], fontsize=FS)
    ax.tick_params(axis='y', labelsize=FS)
    ax.set_xlabel("Training Episode", fontsize=FS)
    ax.set_ylabel("Cumulative Reward per Episode ($)", fontsize=FS)
    ax.legend(fontsize=FS, loc="center right", framealpha=0.9)

    path = output_dir / f"{SCENARIO_CODE}_training_curve.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# =============================================================================
# Tables  (mirrors aggregate_results.py + visualize_scenario.py)
# =============================================================================

def compute_pregnancy_value_table(q_tables):
    table = {}
    for parity in range(1, 13):
        table[parity] = {}
        for conceived_mac in range(3, 11):
            mac = conceived_mac + 1
            diffs = []
            for disease in range(0, 2):
                state_preg = (parity, mac, 1, disease)
                state_open = (parity, mac, 0, disease)
                if (not utility.possible_state2(state_preg, parity_range, mac_range,
                                                mip_range, disease_range) or
                        not utility.possible_state2(state_open, parity_range, mac_range,
                                                    mip_range, disease_range)):
                    continue
                mean_p, _, _ = compute_q_keep_stats(q_tables, state_preg)
                mean_o, _, _ = compute_q_keep_stats(q_tables, state_open)
                if np.isnan(mean_p) or np.isnan(mean_o):
                    continue
                diffs.append(mean_p - mean_o)
            if diffs:
                table[parity][conceived_mac] = (np.mean(diffs),
                                                 np.std(diffs) / np.sqrt(len(diffs)))
            else:
                table[parity][conceived_mac] = (np.nan, 0)
    return table


def compute_mastitis_cost_table(q_tables):
    table = {}
    stages = {
        'Early (0-100 DIM)':    range(1, 5),
        'Mid (100-200 DIM)':    range(5, 8),
        'Late (200-305 DIM)':   range(8, 11),
        'Extended (>=305 DIM)': range(11, 21),
    }
    for parity in range(1, 13):
        table[parity] = {}
        for stage_label, mac_range_stage in stages.items():
            diffs = []
            for mac in mac_range_stage:
                for mip in range(0, 10):
                    state_h = (parity, mac, mip, 0)
                    state_d = (parity, mac, mip, 1)
                    if (not utility.possible_state2(state_h, parity_range, mac_range,
                                                    mip_range, disease_range) or
                            not utility.possible_state2(state_d, parity_range, mac_range,
                                                        mip_range, disease_range)):
                        continue
                    mean_h, _, _ = compute_q_diff_stats(q_tables, state_h)
                    mean_d, _, _ = compute_q_diff_stats(q_tables, state_d)
                    if not np.isnan(mean_h) and not np.isnan(mean_d):
                        diffs.append(mean_h - mean_d)
            if diffs:
                table[parity][stage_label] = (np.mean(diffs),
                                               np.std(diffs) / np.sqrt(len(diffs)))
            else:
                table[parity][stage_label] = (np.nan, 0)
    return table


def aggregate_eval_results(eval_data_list):
    """Aggregate _eval.pkl data across seeds."""
    all_rewards    = [ed['overall']['mean_reward']     for ed in eval_data_list]
    all_discounted = [ed['overall']['mean_discounted'] for ed in eval_data_list]
    n = len(all_rewards)

    overall = {
        'n_seeds':               n,
        'mean_reward':           float(np.mean(all_rewards)),
        'std_across_seeds':      float(np.std(all_rewards, ddof=1)) if n > 1 else 0.0,
        'se_across_seeds':       float(np.std(all_rewards, ddof=1) / np.sqrt(n)) if n > 1 else 0.0,
        'mean_discounted':       float(np.mean(all_discounted)),
        'std_disc_across_seeds': float(np.std(all_discounted, ddof=1)) if n > 1 else 0.0,
        'se_disc_across_seeds':  float(np.std(all_discounted, ddof=1) / np.sqrt(n)) if n > 1 else 0.0,
        'per_seed_rewards':      all_rewards,
    }

    parity_agg = {}
    for p in range(0, 13):
        rewards_p    = [ed['by_parity'][p]['mean_reward']     for ed in eval_data_list if p in ed['by_parity']]
        discounted_p = [ed['by_parity'][p]['mean_discounted'] for ed in eval_data_list if p in ed['by_parity']]
        if rewards_p:
            np_ = len(rewards_p)
            parity_agg[p] = {
                'mean_reward':             float(np.mean(rewards_p)),
                'std_reward_across_seeds': float(np.std(rewards_p, ddof=1)) if np_ > 1 else 0.0,
                'se_reward_across_seeds':  float(np.std(rewards_p, ddof=1) / np.sqrt(np_)) if np_ > 1 else 0.0,
                'mean_discounted':         float(np.mean(discounted_p)),
                'std_disc_across_seeds':   float(np.std(discounted_p, ddof=1)) if np_ > 1 else 0.0,
                'se_disc_across_seeds':    float(np.std(discounted_p, ddof=1) / np.sqrt(np_)) if np_ > 1 else 0.0,
            }

    steady_agg      = {}
    steady_meta     = {}
    parity_culling_agg = {}

    all_ss = [ed.get('steady_state') for ed in eval_data_list if ed.get('steady_state')]
    if all_ss:
        for p in range(13):
            fracs      = [ss['parity_fractions'][p]             for ss in all_ss if p in ss.get('parity_fractions', {})]
            repl_fracs = [ss['replacement_parity_fractions'][p] for ss in all_ss if p in ss.get('replacement_parity_fractions', {})]
            if fracs:
                ns = len(fracs)
                steady_agg[p] = {
                    'mean_fraction':      float(np.mean(fracs)),
                    'se_fraction':        float(np.std(fracs, ddof=1) / np.sqrt(ns)) if ns > 1 else 0.0,
                    'mean_repl_fraction': float(np.mean(repl_fracs)) if repl_fracs else 0.0,
                    'se_repl_fraction':   float(np.std(repl_fracs, ddof=1) / np.sqrt(ns)) if (ns > 1 and repl_fracs) else 0.0,
                }

        for key in ['mean_parity', 'mean_replacement_parity',
                    'replacements_per_episode', 'std_replacements_per_episode',
                    'annual_culling_rate_total', 'annual_culling_rate_voluntary',
                    'annual_culling_rate_death', 'annual_culling_rate_involuntary']:
            vals = [ss[key] for ss in all_ss if key in ss]
            if vals:
                nv = len(vals)
                steady_meta[key] = {
                    'mean': float(np.mean(vals)),
                    'se':   float(np.std(vals, ddof=1) / np.sqrt(nv)) if nv > 1 else 0.0,
                }

        # Rename for table compatibility
        if 'replacements_per_episode' in steady_meta:
            steady_meta['replacements_per_15yr'] = steady_meta.pop('replacements_per_episode')

        for p in range(13):
            parity_culling_agg[p] = {}
            for key in ['parity_annual_rate_total', 'parity_annual_rate_voluntary',
                        'parity_annual_rate_death', 'parity_annual_rate_involuntary']:
                vals = [ss[key][p] for ss in all_ss if key in ss and p in ss[key]]
                if vals:
                    nv = len(vals)
                    short_key = key.replace('parity_', '')
                    parity_culling_agg[p][short_key] = {
                        'mean': float(np.mean(vals)),
                        'se':   float(np.std(vals, ddof=1) / np.sqrt(nv)) if nv > 1 else 0.0,
                    }

    return overall, parity_agg, steady_agg, steady_meta, parity_culling_agg


def save_tables(overall, parity_agg, steady_agg, steady_meta, parity_culling_agg,
                preg_table, mast_table, tables_dir):
    """Save all tables."""
    tables_dir.mkdir(parents=True, exist_ok=True)

    # Summary
    path1 = tables_dir / "table_transfer_summary.csv"
    with open(path1, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Scenario', 'Annual $/stall', 'SE',
                         'Mean Herd Parity', 'Mean Repl. Parity',
                         'Repl/15yr', 'Avg Life (yr)',
                         'Culling Rate Total (%)', 'Culling Rate Voluntary (%)',
                         'Culling Rate Death (%)', 'Culling Rate Involuntary (%)'])
        annual    = overall['mean_reward'] / 15
        annual_se = overall['se_across_seeds'] / 15
        mp   = f"{steady_meta['mean_parity']['mean']:.2f}"              if 'mean_parity' in steady_meta else ''
        mr   = f"{steady_meta['mean_replacement_parity']['mean']:.2f}"  if 'mean_replacement_parity' in steady_meta else ''
        r15  = f"{steady_meta['replacements_per_15yr']['mean']:.1f}"    if 'replacements_per_15yr' in steady_meta else ''
        life = (f"{180 / steady_meta['replacements_per_15yr']['mean'] / 12:.1f}"
                if 'replacements_per_15yr' in steady_meta and steady_meta['replacements_per_15yr']['mean'] > 0 else '')
        def gr(k): return f"{steady_meta[k]['mean']*100:.1f}" if k in steady_meta else ''
        writer.writerow([SCENARIO_NAME, f"{annual:.0f}", f"{annual_se:.0f}",
                         mp, mr, r15, life,
                         gr('annual_culling_rate_total'), gr('annual_culling_rate_voluntary'),
                         gr('annual_culling_rate_death'), gr('annual_culling_rate_involuntary')])
    print(f"  Table saved: {path1}")

    # Culling rates
    path2 = tables_dir / "table_transfer_culling_rates.csv"
    with open(path2, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['--- Overall Annual Culling Rates (%) ---'])
        writer.writerow(['Category', SCENARIO_NAME])
        for key, label in [
            ('annual_culling_rate_total',       'Total'),
            ('annual_culling_rate_voluntary',   'Voluntary'),
            ('annual_culling_rate_death',       'Death'),
            ('annual_culling_rate_involuntary', 'Involuntary'),
        ]:
            val = f"{steady_meta[key]['mean']*100:.1f}" if key in steady_meta else ''
            writer.writerow([label, val])
        writer.writerow([])
        writer.writerow(['--- Per-Parity Annual Culling Rate: Total (%) ---'])
        writer.writerow(['Parity', SCENARIO_NAME])
        for p in range(0, 13):
            label = 'Springer' if p == 0 else str(p)
            val = ''
            if p in parity_culling_agg and 'annual_rate_total' in parity_culling_agg[p]:
                val = f"{parity_culling_agg[p]['annual_rate_total']['mean']*100:.1f}"
            writer.writerow([label, val])
    print(f"  Table saved: {path2}")

    # Parity distribution
    path3 = tables_dir / "table_transfer_parity_distribution.csv"
    with open(path3, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Parity', SCENARIO_NAME])
        for p in range(0, 13):
            label = 'Springer' if p == 0 else str(p)
            val = f"{steady_agg[p]['mean_fraction']*100:.1f}" if p in steady_agg else ''
            writer.writerow([label, val])
    print(f"  Table saved: {path3}")

    # Replacement distribution
    path4 = tables_dir / "table_transfer_replacement_distribution.csv"
    with open(path4, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Parity', SCENARIO_NAME])
        for p in range(0, 13):
            label = 'Springer' if p == 0 else str(p)
            val = f"{steady_agg[p]['mean_repl_fraction']*100:.1f}" if p in steady_agg else ''
            writer.writerow([label, val])
    print(f"  Table saved: {path4}")

    # Per-parity culling breakdown
    path5 = tables_dir / "table_transfer_per_parity_culling_breakdown.csv"
    with open(path5, 'w', newline='') as f:
        writer = csv.writer(f)
        for rate_key, rate_label in [
            ('annual_rate_voluntary',   'Voluntary'),
            ('annual_rate_death',       'Death'),
            ('annual_rate_involuntary', 'Involuntary'),
        ]:
            writer.writerow([f'--- Per-Parity Annual Culling Rate: {rate_label} (%) ---'])
            writer.writerow(['Parity', SCENARIO_NAME])
            for p in range(0, 13):
                label = 'Springer' if p == 0 else str(p)
                val = ''
                if p in parity_culling_agg and rate_key in parity_culling_agg[p]:
                    val = f"{parity_culling_agg[p][rate_key]['mean']*100:.1f}"
                writer.writerow([label, val])
            writer.writerow([])
    print(f"  Table saved: {path5}")

    # Pregnancy value
    path6 = tables_dir / "table_pregnancy_value_transfer.csv"
    with open(path6, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Parity', 'Conceived MAC 3 ($)', 'SE',
                         'Conceived MAC 6 ($)', 'SE', 'Conceived MAC 9 ($)', 'SE'])
        all_vals = []
        for parity in range(1, 13):
            row = [str(parity)]
            for conceived_mac in [3, 6, 9]:
                mean, se = preg_table[parity].get(conceived_mac, (np.nan, 0))
                if not np.isnan(mean):
                    row.extend([f"{mean:.0f}", f"{se:.0f}"])
                    all_vals.append(mean)
                else:
                    row.extend(['', ''])
            writer.writerow(row)
        row_avg = ['Average']
        for conceived_mac in [3, 6, 9]:
            vals = [preg_table[p][conceived_mac][0] for p in range(1, 13)
                    if not np.isnan(preg_table[p].get(conceived_mac, (np.nan,))[0])]
            row_avg.extend([f"{np.mean(vals):.0f}", ''] if vals else ['', ''])
        writer.writerow(row_avg)
    print(f"  Table saved: {path6}")

    # Mastitis cost
    stages = ['Early (0-100 DIM)', 'Mid (100-200 DIM)',
              'Late (200-305 DIM)', 'Extended (>=305 DIM)']
    path7 = tables_dir / "table_mastitis_cost_transfer.csv"
    with open(path7, 'w', newline='') as f:
        writer = csv.writer(f)
        header = ['Parity']
        for s in stages:
            header.extend([f'{s} ($)', 'SE'])
        writer.writerow(header)
        all_costs = []
        for parity in range(1, 13):
            row = [str(parity)]
            for stage in stages:
                mean, se = mast_table[parity].get(stage, (np.nan, 0))
                if not np.isnan(mean):
                    row.extend([f"{mean:.0f}", f"{se:.0f}"])
                    all_costs.append(mean)
                else:
                    row.extend(['', ''])
            writer.writerow(row)
        row_avg = ['Average']
        for stage in stages:
            vals = [mast_table[p][stage][0] for p in range(1, 13)
                    if not np.isnan(mast_table[p].get(stage, (np.nan,))[0])]
            row_avg.extend([f"{np.mean(vals):.0f}", ''] if vals else ['', ''])
        writer.writerow(row_avg)
    print(f"  Table saved: {path7}")


def print_terminal_summary(overall, parity_agg, steady_agg, steady_meta, parity_culling_agg):
    """Print aggregated results to terminal."""
    print(f"\n{'='*80}")
    print("AGGREGATED DQN EVALUATION RESULTS -- Transfer Learning (2025 to UB)")
    print(f"{'='*80}")

    n = overall['n_seeds']
    print(f"\n{'Scenario':<20} {'Seeds':>6} {'Mean Reward':>14} {'SE':>10} "
          f"{'Mean Disc.':>14} {'SE':>10}")
    print("-" * 74)
    print(f"{SCENARIO_NAME:<20} {n:>6} "
          f"${overall['mean_reward']:>12,.2f} ${overall['se_across_seeds']:>8,.2f} "
          f"${overall['mean_discounted']:>12,.2f} ${overall['se_disc_across_seeds']:>8,.2f}")

    print(f"\n{'':=<80}")
    print("ANNUALIZED REWARDS (Mean Reward / 15 years)")
    annual    = overall['mean_reward'] / 15
    annual_se = overall['se_across_seeds'] / 15
    print(f"{SCENARIO_NAME:<20} ${annual:>14,.2f} ${annual_se:>8,.2f}")

    print(f"\n{'':=<80}")
    print("PER-PARITY DISCOUNTED REWARDS (Mean +/- SE across seeds)")
    print(f"{'Parity':<10} {'Mean Discounted':>18} {'SE':>10}")
    print("-" * 40)
    for p in range(0, 13):
        label = 'Springer' if p == 0 else f'Parity {p}'
        if p in parity_agg:
            print(f"{label:<10} ${parity_agg[p]['mean_discounted']:>16,.2f} "
                  f"+/-{parity_agg[p]['se_disc_across_seeds']:>3.0f}")

    if steady_meta:
        print(f"\n{'':=<80}")
        print("STEADY-STATE HERD PARITY DISTRIBUTION (% of herd at each parity)")
        for p in range(0, 13):
            label = 'Springer' if p == 0 else f'Parity {p}'
            if p in steady_agg:
                print(f"  {label:<12} {steady_agg[p]['mean_fraction']*100:>6.1f}%")

        print(f"\n{'':=<80}")
        print("REPLACEMENT STATISTICS")
        for key, label in [
            ('mean_parity',             'Mean herd parity'),
            ('mean_replacement_parity', 'Mean replacement parity'),
            ('replacements_per_15yr',   'Replacements per 15 yr'),
        ]:
            if key in steady_meta:
                print(f"  {label:<32} {steady_meta[key]['mean']:>10.2f}")
        if 'replacements_per_15yr' in steady_meta and steady_meta['replacements_per_15yr']['mean'] > 0:
            life = (180 / steady_meta['replacements_per_15yr']['mean']) / 12
            print(f"  {'Avg cow lifespan (yr)':<32} {life:>10.1f}")

        print(f"\n{'':=<80}")
        print("ANNUAL CULLING RATES")
        for key, label in [
            ('annual_culling_rate_total',       'Total culling rate (%)'),
            ('annual_culling_rate_voluntary',   'Voluntary (%)'),
            ('annual_culling_rate_death',       'Death (%)'),
            ('annual_culling_rate_involuntary', 'Involuntary overflow (%)'),
        ]:
            if key in steady_meta:
                print(f"  {label:<32} {steady_meta[key]['mean']*100:>9.1f}%")

    print(f"\n{'':=<80}")
    print("PER-SEED DETAIL")
    seeds_str = ", ".join([f"${r:,.2f}" for r in overall['per_seed_rewards']])
    print(f"  Transfer: [{seeds_str}]")
    print("=" * 80)


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Visualize and aggregate DQN transfer learning results")
    parser.add_argument("--collected_dir", type=str, default="collected_transfer",
                        help="Directory with .pkl and _eval.pkl files")
    parser.add_argument("--figures_dir", type=str, default=None)
    parser.add_argument("--tables_dir",  type=str, default=None)
    args = parser.parse_args()

    figures_dir = (Path(args.figures_dir) if args.figures_dir
                   else FIGURES_ROOT / SCENARIO_CODE)
    tables_dir  = (Path(args.tables_dir)  if args.tables_dir
                   else TABLES_ROOT)
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    # Load training .pkl files
    training_files = auto_discover_files(args.collected_dir)
    if not training_files:
        print(f"ERROR: No DQN_prod_transfer_2025_to_UB_seed*.pkl files found in {args.collected_dir}")
        sys.exit(1)

    q_tables    = []
    all_rewards = []
    print(f"\nLoading training files from {args.collected_dir}:")
    for f in training_files:
        print(f"  {os.path.basename(f)}")
        qt, rewards, _ = load_pkl(f)
        q_tables.append(project_to_prod_level(qt))
        all_rewards.append(rewards)
    print(f"  Loaded {len(q_tables)} Q-table(s)")

    # Load evaluation _eval.pkl files
    eval_files     = auto_discover_eval_files(args.collected_dir)
    eval_data_list = []
    if eval_files:
        print(f"\nLoading evaluation files:")
        for f in eval_files:
            print(f"  {os.path.basename(f)}")
            eval_data_list.append(load_eval_pkl(f))
    else:
        print(f"\nWARNING: No _eval.pkl files found. Run transfer_evaluate.py first.")
        print(f"  Policy figures and training curve will still be generated.")
        print(f"  Evaluation-based tables and terminal summary will be skipped.")

    # Policy figures (from Q-tables — always run)
    print(f"\nGenerating policy figures...")
    plot_option_d(q_tables, figures_dir)
    plot_standalone_heatmaps(q_tables, figures_dir)
    plot_standalone_line_plots(q_tables, figures_dir)
    plot_pregnancy_value_figure(q_tables, figures_dir)
    plot_mastitis_cost_figure(q_tables, figures_dir)

    # Training curve
    print(f"\nGenerating training curve...")
    plot_training_curve(all_rewards, figures_dir)

    # Evaluation-based outputs
    if eval_data_list:
        print(f"\nAggregating evaluation results ({len(eval_data_list)} seeds)...")
        overall, parity_agg, steady_agg, steady_meta, parity_culling_agg = \
            aggregate_eval_results(eval_data_list)

        print_terminal_summary(overall, parity_agg, steady_agg, steady_meta, parity_culling_agg)

        print(f"\nComputing pregnancy value and mastitis cost tables...")
        preg_table = compute_pregnancy_value_table(q_tables)
        mast_table = compute_mastitis_cost_table(q_tables)

        # Print pregnancy value summary
        print(f"\n  Pregnancy Value Summary:")
        print(f"  {'Parity':<10} {'Conc. MAC 3':>14} {'Conc. MAC 6':>14} {'Conc. MAC 9':>14}")
        print(f"  {'-'*52}")
        all_vals = []
        for parity in range(1, 13):
            row = f"  {parity:<10}"
            for cm in [3, 6, 9]:
                mean, se = preg_table[parity].get(cm, (np.nan, 0))
                if not np.isnan(mean):
                    row += f" ${mean:>11,.0f}"
                    all_vals.append(mean)
                else:
                    row += f" {'--':>14}"
            print(row)
        if all_vals:
            print(f"  {'Average':<10} ${np.mean(all_vals):>11,.0f}")

        # Print mastitis cost summary
        stages = ['Early (0-100 DIM)', 'Mid (100-200 DIM)',
                  'Late (200-305 DIM)', 'Extended (>=305 DIM)']
        print(f"\n  Mastitis Cost Summary:")
        print(f"  {'Parity':<10} {'Early':>10} {'Mid':>10} {'Late':>10} {'Extended':>10}")
        print(f"  {'-'*50}")
        all_costs = []
        for parity in range(1, 13):
            row = f"  {parity:<10}"
            for stage in stages:
                mean, se = mast_table[parity].get(stage, (np.nan, 0))
                if not np.isnan(mean):
                    row += f" ${mean:>8,.0f}"
                    all_costs.append(mean)
                else:
                    row += f" {'--':>10}"
            print(row)
        if all_costs:
            print(f"  {'Average':<10} ${np.mean(all_costs):>8,.0f}")

        print(f"\nSaving tables to {tables_dir}...")
        save_tables(overall, parity_agg, steady_agg, steady_meta, parity_culling_agg,
                    preg_table, mast_table, tables_dir)

    print(f"\n{'='*70}")
    print(f"Figures saved to: {figures_dir}")
    print(f"Tables saved to:  {tables_dir}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
