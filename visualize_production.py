"""
visualize_production.py  —  production-level figures (Option A).

Queries the trained DQN network (<name>_model.pth) directly, so PRODUCTION
LEVEL is treated as CONTINUOUS (0.67-1.33) rather than the 5 coarse bins in
the compatibility .pkl. A couple of figures deliberately use a few DISCRETE
production levels (low / average / high) where a small-multiples comparison
reads more clearly than a continuous surface.

Every figure fixes a healthy, open cow (disease = 0, MIP = 0) unless noted,
and sweeps parity 1-12. All output PNGs go to --outdir (default: prod_outputs).

Figure menu (each is a separate function; --figs selects a subset):
  1 decision_map      parity x production level, keep/replace regions + M* line   [continuous]
  2 threshold_curve   critical production level M* vs parity, a few MACs           [continuous]  ** hero
  3 value_vs_prod     retention value ($) vs production level, line per parity     [continuous]
  4 value_surface     parity x production level heatmap of cow value ($)           [continuous]
  5 threshold_by_cat  replacement MAC threshold by parity, low/avg/high producers  [discrete]
  6 across_scenarios  M* vs parity, one line per available scenario                [continuous]

Usage:
  python visualize_production.py --collected_dir collected/ --outdir prod_outputs
  python visualize_production.py --collected_dir collected/ --seed 1024 --figs 1,2,3
"""
import os, argparse
import numpy as np
import matplotlib
import matplotlib.ticker
import matplotlib.path as mpath
matplotlib.use("Agg")
import matplotlib.pyplot as plt
# JDS: axes and tick marks black and at least 1 pt thick
plt.rcParams.update({"axes.linewidth": 1.0, "xtick.major.width": 1.0, "ytick.major.width": 1.0,
                     "xtick.minor.width": 1.0, "ytick.minor.width": 1.0})
from matplotlib.colors import TwoSlopeNorm, ListedColormap, LinearSegmentedColormap

from net_utils import QFunction, find_qfunc, find_qfunc_ensemble

# ── configuration ────────────────────────────────────────────────────────────
PREFIX          = "DQN_prod"
PARITIES        = list(range(1, 13))
PROD_MIN, PROD_MAX = 0.67, 1.33          # truncation range of the production level
PROD_GRID       = np.linspace(PROD_MIN, PROD_MAX, 133)   # fine => "continuous"
PROD_MEAN       = 1.0
PROD_SD         = 0.11    # production-level distribution: truncated N(PROD_MEAN, PROD_SD)
SCENARIOS       = ["2025", "OG", "OB", "UG", "UB"]
SEEDS           = [42, 123, 456, 789, 1024]   # figures are averaged over these seeds (matches Fig 2/3)
SCEN_LABEL = {"2025": "baseline (BL)", "OG": "oversupply / good price",
              "OB": "oversupply / bad price", "UG": "undersupply / good price",
              "UB": "undersupply / bad price"}

DEFAULT_MAC     = 5     # mid-lactation: a representative decision point with a clear boundary
KEEP_C, REPL_C  = "#2ca02c", "#d62728"

# Scenario name shown in figure titles (the 2025 baseline is called BL in the paper).
def _title(tag):
    return "BL" if tag == "2025" else tag


# Production level is a multiplier on the average lactation curve (1.0 = average).
# Figures 7-8 (paper Figures 4-5) show it as % relative to the average curve: (m - 1) x 100.
def _pct(m, _pos=None):
    v = (m - 1.0) * 100
    return "0%" if abs(v) < 0.5 else f"{v:+.0f}%".replace("-", "\u2212")

PCT_FMT = matplotlib.ticker.FuncFormatter(_pct)
PROD_PCT_LABEL = "Production level (% relative to average lactation curve)"

# Text sizes for the paper figures, drawn at JDS two-column width (14 cm = 5.51 in),
# all text >= 8 pt as the JDS guideline asks.
PAPER_FONT = 8
PAPER_TITLE = 8   # figure and panel titles, bold
PAPER_RC = {"font.size": PAPER_FONT, "axes.titlesize": PAPER_TITLE, "axes.labelsize": PAPER_FONT,
            "xtick.labelsize": PAPER_FONT, "ytick.labelsize": PAPER_FONT,
            "figure.titlesize": PAPER_TITLE, "legend.fontsize": PAPER_FONT,
            "axes.titleweight": "bold", "figure.titleweight": "bold",
            "axes.linewidth": 1.0, "xtick.major.width": 1.0, "ytick.major.width": 1.0}
# Contour lines in Figures 4-5, kept lighter than data lines (author's choice).
# The JDS 1-pt minimum is written for line graphs; set this to 1.0 if the journal
# asks for it on contour maps too.
CONTOUR_LW = 0.75


def _label_falling_parts(ax, cs, fmt, targets, xlim, ylim=(1.5, 11.5)):
    """Label each contour line near a target parity, at a point where the line runs
    from upper left to lower right (so every label reads the same way) and where
    there is line on both sides of the label (so a minus sign cannot be taken for
    the end of a line). Where no such stretch is long enough, the label goes at the
    middle of the line, read top to bottom. Call after the layout is final.
    Each label is placed at a point on its own line. All levels are passed to
    clabel because matplotlib 3.8 to 3.10 raise an IndexError when only one level
    is passed with manual positions."""
    renderer = ax.figure.canvas.get_renderer()
    to_disp = ax.transData.transform
    for k, lvl in enumerate(cs.levels):
        segs = [sg for sg in cs.allsegs[k] if len(sg) >= 3]
        if not segs:
            continue
        probe = ax.text(0, 0, fmt(lvl), fontsize=PAPER_FONT)
        half = probe.get_window_extent(renderer).width / 2
        probe.remove()
        need = 2.0 * half            # half the label plus clear line beyond it
        ty = targets.get(int(round(lvl * 100)), 6.5)
        best, longest = None, None
        for sg in segs:
            cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(to_disp(sg), axis=0).T))])
            if longest is None or cum[-1] > longest[1][-1]:
                longest = (sg, cum)
            for n in range(1, len(sg) - 1):
                x, y = sg[n]
                if not (xlim[0] < x < xlim[1] and ylim[0] < y < ylim[1]):
                    continue
                if (sg[n + 1, 0] - sg[n - 1, 0]) * (sg[n + 1, 1] - sg[n - 1, 1]) >= 0:
                    continue
                if min(cum[n], cum[-1] - cum[n]) < need:
                    continue
                if best is None or abs(y - ty) < best[0]:
                    best = (abs(y - ty), x, y)
        if best is not None:
            _, x, y = best
            ax.clabel(cs, levels=cs.levels, fmt=fmt, fontsize=PAPER_FONT, manual=[(x, y)])
        else:
            sg, cum = longest
            x, y = sg[np.argmin(np.abs(cum - cum[-1] / 2))]
            ax.clabel(cs, levels=cs.levels, fmt=fmt, fontsize=PAPER_FONT, manual=[(x, y)])
            lab = cs.labelTexts[-1]
            r = (lab.get_rotation() + 180) % 360 - 180
            if r > 45:                     # reads upward: turn it to read downward
                lab.set_rotation(r - 180)
    # A label can leave a tiny stub of line beside it, which prints as a dot: drop
    # any piece of a contour shorter than min_len (data units).
    min_len = 0.4
    paths = cs.get_paths()
    for k, p in enumerate(paths):
        if p.codes is None or not len(p.vertices):
            continue
        starts = list(np.flatnonzero(p.codes == mpath.Path.MOVETO)) + [len(p.vertices)]
        keep_v, keep_c = [], []
        for a, b in zip(starts[:-1], starts[1:]):
            seg = p.vertices[a:b]
            length = np.hypot(*np.diff(seg, axis=0).T).sum() if len(seg) > 1 else 0.0
            if length >= min_len:
                keep_v.append(seg); keep_c.append(p.codes[a:b])
        if keep_v:
            paths[k] = mpath.Path(np.vstack(keep_v), np.concatenate(keep_c))
    cs.stale = True

# Blue<->orange scale for the quantitative maps (avoids the green/red "good/bad" reading).
# Rule across all maps: blue = LOW value of the plotted quantity, orange = HIGH value.
BUOR = LinearSegmentedColormap.from_list(
    "BuOr", ["#2166ac", "#67a9cf", "#f7f7f7", "#fdb863", "#b35806"])


def value_curve(qf, parity, mac, prod_grid=PROD_GRID, mip=0, disease=0):
    """Retention value (Q_keep - Q_replace) across the production grid."""
    return np.array([qf.value((parity, mac, mip, disease, p)) for p in prod_grid])


def critical_prod(qf, parity, mac, mip=0, disease=0):
    """Production level M* where keep becomes optimal (value crosses 0, rising).
    Returns M* in [PROD_MIN, PROD_MAX], or PROD_MIN if kept even at the floor,
    or np.nan (shown as > PROD_MAX) if replaced even at the ceiling."""
    v = value_curve(qf, parity, mac, mip=mip, disease=disease)
    if v[0] >= 0:
        return PROD_MIN                      # kept even as the worst producer
    if v[-1] < 0:
        return np.nan                        # culled even as the best producer
    i = np.where((v[:-1] < 0) & (v[1:] >= 0))[0][0]
    x0, x1, y0, y1 = PROD_GRID[i], PROD_GRID[i + 1], v[i], v[i + 1]
    return float(x0 + (0 - y0) * (x1 - x0) / (y1 - y0))    # linear interpolation


# ── Figure 1: decision map (continuous) ──────────────────────────────────────
def fig_decision_map(qf, tag, outdir, mac=DEFAULT_MAC):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    Z = np.array([value_curve(qf, p, mac) for p in PARITIES])
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.contourf(PROD_GRID, PARITIES, np.where(Z >= 0, 1, 0),
                levels=[-0.5, 0.5, 1.5], colors=[REPL_C, KEEP_C], alpha=0.28)
    ax.contour(PROD_GRID, PARITIES, Z, levels=[0], colors="k", linewidths=2.2)
    ax.axvline(PROD_MEAN, color="gray", ls=":", lw=1)
    ax.set_xlabel("Production level  (multiplier on lactation curve)")
    ax.set_ylabel("Parity")
    ax.set_title(f"Optimal decision by parity x production level\n"
                 f"healthy open cow, MAC {mac} — {_title(tag)}")
    handles = [Patch(facecolor=KEEP_C, alpha=0.28, label="keep"),
               Patch(facecolor=REPL_C, alpha=0.28, label="replace"),
               Line2D([0], [0], color="k", lw=2.2, label="keep / replace boundary"),
               Line2D([0], [0], color="gray", ls=":", lw=1, label="average producer")]
    ax.set_xlim(PROD_MIN, PROD_MAX); ax.set_ylim(1, 12)
    ax.legend(handles=handles, loc="center left", fontsize=8, framealpha=0.9)
    _save(fig, outdir, f"1_decision_map_{tag}")


# ── Figure 2: critical threshold curve (continuous) — HERO ───────────────────
def fig_threshold_curve(qf, tag, outdir, macs=(1, 5, 9)):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for mac in macs:
        mstar = [critical_prod(qf, p, mac) for p in PARITIES]
        mstar = [PROD_MAX + 0.02 if (m is np.nan or (isinstance(m, float) and np.isnan(m)))
                 else m for m in mstar]
        ax.plot(PARITIES, mstar, "o-", lw=2, label=f"MAC {mac}")
    ax.axhline(PROD_MEAN, color="gray", ls=":", lw=1, label="average producer")
    ax.fill_between(PARITIES, PROD_MIN, PROD_MEAN, color="#67a9cf", alpha=0.06)
    ax.set_xlabel("Parity")
    ax.set_ylabel("Critical production level\n(keep if production ≥ this level)")
    ax.set_title(f"How productive must a cow be to be retained?\n{_title(tag)}")
    ax.set_xticks(PARITIES); ax.set_ylim(PROD_MIN, PROD_MAX + 0.03)
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    ax.text(0.02, 0.02, "higher line = agent demands more milk to keep the cow",
            transform=ax.transAxes, fontsize=8, style="italic", color="#555")
    _save(fig, outdir, f"2_threshold_curve_{tag}")


# ── Figure 3: retention value vs production level (continuous) ────────────────
def fig_value_vs_prod(qf, tag, outdir, mac=DEFAULT_MAC, parities=(1, 3, 5, 8, 11)):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for p in parities:
        ax.plot(PROD_GRID, value_curve(qf, p, mac), lw=2, label=f"parity {p}")
    ax.axhline(0, color="k", lw=1, ls="--")
    ax.axvline(PROD_MEAN, color="gray", ls=":", lw=1)
    ax.set_xlabel("Production level  (multiplier on lactation curve)")
    ax.set_ylabel("Retention value  =  Q(keep) − Q(replace)   [$]")
    ax.set_title(f"Retention value rises with production level\n"
                 f"healthy open cow, MAC {mac} — {_title(tag)}  (above 0 → keep)")
    ax.set_xlim(PROD_MIN, PROD_MAX); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    _save(fig, outdir, f"3_value_vs_prod_{tag}")


# ── Figure 4: value surface heatmap (continuous) ─────────────────────────────
def fig_value_surface(qf, tag, outdir, mac=DEFAULT_MAC):
    Z = np.array([value_curve(qf, p, mac) for p in PARITIES])
    vmax = np.nanmax(np.abs(Z))
    fig, ax = plt.subplots(figsize=(8, 5.5))
    im = ax.imshow(Z, aspect="auto", origin="lower", cmap="RdYlGn",
                   norm=TwoSlopeNorm(0, -vmax, vmax),
                   extent=[PROD_MIN, PROD_MAX, PARITIES[0] - .5, PARITIES[-1] + .5])
    ax.contour(PROD_GRID, PARITIES, Z, levels=[0], colors="k", linewidths=1.5)
    ax.set_xlabel("Production level  (multiplier on lactation curve)")
    ax.set_ylabel("Parity")
    ax.set_title(f"Cow value ($) by parity x production level\n"
                 f"healthy open cow, MAC {mac} — {_title(tag)}")
    fig.colorbar(im, ax=ax, label="Q(keep) − Q(replace)  [$]")
    _save(fig, outdir, f"4_value_surface_{tag}")


# ── Figure 5: replacement MAC threshold, discrete producer categories ─────────
def fig_threshold_by_cat(qf, tag, outdir, cats=((0.8, "low (0.8)"),
                                                (1.0, "average (1.0)"),
                                                (1.2, "high (1.2)"))):
    macs = list(range(1, 21))
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for prod, lbl in cats:
        thr = []
        for p in PARITIES:
            t = np.nan
            for mac in macs:
                if qf.value((p, mac, 0, 0, prod)) < 0:
                    t = mac; break
            thr.append(t)
        ax.plot(PARITIES, thr, "o-", lw=2, label=f"production {lbl}")
    ax.set_xlabel("Parity")
    ax.set_ylabel("MAC at which replacement becomes optimal\n(higher = kept longer)")
    ax.set_title(f"Replacement timing by producer category\n{_title(tag)}")
    ax.set_xticks(PARITIES); ax.set_ylim(0, 21); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    _save(fig, outdir, f"5_threshold_by_category_{tag}")


# ── Figure 6: M* vs parity across scenarios (continuous) ─────────────────────
def fig_across_scenarios(qfuncs, outdir, mac=DEFAULT_MAC):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for scen, qf in qfuncs.items():
        mstar = [critical_prod(qf, p, mac) for p in PARITIES]
        mstar = [PROD_MAX + 0.02 if (isinstance(m, float) and np.isnan(m)) else m for m in mstar]
        ax.plot(PARITIES, mstar, "o-", lw=2, label=SCEN_LABEL.get(scen, scen))
    ax.axhline(PROD_MEAN, color="gray", ls=":", lw=1)
    ax.set_xlabel("Parity")
    ax.set_ylabel("Critical production level")
    ax.set_title(f"Retention threshold across market scenarios\n"
                 f"healthy open cow, MAC {mac} (mean of {len(SEEDS)} seeds)")
    ax.set_xticks(PARITIES); ax.set_ylim(PROD_MIN, PROD_MAX + 0.03)
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    _save(fig, outdir, "6_across_scenarios")


def critical_mac(qf, parity, prod, macs, mip=0, disease=0):
    """First MAC at which replacement becomes optimal (value < 0) for an open cow.
    Returns that MAC, or macs[-1]+1 if she is kept through the whole window."""
    for mac in macs:
        if qf.value((parity, mac, mip, disease, prod)) < 0:
            return mac
    return macs[-1] + 1


# ── Figure 7: critical production surface — M* over parity x MAC (health as 2 panels) ──
def fig_hurdle_map(qf, tag, outdir, macs=range(1, 16)):
    macs = list(macs)
    with plt.rc_context(PAPER_RC):
        _fig_hurdle_map(qf, tag, outdir, macs)


def _fig_hurdle_map(qf, tag, outdir, macs):
    fig, axes = plt.subplots(1, 2, figsize=(5.28, 2.4), sharey=True)
    contours = []
    for ax, disease, hlabel in zip(axes, (0, 1), ("No CM", "CM")):
        Z = np.full((len(PARITIES), len(macs)), np.nan)
        for i, p in enumerate(PARITIES):
            for j, mac in enumerate(macs):
                Z[i, j] = critical_prod(qf, p, mac, disease=disease)   # PROD_MIN=easy, nan=always cull
        cull_all = np.isnan(Z)
        ax.set_facecolor("0.6")   # shows through where always-cull (nan)
        im = ax.imshow(Z, aspect="auto", origin="lower", cmap=BUOR,
                       norm=TwoSlopeNorm(vcenter=PROD_MEAN, vmin=PROD_MIN, vmax=PROD_MAX),
                       extent=[macs[0] - .5, macs[-1] + .5, PARITIES[0] - .5, PARITIES[-1] + .5])
        cs = ax.contour(macs, PARITIES, np.where(cull_all, np.nan, Z),
                        levels=[0.8, 0.9, 1.0, 1.1, 1.2], colors="k", linewidths=CONTOUR_LW)
        contours.append((ax, cs))
        ax.set_xlabel("Month after calving (MAC)")
        ax.set_xticks(range(2, macs[-1] + 1, 2))
        ax.set_title(f"{hlabel}")
    axes[0].set_ylabel("Parity")
    fig.subplots_adjust(top=0.82)
    cbar = fig.colorbar(im, ax=axes,
                        label="Critical production level\n(% relative to average lactation curve;\n"
                              "grey = cull at any level)",
                        fraction=0.046, pad=0.02)
    cbar.ax.yaxis.set_major_formatter(PCT_FMT)
    fig.suptitle(f"How productive must an open cow be to be retained?  —  {_title(tag)}")
    for ax, cs in contours:   # labels go on once the layout is final
        _label_falling_parts(ax, cs, _pct, targets={80: 5.0, 90: 6.0, 100: 7.5, 110: 6.5, 120: 7.5},
                             xlim=(macs[0] + 0.5, macs[-1] - 0.5))
    _save(fig, outdir, f"7_hurdle_map_{tag}", tight=False)


# ── Figure 8: retention-window surface — MAC* over parity x production (continuous) ──
def fig_stay_map(qf, tag, outdir, macs=range(1, 21), prod_grid=None, contour=False, suffix=""):
    """Two panels (healthy | with mastitis). Color = integer MAC at which replacement
    becomes optimal for an open cow; production level is a fine continuous axis."""
    macs = list(macs)
    prod_grid = np.linspace(PROD_MIN, PROD_MAX, 265) if prod_grid is None else prod_grid
    with plt.rc_context(PAPER_RC):
        _fig_stay_map(qf, tag, outdir, macs, prod_grid, contour, suffix)


def _label_with_gap(ax, cs, fmt, targets, xlim, pad_pt=2.0, ref_lines=()):
    """Write each contour's label along its line, near a target parity, and cut the
    line away wherever it would run under the label (plus pad_pt of clear space),
    so text and line never touch even where the line steps. Reference lines given
    in ref_lines (Line2D in data coordinates) are cut under every label too.
    Call after the layout is final."""
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    to_disp, to_data = ax.transData.transform, ax.transData.inverted().transform
    pad = pad_pt * fig.dpi / 72.0
    paths = cs.get_paths()
    min_run = 3.0 * fig.dpi / 72.0      # drop leftover pieces shorter than 3 pt
    min_cut_run = 6.0 * fig.dpi / 72.0  # and pieces next to a label shorter than 6 pt
    rects = []

    def _runs(dq, inside):
        """Dense display-space points of polyline dq, split into runs outside the rects."""
        dense = [dq[0]]
        for p0, p1 in zip(dq[:-1], dq[1:]):
            n = max(1, int(np.ceil(np.hypot(*(p1 - p0)) / 0.5)))
            dense.extend(p0 + (p1 - p0) * t for t in np.arange(1, n + 1) / n)
        dense = np.array(dense)
        out = ~inside(dense)
        edges = np.flatnonzero(np.diff(np.concatenate([[0], out.astype(int), [0]])))
        for s0, s1 in zip(edges[::2], edges[1::2]):
            run = dense[s0:s1]
            # a piece cut by a label at either end is a stub where a stepped line
            # leaves and re-enters the label's tilted box: keep it only if it is long
            next_to_label = s0 > 0 or s1 < len(dense)
            shortest = min_cut_run if next_to_label else min_run
            if len(run) >= 2 and np.hypot(*np.diff(run, axis=0).T).sum() >= shortest:
                yield run

    # every line in the panel, as dense display points, for the clear-space check
    def _dense(dq):
        out = [dq[0]]
        for p0, p1 in zip(dq[:-1], dq[1:]):
            n = max(1, int(np.ceil(np.hypot(*(p1 - p0)) / 0.5)))
            out.extend(p0 + (p1 - p0) * t for t in np.arange(1, n + 1) / n)
        return np.array(out)
    obstacles = [_dense(to_disp(sg)) for segs_k in cs.allsegs for sg in segs_k if len(sg) >= 2]
    obstacles += [_dense(to_disp(np.column_stack(ln.get_data()))) for ln in ref_lines]
    obstacles = np.vstack(obstacles) if obstacles else np.empty((0, 2))

    for k, lvl in enumerate(cs.levels):
        segs = [sg for sg in cs.allsegs[k] if len(sg) >= 2]
        if not segs:
            continue
        pts = np.vstack(segs)
        inner = pts[(pts[:, 0] > xlim[0]) & (pts[:, 0] < xlim[1])]
        pts = inner if len(inner) else pts           # keep labels off the side frames
        lo, hi = pts[:, 1].min() + 1.5, pts[:, 1].max() - 0.5
        ty = min(max(targets.get(int(lvl), 6.5), lo), hi) if lo <= hi else pts[:, 1].max()
        anchor = pts[np.argmin(np.abs(pts[:, 1] - ty))]
        txt = ax.text(*anchor, fmt % lvl, fontsize=PAPER_FONT, ha="center", va="center",
                      rotation_mode="anchor", zorder=5)
        ext = txt.get_window_extent(renderer)
        w, h = ext.width, ext.height
        # the label needs clear line on both sides: if the target point leaves too
        # little line on one side, move the label to the middle of the line
        need = w / 2 + pad + 2 * min_run
        q = min(segs, key=lambda q: np.min(np.hypot(*(to_disp(q) - to_disp(anchor)).T)))
        dq = to_disp(q)
        cq = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(dq, axis=0).T))])
        iq = np.argmin(np.hypot(*(dq - to_disp(anchor)).T))
        if min(cq[iq], cq[-1] - cq[iq]) < need:
            anchor = q[np.argmin(np.abs(cq - cq[-1] / 2))]
            txt.set_position(anchor)
        too_short = cq[-1] < w + 2 * pad + 4 * min_run   # no room for the label on the line
        c = to_disp(anchor)
        # direction of the line across the label's length: chord between the points
        # half a label-width either side of the anchor, along the line
        sg = min(segs, key=lambda q: np.min(np.hypot(*(to_disp(q) - c).T)))
        d = to_disp(sg)
        cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(d, axis=0).T))])
        i0 = np.argmin(np.hypot(*(d - c).T))
        a = d[np.argmin(np.abs(cum - (cum[i0] - w / 2)))]
        b = d[np.argmin(np.abs(cum - (cum[i0] + w / 2)))]
        ang = np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0]))
        ang = (ang + 90) % 180 - 90                   # keep text right side up
        txt.set_rotation(ang)
        th = np.radians(ang)
        eu, ev = np.array([np.cos(th), np.sin(th)]), np.array([-np.sin(th), np.cos(th)])
        if too_short:
            # line shorter than its label: set the label next to the line instead,
            # along the line or level, at the spot nearest the line where it touches
            # no line, stays inside the panel and is nearer its own line than any other
            box = ax.get_window_extent(renderer)
            own = np.vstack([_dense(to_disp(sg)) for sg in segs])
            near = obstacles[np.hypot(*(obstacles - c).T) < 3 * w]
            others = near[np.min(np.hypot(*(near[:, None, :] - own[None, ::8, :]).transpose(2, 0, 1)), axis=1) > 1.0] \
                if len(near) else near
            best = None
            for rot in (ang, 0.0):
                t_ = np.radians(rot)
                u_, v_ = np.array([np.cos(t_), np.sin(t_)]), np.array([-np.sin(t_), np.cos(t_)])
                hw, hh = w / 2 + pad, h / 2 + pad
                for dx_ in np.arange(-1.5 * w, 1.5 * w + 1, 2.0):
                    for dy_ in np.arange(-1.5 * w, 1.5 * w + 1, 2.0):
                        cc = c + np.array([dx_, dy_])
                        corners = [cc + su * hw * u_ + sv * hh * v_ for su in (-1, 1) for sv in (-1, 1)]
                        if not all(box.x0 + 2 <= x <= box.x1 - 2 and box.y0 + 2 <= y <= box.y1 - 2
                                   for x, y in corners):
                            continue
                        rel = near - cc
                        if len(rel) and np.any((np.abs(rel @ u_) <= hw) & (np.abs(rel @ v_) <= hh)):
                            continue
                        d_own = np.min(np.hypot(*(own - cc).T))
                        d_oth = np.min(np.hypot(*(others - cc).T)) if len(others) else np.inf
                        if d_own >= d_oth:
                            continue
                        score = d_own + (0 if rot == ang else 0.25 * h)   # prefer along the line
                        if best is None or score < best[0]:
                            best = (score, cc, rot)
            if best is None:
                txt.remove()   # nowhere clear to put it
                continue
            txt.set_position(to_data(best[1]))
            txt.set_rotation(best[2])
            continue
        rect = (c, eu, ev, w / 2 + pad, h / 2 + pad)
        rects.append(rect)
        # cut this level's line inside the label's rectangle (+ pad)
        inside = lambda P, r=rect: ((np.abs((P - r[0]) @ r[1]) <= r[3])
                                    & (np.abs((P - r[0]) @ r[2]) <= r[4]))
        verts, codes = [], []
        for q in segs:
            for run in _runs(to_disp(q), inside):
                run = to_data(run)
                verts.append(run)
                codes.append([mpath.Path.MOVETO] + [mpath.Path.LINETO] * (len(run) - 1))
        if verts:
            paths[k] = mpath.Path(np.vstack(verts), np.concatenate(codes))
    cs.stale = True
    # cut the reference lines under every label as well
    inside_any = lambda P: np.any([(np.abs((P - r[0]) @ r[1]) <= r[3])
                                   & (np.abs((P - r[0]) @ r[2]) <= r[4]) for r in rects], axis=0)
    for ln in ref_lines:
        xy = np.column_stack(ln.get_data())
        pieces = [to_data(run) for run in _runs(to_disp(xy), inside_any)]
        xs = np.concatenate([np.append(pc[:, 0], np.nan) for pc in pieces])
        ys = np.concatenate([np.append(pc[:, 1], np.nan) for pc in pieces])
        ln.set_data(xs, ys)


def _fig_stay_map(qf, tag, outdir, macs, prod_grid, contour, suffix):
    vmax = macs[-1] + 1
    fig, axes = plt.subplots(1, 2, figsize=(5.28, 2.4), sharey=True)
    contours = []
    for ax, disease, hlabel in zip(axes, (0, 1), ("No CM", "CM")):
        Z = np.array([[critical_mac(qf, p, prod, macs, disease=disease) for prod in prod_grid]
                      for p in PARITIES], dtype=float)
        im = ax.pcolormesh(prod_grid, PARITIES, Z, cmap=BUOR, shading="auto", vmin=1, vmax=vmax)
        if contour:
            cs = ax.contour(prod_grid, PARITIES, Z, levels=[2, 4, 6, 8, 10],
                            colors="k", linewidths=CONTOUR_LW)
            contours.append((ax, cs))
        # 0% reference line, drawn in data coordinates so it can be cut under labels
        ref, = ax.plot([PROD_MEAN, PROD_MEAN], [PARITIES[0] - 0.5, PARITIES[-1] + 0.5],
                       color="k", ls=":", lw=1.0, zorder=4)
        ax.set_ylim(PARITIES[0] - 0.5, PARITIES[-1] + 0.5)
        if contour:
            contours[-1] = (ax, cs, ref)
        ax.set_xticks([0.7, 0.85, 1.0, 1.15, 1.3])
        ax.xaxis.set_major_formatter(PCT_FMT)
        ax.set_title(hlabel)
    axes[0].set_ylabel("Parity"); axes[0].set_yticks(range(2, 13, 2))   # every 2nd parity, as in Figure 4
    fig.subplots_adjust(top=0.82, bottom=0.24)
    fig.supxlabel(PROD_PCT_LABEL, x=0.45, y=0.07, fontsize=PAPER_FONT)
    cbar = fig.colorbar(im, ax=axes, fraction=0.046, pad=0.02,
                        label="MAC when replacement\nbecomes optimal")
    cbar.set_ticks(range(5, vmax + 1, 5))            # MAC 5, 10, 15, 20
    cbar.ax.set_yticklabels([str(int(t)) for t in range(5, vmax + 1, 5)])
    fig.suptitle(f"How long can an open cow stay before culling is optimal?  —  {_title(tag)}")
    for ax, cs, ref in contours:   # labels go on once the layout is final
        _label_with_gap(ax, cs, "MAC %d", targets={2: 9.5, 4: 8.5, 6: 7.5, 8: 6.5, 10: 5.5},
                        xlim=(prod_grid[0] + 0.05, prod_grid[-1] - 0.08), ref_lines=[ref])
    _save(fig, outdir, f"8_stay_map_{tag}{suffix}", tight=False)


def _save(fig, outdir, name, tight=True):
    os.makedirs(outdir, exist_ok=True)
    if tight:
        fig.tight_layout()
    path = os.path.join(outdir, name + ".png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  saved", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collected_dir", default="collected/")
    ap.add_argument("--outdir", default="prod_outputs")
    ap.add_argument("--scenario", default="2025", help="scenario for per-scenario figs 1-5,7,8")
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS),
                    help="comma list of seeds to average over (default: all 5)")
    ap.add_argument("--mac", type=int, default=DEFAULT_MAC)
    ap.add_argument("--figs", default="1,2,3,4,5,6,7,8", help="comma list of figure numbers")
    ap.add_argument("--cmap", default="YlGnBu",
                    help="override the heatmap colormap (e.g. coolwarm, viridis, PuOr, cividis, RdBu_r)")
    args = ap.parse_args()
    figs = set(x.strip() for x in args.figs.split(","))
    seeds = [s.strip() for s in args.seeds.split(",") if s.strip()]

    if args.cmap:                       # let you test palettes without editing the file
        global BUOR
        BUOR = plt.get_cmap(args.cmap)
        print(f"Using colormap: {args.cmap}")

    qf = find_qfunc_ensemble(args.collected_dir, PREFIX, args.scenario, seeds)
    if qf is None:
        raise SystemExit(f"No _model.pth for {args.scenario} (seeds {seeds}) in {args.collected_dir}")
    n_loaded = len(getattr(qf, "members", [qf]))
    print(f"Rendering figures for {SCEN_LABEL.get(args.scenario, args.scenario)} "
          f"(mean of {n_loaded} seed(s)) -> {args.outdir}/")

    if "1" in figs: fig_decision_map(qf, args.scenario, args.outdir, mac=args.mac)
    if "2" in figs: fig_threshold_curve(qf, args.scenario, args.outdir)
    if "3" in figs: fig_value_vs_prod(qf, args.scenario, args.outdir, mac=args.mac)
    if "4" in figs: fig_value_surface(qf, args.scenario, args.outdir, mac=args.mac)
    if "5" in figs: fig_threshold_by_cat(qf, args.scenario, args.outdir)
    if "6" in figs:
        qfuncs = {}
        for scen in SCENARIOS:
            q = find_qfunc_ensemble(args.collected_dir, PREFIX, scen, seeds)
            if q is not None: qfuncs[scen] = q
        if qfuncs: fig_across_scenarios(qfuncs, args.outdir, mac=args.mac)
        else: print("  (fig 6 skipped: no models found)")
    if "7" in figs: fig_hurdle_map(qf, args.scenario, args.outdir)
    if "8" in figs:
        fig_stay_map(qf, args.scenario, args.outdir, contour=False, suffix="")
        fig_stay_map(qf, args.scenario, args.outdir, contour=True, suffix="_contour")
    print("Done.")


if __name__ == "__main__":
    main()