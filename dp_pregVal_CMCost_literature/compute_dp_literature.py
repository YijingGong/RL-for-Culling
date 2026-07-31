"""
Literature-exact DP pregnancy value and CM cost.

Reads the already-solved DP Q-tables (dp_results/dp_<scn>_qtable.pkl; the exact
4-variable dynamic-programming model, states = (parity, mac, mip, disease), values
= {'keep': Q_keep, 'replace': Q_replace}) and computes:

  RPO(s)  = Q_keep(s) - Q_replace(s)          # retention payoff = "cow value"
  CV(s)   = max(Q_keep(s), Q_replace(s))      # value under the optimal keep/cull decision

Pregnancy value  (De Vries, 2006, J. Dairy Sci. 89:3876-3885)
  = CV(pregnant) - CV(open)  =  max(KEEP,CULL)_preg - max(KEEP,CULL)_open
  reported ONLY where BOTH cows are recommended to be retained (RPO > 0);
  the pair differs only in pregnancy status, holding CM status h fixed and
  averaging over h in {0, 1}:
      preg = (p, m+1, 1, h)   open = (p, m+1, 0, h)

CM cost  (Cha et al., 2014, J. Dairy Sci. 97:2101-2117)
  = RPO(no CM) - RPO(CM)  =  (KEEP-CULL)_healthy - (KEEP-CULL)_CM
  reported ONLY where BOTH cows are recommended to be retained (RPO > 0);
  the pair differs only in CM status, holding pregnancy status mip fixed and
  averaging over mip in {0..9}:
      healthy = (p, mac, mip, 0)   CM = (p, mac, mip, 1)

Where no state in the average passes the "both retained" screen, the cell is
left blank (the value/cost is undefined for a cow that is not retained).

Outputs (into this folder): dp_<scn>_pregnancy.csv, dp_<scn>_cm_cost.csv
"""
import csv
import math
import os
import pickle

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DP_DIR = os.path.join(REPO, "dp_results")
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

SCENARIOS = ["2025", "OG", "OB", "UG", "UB"]


def load_Q(scn):
    with open(os.path.join(DP_DIR, f"dp_{scn}_qtable.pkl"), "rb") as f:
        return pickle.load(f)


def rpo(Q, s):
    """Retention payoff (cow value) = Q_keep - Q_replace."""
    return Q[s]["keep"] - Q[s]["replace"]


def cv(Q, s):
    """Value under optimal keep/cull decision = max(Q_keep, Q_replace)."""
    return max(Q[s]["keep"], Q[s]["replace"])


def pregnancy_values(Q):
    """De Vries (2006): CV(preg) - CV(open), both retained (RPO>0), averaged over CM."""
    rows = []
    for p in range(1, 13):
        for m in range(3, 11):
            diffs = []
            for h in (0, 1):                      # CM status held equal
                preg = (p, m + 1, 1, h)
                open_ = (p, m + 1, 0, h)
                if preg in Q and open_ in Q:
                    if rpo(Q, preg) > 0 and rpo(Q, open_) > 0:   # both retained
                        diffs.append(cv(Q, preg) - cv(Q, open_))
            val = (sum(diffs) / len(diffs)) if diffs else math.nan
            rows.append({"parity": p, "conception_mac": m, "value_new_pregnancy": val})
    return rows


def cm_costs(Q):
    """Cha et al. (2014): RPO(no CM) - RPO(CM), both retained (RPO>0), averaged over MIP."""
    rows = []
    for p in range(1, 13):
        for mac in range(1, 21):
            diffs = []
            for mip in range(0, 10):              # pregnancy status held equal
                h = (p, mac, mip, 0)              # no CM
                s = (p, mac, mip, 1)              # CM
                if h in Q and s in Q:
                    if rpo(Q, h) > 0 and rpo(Q, s) > 0:          # both retained
                        diffs.append(rpo(Q, h) - rpo(Q, s))
            val = (sum(diffs) / len(diffs)) if diffs else math.nan
            rows.append({"parity": p, "mac": mac, "cm_cost": val})
    return rows


def fmt(v):
    return "" if (isinstance(v, float) and math.isnan(v)) else f"{v:.2f}"


def main():
    for scn in SCENARIOS:
        Q = load_Q(scn)

        preg = pregnancy_values(Q)
        with open(os.path.join(OUT_DIR, f"dp_{scn}_pregnancy.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["parity", "conception_mac", "value_new_pregnancy"])
            for r in preg:
                w.writerow([r["parity"], r["conception_mac"], fmt(r["value_new_pregnancy"])])

        cm = cm_costs(Q)
        with open(os.path.join(OUT_DIR, f"dp_{scn}_cm_cost.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["parity", "mac", "cm_cost"])
            for r in cm:
                w.writerow([r["parity"], r["mac"], fmt(r["cm_cost"])])

        n_preg = sum(1 for r in preg if not math.isnan(r["value_new_pregnancy"]))
        n_cm = sum(1 for r in cm if not math.isnan(r["cm_cost"]))
        print(f"{scn}: pregnancy {n_preg}/{len(preg)} cells reported, "
              f"CM cost {n_cm}/{len(cm)} cells reported")


if __name__ == "__main__":
    main()
