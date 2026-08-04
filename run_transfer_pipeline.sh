#!/bin/bash
###############################################################################
#  run_transfer_pipeline.sh
#
#  Local post-processing pipeline for DQN transfer learning results.
#  Processes the 2025 -> UB eco-shock experiment.
#
#  Run this AFTER downloading all DQN_prod_transfer_*_results.tar.gz from CHTC.
#
#  Usage:
#    bash run_transfer_pipeline.sh <tarball_dir> [options]
#
#  Examples:
#    # First time (extracts, evaluates, plots):
#    bash run_transfer_pipeline.sh .
#
#    # Re-run visualization only (no re-extraction, no re-evaluation):
#    bash run_transfer_pipeline.sh .
#
#    # Force re-evaluation (ignore cached _eval files):
#    bash run_transfer_pipeline.sh . --force
#
#    # Re-run visualization only (skip extraction and evaluation):
#    bash run_transfer_pipeline.sh . --vis-only
#
#    # Re-extract tarballs (e.g., after downloading seed 456 later):
#    bash run_transfer_pipeline.sh . --re-extract
#
#    # Redo everything from scratch:
#    bash run_transfer_pipeline.sh . --re-extract --force
#
#  Flags:
#    --re-extract   Delete collected_transfer/ and re-extract all tarballs.
#    --force        Re-evaluate all Q-tables (ignore existing _eval files).
#    --vis-only     Skip extraction and evaluation; only re-run visualization.
#    (no flags)     Skip extraction if collected_transfer/ exists,
#                   skip evaluation if _eval files exist,
#                   always re-run visualization.
#
#  Prerequisites:
#    - Python 3 with numpy, matplotlib, scipy installed
#    - All project files in the same directory:
#        cow_environment2.py, utility.py, animal_constants_*.py
#        transfer_evaluate.py
#        visualize_transfer.py
###############################################################################

set -e  # Exit on any error

# ── Parse arguments ─────────────────────────────────────────────────────────
TARBALL_DIR=""
FORCE=false
RE_EXTRACT=false
VIS_ONLY=false

for arg in "$@"; do
    case "$arg" in
        --force|-f)
            FORCE=true
            ;;
        --re-extract|--reextract|-x)
            RE_EXTRACT=true
            ;;
        --vis-only|--visonly|-v)
            VIS_ONLY=true
            ;;
        *)
            if [ -z "$TARBALL_DIR" ]; then
                TARBALL_DIR="$arg"
            fi
            ;;
    esac
done

TARBALL_DIR="${TARBALL_DIR:-.}"

# ── Configuration ────────────────────────────────────────────────────────────
COLLECTED_DIR="collected_transfer"
EVAL_EPISODES=1000
PARITY_EPISODES=500

# Seeds currently available — add 456 here once that job finishes
SEEDS=(42 123 456 789 1024)

# ── Colors ───────────────────────────────────────────────────────────────────
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m'

echo ""
echo -e "${BLUE}================================================================${NC}"
echo -e "${BLUE}  DQN Transfer Learning — Local Post-Processing Pipeline${NC}"
echo -e "${BLUE}  Experiment: 2025 Baseline -> UB Eco Shock${NC}"
echo -e "${BLUE}================================================================${NC}"
echo ""
echo "  Tarball directory: ${TARBALL_DIR}"
echo "  Seeds:             ${SEEDS[*]}"
echo "  --re-extract:      ${RE_EXTRACT}"
echo "  --force (re-eval): ${FORCE}"
echo "  --vis-only:        ${VIS_ONLY}"
echo ""

###############################################################################
# STEP 1: Extract tarballs
###############################################################################
if [ "$VIS_ONLY" = true ]; then
    echo -e "${CYAN}STEP 1: Extraction — SKIPPED (--vis-only)${NC}"
    echo ""
else
    echo -e "${YELLOW}STEP 1: Extraction${NC}"

    existing_pkl=0
    if [ -d "${COLLECTED_DIR}" ]; then
        existing_pkl=$(find "${COLLECTED_DIR}" -maxdepth 1 -name "DQN_prod_transfer_*.pkl" ! -name "*_eval.pkl" 2>/dev/null | wc -l | tr -d ' ')
    fi

    if [ "$RE_EXTRACT" = true ]; then
        echo "  --re-extract: Removing old ${COLLECTED_DIR}/ and re-extracting..."
        rm -rf "${COLLECTED_DIR}"
        existing_pkl=0
    fi

    if [ "$existing_pkl" -gt 0 ]; then
        echo -e "${GREEN}  ${COLLECTED_DIR}/ already has ${existing_pkl} Q-table(s). Skipping extraction.${NC}"
        echo "  (Use --re-extract to re-extract from tarballs)"
    else
        echo "  Extracting DQN_prod_transfer_*_results.tar.gz from ${TARBALL_DIR}..."
        mkdir -p "${COLLECTED_DIR}"

        tarball_count=0
        for tarball in "${TARBALL_DIR}"/DQN_prod_transfer_*_results.tar.gz; do
            if [ -f "$tarball" ]; then
                echo "    $(basename $tarball)"
                tar -xzf "$tarball" -C "${COLLECTED_DIR}/"
                tarball_count=$((tarball_count + 1))
            fi
        done

        if [ $tarball_count -eq 0 ]; then
            echo -e "${RED}  ERROR: No DQN_prod_transfer_*_results.tar.gz files found in ${TARBALL_DIR}${NC}"
            echo "  Usage: bash run_transfer_pipeline.sh /path/to/tarballs/"
            exit 1
        fi

        echo -e "${GREEN}  Extracted ${tarball_count} tarballs.${NC}"
    fi
    echo ""
fi

###############################################################################
# STEP 2: Verify Q-tables
###############################################################################
echo -e "${YELLOW}STEP 2: Verifying Q-tables${NC}"

missing=0
found=0
for seed in "${SEEDS[@]}"; do
    if [ -f "${COLLECTED_DIR}/DQN_prod_transfer_2025_to_UB_seed${seed}.pkl" ]; then
        echo -e "${GREEN}  FOUND:   DQN_prod_transfer_2025_to_UB_seed${seed}.pkl${NC}"
        found=$((found + 1))
    else
        echo -e "${RED}  MISSING: DQN_prod_transfer_2025_to_UB_seed${seed}.pkl${NC}"
        missing=$((missing + 1))
    fi
done

echo ""
echo -e "${GREEN}  Found: ${found}/${#SEEDS[@]} Q-tables${NC}"
if [ $missing -gt 0 ]; then
    echo -e "${YELLOW}  Missing: ${missing} (will be skipped in evaluation)${NC}"
fi
echo ""

###############################################################################
# STEP 3: Evaluate Q-tables under UB scenario
###############################################################################
if [ "$VIS_ONLY" = true ]; then
    echo -e "${CYAN}STEP 3: Evaluation — SKIPPED (--vis-only)${NC}"
    echo ""
else
    echo -e "${YELLOW}STEP 3: Evaluation (under UB scenario)${NC}"

    need_eval=0
    skip_eval=0
    for seed in "${SEEDS[@]}"; do
        if [ ! -f "${COLLECTED_DIR}/DQN_prod_transfer_2025_to_UB_seed${seed}.pkl" ]; then
            continue
        fi

        eval_csv="${COLLECTED_DIR}/DQN_prod_transfer_2025_to_UB_seed${seed}_eval.csv"
        eval_pkl="${COLLECTED_DIR}/DQN_prod_transfer_2025_to_UB_seed${seed}_eval.pkl"

        if [ "$FORCE" = true ]; then
            need_eval=$((need_eval + 1))
        elif [ -f "$eval_csv" ] && [ -f "$eval_pkl" ]; then
            skip_eval=$((skip_eval + 1))
        else
            need_eval=$((need_eval + 1))
        fi
    done

    echo "  Already evaluated: ${skip_eval}"
    echo "  Need evaluation:   ${need_eval}"

    if [ $need_eval -eq 0 ]; then
        echo -e "${GREEN}  All evaluations up to date. Skipping.${NC}"
        echo "  (Use --force to re-evaluate anyway)"
    else
        est_minutes=$(( need_eval * 2 ))
        echo ""
        echo -e "${YELLOW}  Evaluating ${need_eval} Q-tables (~${est_minutes} min)...${NC}"
        echo ""

        eval_flags=""
        if [ "$FORCE" = false ]; then
            eval_flags="--skip_existing"
        fi

        python transfer_evaluate.py \
            --collected_dir "${COLLECTED_DIR}/" \
            --eval_episodes ${EVAL_EPISODES} \
            --parity_episodes ${PARITY_EPISODES} \
            ${eval_flags}

        echo -e "${GREEN}  Evaluation complete.${NC}"
    fi
    echo ""
fi

###############################################################################
# STEP 4: Visualize transfer learning results
###############################################################################
echo -e "${YELLOW}STEP 4: Visualizing results${NC}"

python visualize_transfer.py \
    --collected_dir "${COLLECTED_DIR}/"

echo -e "${GREEN}  Done.${NC}"
echo ""

###############################################################################
# DONE
###############################################################################
echo -e "${BLUE}================================================================${NC}"
echo -e "${BLUE}  PIPELINE COMPLETE${NC}"
echo -e "${BLUE}================================================================${NC}"
echo ""
echo "  outputs_transfer/"
echo "  ├── figures/transfer/"
echo "  │   ├── transfer_policy_overview.png         (6-panel: heatmaps, boundary, line plots)"
echo "  │   ├── transfer_heatmap_parity_mac.png       (standalone parity x MAC heatmaps)"
echo "  │   ├── transfer_heatmap_mip_mac.png          (MIP x MAC heatmaps)"
echo "  │   ├── transfer_line_plots_all.png           (all 12 parities, healthy vs mastitis)"
echo "  │   ├── transfer_pregnancy_value.png          (new-pregnancy value vs MAC)"
echo "  │   ├── transfer_mastitis_cost.png            (mastitis cost vs MAC)"
echo "  │   └── transfer_training_curve.png           (full 1M-episode curve, Phase 1 + 2)"
echo "  └── tables/"
echo "      ├── table_transfer_summary.csv"
echo "      ├── table_transfer_culling_rates.csv"
echo "      ├── table_transfer_parity_distribution.csv"
echo "      ├── table_transfer_replacement_distribution.csv"
echo "      ├── table_transfer_per_parity_culling_breakdown.csv"
echo "      ├── table_pregnancy_value_transfer.csv"
echo "      └── table_mastitis_cost_transfer.csv"
echo ""
echo "  To add seed 456 later:"
echo "    1. Download DQN_prod_transfer_2025_to_UB_seed456_results.tar.gz"
echo "    2. Edit SEEDS=(42 123 456 789 1024) in this script"
echo "    3. Re-run: bash run_transfer_pipeline.sh . --re-extract"
echo ""
if [ "${skip_eval:-0}" -gt 0 ] && [ "$FORCE" = false ] && [ "$VIS_ONLY" = false ]; then
    echo -e "${CYAN}  NOTE: ${skip_eval} Q-tables used cached evaluations.${NC}"
fi
echo -e "${GREEN}  All done!${NC}"
echo ""
