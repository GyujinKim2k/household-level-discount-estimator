#!/usr/bin/env bash
# RESULTS 74: how much the headline population theta moves between training
# runs. The user, 2026-12-05: "yes, require the member check from now on" and
# "yes, set it up and show me the plan" (fit PSID couples' representative theta
# under the two near-reruns of v2_fresh_rop's recipe, and restate the comparison
# with Laibson et al.). No training: RESULTS 72's and 73's w07 ensembles differ
# from v2_fresh_rop in their configs only in the learning-rate floor and stop.
#   0. checks: members, configs, RESULTS 69's fit and cache, disk;
#   1. PSID couples under the two reruns (v2_fresh_rop's own is reused);
#   2. the population fit (laibson_comparison.py --refresh 4): RESULTS 69's 13
#      arms first, in its order (the bootstrap draws from one stream in list
#      order, so they reproduce from the cache), then the two reruns;
#   3. PSID couples under each member alone (15);
#   4. network_spread.py members: each member scores its ensemble's last
#      simulated point and stencil (cached simulations), one Newton step;
#   5. network_spread.py measures, then figure 185.
# Each stage appends to outputs/network_spread/STATUS; a failure writes FAILED
# and stops. Rerunning the same command resumes. RESULTS 69's, 72's and 73's
# outputs are read, never written; the fit's shared cache
# (outputs/laibson_comparison) gains the reruns' simulations and scorings.
#
# Launch:  nohup setsid ./scripts/run_network_spread.sh >> logs/network_spread.log 2>&1 < /dev/null &
# Smoke:   SMOKE=<dir> ./scripts/run_network_spread.sh   (the fit's cache linked in read-only
#          under the smoke directory, the fixed Jacobian (refresh 0), few PSID draws, two
#          members per ensemble with few draws; every stage)
set -uo pipefail
cd /home/household-level-discount-estimator
export PYTHONPATH=.:src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python
SMOKE=${SMOKE:-}
DATA=data/processed
COUPLES=$DATA/psid_x_comphs_couples.pt
REAL_V2=outputs/waves
REAL_COPIES=outputs/noise_copies
REAL_FRESH=outputs/fresh_noise
REAL_LAI=outputs/laibson_comparison
PLATEAU=outputs/lr_plateau
REF_RUN=$PLATEAU/v2_fresh_rop/w07
REF_PSID=$PLATEAU/v2_fresh_rop/psid_w07_couples
RERUNS="low_floor_w07 low_floor_p60_w07"

if [ -n "$SMOKE" ]; then
    ROOT=$SMOKE/outputs/network_spread; LAI=$SMOKE/laibson_cache; FIG=$SMOKE/figures
    LOGD=$SMOKE/logs; SEEDS="0 1"; DRAWS="--n_draws 500"; REFRESH=0
    MEMBER_EXTRA="--members s0 s1 --n_draws 200"
else
    ROOT=outputs/network_spread; LAI=$REAL_LAI; FIG=figures; LOGD=logs; SEEDS="0 1 2 3 4"
    DRAWS=""; REFRESH=4; MEMBER_EXTRA=""
fi
ST=$ROOT/STATUS
mkdir -p "$ROOT" "$FIG" "$LOGD"

status() { echo "$(date -u '+%F %T') $*" | tee -a "$ST"; }
fail() { status "FAILED $1"; exit 1; }
run() {   # run STAGE LOG command...
    local name=$1 log=$2; shift 2
    status "start $name"
    "$@" > "$LOGD/$log.log" 2>&1
    local rc=$?   # captured before anything else can reset it
    [ $rc -eq 0 ] || fail "$name (rc=$rc, see $LOGD/$log.log)"
    status "done $name"
}
run_of() {   # run_of ARM: its members' directory
    case $1 in
        v2_fresh_rop) echo "$REF_RUN" ;;
        low_floor_w07) echo "outputs/low_floor/w07" ;;
        low_floor_p60_w07) echo "outputs/low_floor_p60/w07" ;;
    esac
}
psid_of() {   # psid_of ARM: PSID couples under its ensemble
    case $1 in
        v2_fresh_rop) echo "$REF_PSID" ;;
        *) echo "$ROOT/$1/psid_w07_couples" ;;
    esac
}

# --- 0. checks -------------------------------------------------------------------
status "chain pid $$ (smoke: ${SMOKE:-no})"
[ -f "$COUPLES" ] || fail "missing $COUPLES"
for a in v2_fresh_rop $RERUNS; do
    for s in 0 1 2 3 4; do
        [ -f "$(run_of "$a")/s$s/posterior_7w.pt" ] || fail "missing $(run_of "$a")/s$s"
    done
done
[ -f "$REF_PSID/posterior_uncorrected.npz" ] || fail "missing $REF_PSID (RESULTS 69)"
[ -f "$PLATEAU/laibson_comparison.json" ] || fail "missing $PLATEAU/laibson_comparison.json"
[ -d "$REAL_LAI" ] || fail "missing $REAL_LAI"
avail=$(df --output=avail -k "$DATA" | tail -1)
[ "$avail" -ge $((512 * 1024)) ] || fail "disk: ${avail} kB free, need 0.5 GB"
run "configs" network_spread_check $PY scripts/network_spread.py check --root "$ROOT"
status "configs: $(cat "$LOGD/network_spread_check.log")"
if [ -n "$SMOKE" ]; then   # read-only links to the fit's cache
    mkdir -p "$LAI"
    for f in "$REAL_LAI"/*.npz; do ln -sf "$(realpath "$f")" "$LAI/$(basename "$f")"; done
fi

# --- 1. PSID couples under the two reruns -----------------------------------------
dirs_of() {   # dirs_of RUN SEEDS...: the member directories
    local r=$1; shift
    for s in "$@"; do printf ' %s/s%s' "$r" "$s"; done
}
for a in $RERUNS; do
    [ -f "$(psid_of "$a")/summary.json" ] || run "$a: PSID couples" "network_spread_${a}_psid" \
        $PY scripts/optionA.py psid --run_dirs $(dirs_of "$(run_of "$a")" 0 1 2 3 4) \
        --x "$COUPLES" --out "$(psid_of "$a")" $DRAWS
done

# --- 2. the population fit -----------------------------------------------------------
# RESULTS 69's arms first, in its order (run_lr_plateau.sh): they reproduce from the cache
[ -f "$ROOT/laibson_comparison.json" ] || run "population fit" network_spread_laibson \
    $PY scripts/laibson_comparison.py --arms --refresh "$REFRESH" --cache "$LAI" \
    --out "$ROOT/laibson_comparison.json" --figure "$ROOT/laibson_all_arms.png" \
    --arm v2_b010 outputs/optionA2v2_b010 outputs/psid_optionA2v2_b010_couples \
    --arm typical_b010 outputs/optionA2v2_b010_noise_typical outputs/psid_optionA2v2_b010_noise_typical_couples \
    --arm gross_b010 outputs/optionA2v2_b010_noise_gross outputs/psid_optionA2v2_b010_noise_gross_couples \
    --arm w07 "$REAL_V2/w07" "$REAL_V2/psid_w07_couples" \
    --arm v2_k8 "$REAL_COPIES/v2_k8/w07" "$REAL_COPIES/v2_k8/psid_w07_couples" \
    --arm v2_fresh "$REAL_FRESH/v2_fresh/w07" "$REAL_FRESH/v2_fresh/psid_w07_couples" \
    --arm file_k1 "$REAL_COPIES/file_k1/w07" "$REAL_COPIES/file_k1/psid_w07_couples" \
    --arm file_k8 "$REAL_COPIES/file_k8/w07" "$REAL_COPIES/file_k8/psid_w07_couples" \
    --arm file_fresh "$REAL_FRESH/file_fresh/w07" "$REAL_FRESH/file_fresh/psid_w07_couples" \
    --arm v2_k8_rop "$PLATEAU/v2_k8_rop/w07" "$PLATEAU/v2_k8_rop/psid_w07_couples" \
    --arm v2_fresh_rop "$PLATEAU/v2_fresh_rop/w07" "$PLATEAU/v2_fresh_rop/psid_w07_couples" \
    --arm file_k8_rop "$PLATEAU/file_k8_rop/w07" "$PLATEAU/file_k8_rop/psid_w07_couples" \
    --arm file_fresh_rop "$PLATEAU/file_fresh_rop/w07" "$PLATEAU/file_fresh_rop/psid_w07_couples" \
    --arm low_floor_w07 "$(run_of low_floor_w07)" "$(psid_of low_floor_w07)" \
    --arm low_floor_p60_w07 "$(run_of low_floor_p60_w07)" "$(psid_of low_floor_p60_w07)" \
    --title "PSID couples' representative θ at seven waves: RESULTS 69's arms and two reruns of v2_fresh_rop's recipe (RESULTS 72's and 73's w07; RESULTS 74)"

# --- 3. PSID couples under each member alone ------------------------------------------
for a in v2_fresh_rop $RERUNS; do
    for s in $SEEDS; do
        out=$ROOT/$a/psid_w07_couples_s$s
        [ -f "$out/summary.json" ] || run "$a s$s: PSID couples" "network_spread_${a}_s${s}_psid" \
            $PY scripts/optionA.py psid --run_dirs "$(run_of "$a")/s$s" --x "$COUPLES" \
            --out "$out" $DRAWS
    done
done

# --- 4. members, 5. measures and figure ------------------------------------------------
[ -f "$ROOT/members.json" ] || run "members" network_spread_members \
    $PY scripts/network_spread.py members --root "$ROOT" --cache "$LAI" $MEMBER_EXTRA
run "measures" network_spread_measures $PY scripts/network_spread.py measures --root "$ROOT"
run "figure" network_spread_figure $PY scripts/network_spread.py figures --root "$ROOT" \
    --fig "$FIG/185_network_spread.png"
status "DONE"
