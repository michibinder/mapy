#!/bin/bash
# Submit the pmaputils nested-BC generator (boundary library + initial conditions) as a CPU batch job.
# usage: ./rnest_pmap.sh PARENT_SIM CHILD_SIM CUBE DT [options]
#   PARENT_SIM  parent run(s) below $SCRATCH_BASE whose cube_<CUBE>.nc is the source;
#               a restart chain is a comma-separated list in run order: A,A_r1
#   CHILD_SIM   child simulation; inputs go to $SCRATCH_BASE/<CHILD_SIM>/inputs/ :
#                 inputs/input_1.nc ... input_G.nc   boundary library (interior zeroed)
#                 inputs/ic/input_<g>_ic.nc          full initial conditions
#                 inputs/dummy/data_0.nc + config.yml   child grid template (run of the dummy job, must exist)
#                 inputs/child_block.txt             config block of the child (when --t0/--t1 given)
#   CUBE        cube index (cube_<CUBE>.nc)
#   DT          fixed global output cadence [s]
# options (any order after DT):
#   --anchor ISO     global grid anchor (default: first covered cube time). Give the same value on every
#                    regeneration, else the file numbering changes.
#   --t0 ISO --t1 ISO  restrict the library to a window; also the window of child_block.txt
#   --ic-at "ISO ISO"  times of the full initial-condition files (quote the list)
#   --config FILE    child config for the absorber geometry (default: inputs/dummy/config.yml)
#   --complevel N    zlib level (default 1)
#   --workers N      snapshot worker processes of the library (default 96, one Numba thread each)
#   the initial-condition files are few, so each gets its own worker and the node's CPUs as threads,
#   for the interpolation and for the compression (--write-threads)
#   any other option is passed on to `nesting library` and `nesting ic` unchanged
# env: PMAPUTILS_SRC=<checkout> puts that pmaputils in front of the installed one (testing a branch)

# --- site detection: Levante (DKRZ) vs JUPITER (JSC) -------------------------
if [ -d /e/project1/gwturb ]; then                      # JUPITER
    USER=binder5
    MAPY_ROOT=/e/project1/gwturb/binder5/mapy
    VENV=/e/project1/gwturb/binder5/venvs/post-venv
    SCRATCH_BASE=/e/scratch/gwturb/binder5
    SB_PARTITION=booster
    SB_ACCOUNT=gwturb
    SB_MODULES="module --force purge; module load Stages/2026 GCC/14.3.0 Python/3.13.5"
else                                                    # Levante
    USER=b309199
    MAPY_ROOT=/work/bd0620/$USER/mapy
    VENV=/home/b/$USER/venvs/post-venv
    SCRATCH_BASE=/scratch/b/$USER
    SB_PARTITION=compute
    SB_ACCOUNT=bd0620
    SB_MODULES=":"
fi
LOGDIR=$MAPY_ROOT/plot_logs
# -----------------------------------------------------------------------------

if [ "$#" -lt 4 ]; then
    sed -n 2,24p "$0" | sed 's/^# \{0,1\}//' >&2
    exit 1
fi
PARENT_SIM=$1; CHILD_SIM=$2; CUBE=$3; DT_S=$4; shift 4

ANCHOR=""; T0=""; T1=""; IC_AT=""; LB_CONFIG=""; COMPLEVEL=1; WORKERS=96; EXTRA=()
CPUS=128; MAX_IC_THREADS=32
while [ "$#" -gt 0 ]; do
    case "$1" in
        --anchor)    ANCHOR=$2; shift 2;;
        --t0)        T0=$2; shift 2;;
        --t1)        T1=$2; shift 2;;
        --ic-at)     IC_AT=$2; shift 2;;
        --config)    LB_CONFIG=$2; shift 2;;
        --complevel) COMPLEVEL=$2; shift 2;;
        --workers)   WORKERS=$2; shift 2;;
        *)           EXTRA+=("$1"); shift;;
    esac
done

CHILD_DIR=$SCRATCH_BASE/$CHILD_SIM
INPUTS=$CHILD_DIR/inputs
GRID=$INPUTS/dummy/data_0.nc
[ -n "$LB_CONFIG" ] || LB_CONFIG=$INPUTS/dummy/config.yml
[ -f "$GRID" ] || { echo "child grid template missing: $GRID" >&2; exit 1; }
[ -f "$LB_CONFIG" ] || { echo "child config missing: $LB_CONFIG" >&2; exit 1; }

SEGMENTS=""
for p in ${PARENT_SIM//,/ }; do
    c=$SCRATCH_BASE/$p/cube_${CUBE}.nc
    [ -f "$c" ] || { echo "cube missing: $c" >&2; exit 1; }
    SEGMENTS="$SEGMENTS $c"
done

COMMON="--segments$SEGMENTS --grid $GRID --dt $DT_S --complevel $COMPLEVEL --skip-existing"
[ -n "$ANCHOR" ] && COMMON="$COMMON --anchor $ANCHOR"
IC_WORKERS=$(echo $IC_AT | wc -w); [ "$IC_WORKERS" -gt "$WORKERS" ] && IC_WORKERS=$WORKERS; [ "$IC_WORKERS" -lt 1 ] && IC_WORKERS=1
IC_THREADS=$((CPUS / IC_WORKERS)); [ "$IC_THREADS" -gt "$MAX_IC_THREADS" ] && IC_THREADS=$MAX_IC_THREADS
WINDOW=""; [ -n "$T0" ] && WINDOW="--t0 $T0"; [ -n "$T1" ] && WINDOW="$WINDOW --t1 $T1"
PYPATH=""; [ -n "$PMAPUTILS_SRC" ] && PYPATH="export PYTHONPATH=$PMAPUTILS_SRC:\$PYTHONPATH"

mkdir -p "$LOGDIR" "$INPUTS"
lfs setstripe -c 4 -S 4M "$INPUTS" 2>/dev/null || true

sbatch <<SBATCH
#!/bin/bash
#SBATCH --job-name=nest_${CHILD_SIM}
#SBATCH --partition=$SB_PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=$CPUS
#SBATCH --mem=240G
#SBATCH --time=04:00:00
#SBATCH --account=$SB_ACCOUNT
#SBATCH --output=$LOGDIR/nest_${CHILD_SIM}_%j.out
#SBATCH --error=$LOGDIR/nest_${CHILD_SIM}_%j.out

set -e
$SB_MODULES
$PYPATH
export NUMBA_CACHE_DIR=$SCRATCH_BASE/.numba_cache
export PMAP_NESTING_CHUNK_X=\${PMAP_NESTING_CHUNK_X:-48}
mkdir -p \$NUMBA_CACHE_DIR
NEST="$VENV/bin/python -m pmaputils.preprocessing.nesting"

\$NEST library $COMMON --workers $WORKERS --numba-threads 1 --out $INPUTS --config $LB_CONFIG $WINDOW ${EXTRA[@]}
if [ -n "$IC_AT" ]; then
    \$NEST ic $COMMON --workers $IC_WORKERS --numba-threads $IC_THREADS --write-threads $IC_THREADS --out $INPUTS/ic --at $IC_AT ${EXTRA[@]}
fi
if [ -n "$T0" ] && [ -n "$T1" ]; then
    \$NEST report --dt $DT_S ${ANCHOR:+--anchor $ANCHOR} --t0 $T0 --t1 $T1 --library-dir $INPUTS --ic-dir $INPUTS/ic | tee $INPUTS/child_block.txt
fi
SBATCH
