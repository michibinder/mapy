#!/bin/bash
# Submit `python -m pmaputils.preprocessing.background build` (the 3D boundary input files of a PMAP run
# from a lower source, ERA5 or IFS, optionally an upper one, JAWARA or UA-ICON, above) as a CPU batch job, with the pmaputils of the post-venv.
# usage: BG3D_...=... ./rbuild_background3d.sh [RANGE]     RANGE = e.g. 0  or  1-8  (default: all files)
# Every BG3D_* variable of TABLE that is set becomes the option beside it (meaning and default:
# `python -m pmaputils.preprocessing.background build --help`); an unset one passes nothing.
#   required: BG3D_LOWER_FILE BG3D_GRID_FILE BG3D_OUTDIR BG3D_T0_UTC BG3D_N_FILES,
#             and BG3D_CONFIG (the run's config file) unless BG3D_SLIM=0, which needs BG3D_CONFIG or BG3D_ANGLE0
#   the Coriolis latitude and mode come from the run config (constants.angle0, model.beta_plane);
#   BG3D_ANGLE0 overrides the latitude
#   switches: BG3D_WRITE_AMBIENT=1, BG3D_WRITE_RVAPOUR=1, BG3D_SLIM=0 (every file complete and uncompressed)
#   BG3D_THREADS defaults to BG3D_CPUS / BG3D_FILE_WORKERS, at most 42
# job only:
#   BG3D_CPUS (128 Levante, 16 JUPITER), BG3D_MEM (240G)
#   BG3D_DEPENDENCY=<jobid[:jobid...]>  --dependency=afterok:...; serialises generations (two of them
#                           saturate the same Lustre bandwidth)
#   BG3D_JOBSUFFIX          appended to the job name, to tell concurrent variants apart
# log: mapy/plot_logs/bg3d_<RANGE>_<jobid>.out

# --- site detection: Levante (DKRZ) vs JUPITER (JSC) -------------------------
if [ -d /e/project1/gwturb ]; then                      # JUPITER
    USER=binder5
    MAPY_ROOT=/e/project1/gwturb/binder5/mapy
    VENV=/e/project1/gwturb/binder5/venvs/post-venv
    SB_PARTITION=booster
    DEFAULT_CPUS=16
    SB_ACCOUNT=gwturb
    SB_MODULES="module --force purge; module load Stages/2026 GCC/14.3.0 Python/3.13.5"
else                                                    # Levante
    USER=b309199
    MAPY_ROOT=/work/bd0620/$USER/mapy
    VENV=/home/b/$USER/venvs/post-venv
    SB_PARTITION=compute
    DEFAULT_CPUS=128
    SB_ACCOUNT=bd0620
    SB_MODULES=":"   # Levante post-venv (conda) is self-contained
fi
LOGDIR=$MAPY_ROOT/plot_logs
# -----------------------------------------------------------------------------

RANGE=${1:-}

TABLE=(
    BG3D_LOWER_FILE          --lower-file
    BG3D_UPPER_FILE          --upper-file
    BG3D_GRID_FILE           --grid-file
    BG3D_T0_UTC              --t0-utc
    BG3D_N_FILES             --n-files
    BG3D_OUTDIR              --outdir
    BG3D_BLEND_M             --blend-m
    BG3D_BLEND_M_WIND        --blend-m-wind
    BG3D_PRESSURE_ANCHOR_M   --pressure-anchor-m
    BG3D_DT_BC_S             --dt-bc-s
    BG3D_ANGLE0              --angle0
    BG3D_WORK_ZTOP           --work-ztop
    BG3D_WRITE_RVAPOUR       --write-rvapour
    BG3D_GAUSSIANS           --gaussians
    BG3D_STRATOPAUSE_DT_K    --stratopause-dt-k
    BG3D_STRATOPAUSE_Z0_M    --stratopause-z0-m
    BG3D_STRATOPAUSE_SIGMA_M --stratopause-sigma-m
    BG3D_THREADS             --threads
    BG3D_FILE_WORKERS        --file-workers
    BG3D_SLIM                --no-slim
    BG3D_CONFIG              --run-config
    BG3D_WRITE_AMBIENT       --write-ambient
    BG3D_COMPLEVEL           --complevel
    BG3D_CHUNK               --chunk-edge
)
SWITCHES=" --write-rvapour --no-slim --write-ambient "

mkdir -p "$LOGDIR"

for v in BG3D_LOWER_FILE BG3D_GRID_FILE BG3D_OUTDIR BG3D_T0_UTC BG3D_N_FILES; do
    if [ -z "${!v:-}" ]; then
        echo "Error: $v is required." >&2
        exit 1
    fi
done
if [ "${BG3D_SLIM:-1}" = 1 ] && [ ! -f "${BG3D_CONFIG:-}" ]; then
    echo "Error: BG3D_SLIM=1 needs BG3D_CONFIG, an existing run config file (got '${BG3D_CONFIG:-}')." >&2
    exit 1
fi
if [ -n "${BG3D_CONFIG:-}" ] && [ ! -f "$BG3D_CONFIG" ]; then
    echo "Error: BG3D_CONFIG '$BG3D_CONFIG' is not a file." >&2
    exit 1
fi
if [ "${BG3D_SLIM:-1}" = 0 ] && [ -z "${BG3D_CONFIG:-}" ] && [ -z "${BG3D_ANGLE0:-}" ]; then
    echo "Error: BG3D_SLIM=0 needs BG3D_CONFIG (Coriolis latitude and mode) or BG3D_ANGLE0." >&2
    exit 1
fi

BG3D_CPUS=${BG3D_CPUS:-$DEFAULT_CPUS}
BG3D_MEM=${BG3D_MEM:-240G}
THREADS_PER_WORKER=$((BG3D_CPUS / ${BG3D_FILE_WORKERS:-1}))
BG3D_THREADS=${BG3D_THREADS:-$((THREADS_PER_WORKER > 42 ? 42 : THREADS_PER_WORKER))}
ARGS=()
for ((i = 0; i < ${#TABLE[@]}; i += 2)); do
    v=${TABLE[i]}; option=${TABLE[i + 1]}; value=${!v:-}
    [ -n "$value" ] || continue
    echo "  $v=$value"
    if [[ "$SWITCHES" != *" $option "* ]]; then
        ARGS+=("$option=$value")
    elif [[ "$option" == --no-* ]]; then
        [ "$value" = 1 ] || ARGS+=("$option")
    else
        [ "$value" = 1 ] && ARGS+=("$option")
    fi
done
SB_DEPENDENCY=""
if [ -n "${BG3D_DEPENDENCY:-}" ]; then
    SB_DEPENDENCY="#SBATCH --dependency=afterok:${BG3D_DEPENDENCY}"
    echo "  waiting for job(s) ${BG3D_DEPENDENCY}"
fi

sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=bg3d_${RANGE:-all}${BG3D_JOBSUFFIX:-}
$SB_DEPENDENCY
#SBATCH --partition=$SB_PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=$BG3D_CPUS
#SBATCH --mem=$BG3D_MEM
#SBATCH --time=04:00:00
#SBATCH --account=$SB_ACCOUNT
#SBATCH --output=$LOGDIR/bg3d_${RANGE:-all}_%j.out
#SBATCH --error=$LOGDIR/bg3d_${RANGE:-all}_%j.out

set -e
$SB_MODULES
$VENV/bin/python -m pmaputils.preprocessing.background build $RANGE $(printf '%q ' "${ARGS[@]}")
EOF
