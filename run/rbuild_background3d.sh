#!/bin/bash
# Submit build_background_3d.py (ERA5+JAWARA -> PMAP nest input files) as a CPU batch job.
# Config (OUTDIR, CORIOLIS_MODE, WRITE_RVAPOUR, blend, ...) is edited IN THE SCRIPT, not here.
# usage: ./rbuild_background3d.sh [RANGE]     RANGE = e.g. 0  or  1-8  (default: all N_FILES)

# --- site detection: Levante (DKRZ) vs JUPITER (JSC) -------------------------
if [ -d /e/project1/gwturb ]; then                      # JUPITER
    USER=binder5
    MAPY_ROOT=/e/project1/gwturb/binder5/mapy
    VENV=/e/project1/gwturb/binder5/venvs/post-venv
    SCRATCH_BASE=/e/scratch/gwturb/binder5
    SB_PARTITION=booster
    DEFAULT_CPUS=16
    SB_ACCOUNT=gwturb
    SB_MODULES="module --force purge; module load Stages/2026 GCC/14.3.0 Python/3.13.5"
else                                                    # Levante
    USER=b309199
    MAPY_ROOT=/work/bd0620/$USER/mapy
    VENV=/home/b/$USER/venvs/post-venv
    SCRATCH_BASE=/scratch/b/$USER
    SB_PARTITION=compute
    DEFAULT_CPUS=128
    SB_ACCOUNT=bd0620
    SB_MODULES=":"   # Levante post-venv (conda) is self-contained
fi
SRC=$MAPY_ROOT/src/envs-and-dems
LOGDIR=$MAPY_ROOT/plot_logs
# -----------------------------------------------------------------------------

RANGE=${1:-}

mkdir -p "$LOGDIR"

# Optional overrides, forwarded into the job so a VARIANT set can be generated without
# editing the CONFIG block in build_background_3d.py -- which matters when another session
# already has a generation job in flight against that same file.
#   BG3D_OUTDIR             output directory (default: the script's OUTDIR)
#   BG3D_STRATOPAUSE_DT_K   Gaussian stratopause sharpening amplitude, K (default 0 = off)
#   BG3D_STRATOPAUSE_Z0_M / _SIGMA_M   its centre and width (defaults 60e3 / 8e3)
#   BG3D_DEPENDENCY=<jobid[:jobid...]>  --dependency=afterok:...; use it to serialise
#                           generations -- two of these saturate the same Lustre bandwidth
#                           and each already writes 23 GB per file.
#   BG3D_JOBSUFFIX          appended to the job name, to tell concurrent variants apart
#   BG3D_SLIM (1)           1 = input_0 complete, input_1.. only the BC fields, zero outside the absorbers;
#                           all compressed. 0 = every file complete and uncompressed, as before
#   BG3D_CONFIG             the run's config file (absorber geometry), required with BG3D_SLIM=1
#   BG3D_WRITE_AMBIENT (0)  1 = also write uvelx_ambient, uvely_ambient (never into slim input_1..)
#   BG3D_COMPLEVEL (1), BG3D_CHUNK (64)    zlib level and horizontal chunk edge (chunks are whole columns)
BG3D_CPUS=${BG3D_CPUS:-$DEFAULT_CPUS}
BG3D_MEM=${BG3D_MEM:-240G}
BG3D_FILE_WORKERS=${BG3D_FILE_WORKERS:-1}
THREADS_PER_WORKER=$((BG3D_CPUS / BG3D_FILE_WORKERS))
BG3D_THREADS=${BG3D_THREADS:-$((THREADS_PER_WORKER > 42 ? 42 : THREADS_PER_WORKER))}
ENV_EXPORTS=""
for v in BG3D_ERA5_FILE BG3D_JAWARA_FILE BG3D_GRID_FILE BG3D_T0_UTC BG3D_N_FILES \
         BG3D_OUTDIR BG3D_BLEND_M BG3D_BLEND_M_WIND BG3D_PRESSURE_ANCHOR_M \
         BG3D_DT_BC_S BG3D_ANGLE0 BG3D_WORK_ZTOP BG3D_WRITE_RVAPOUR \
         BG3D_STRATOPAUSE_DT_K BG3D_STRATOPAUSE_Z0_M BG3D_STRATOPAUSE_SIGMA_M \
         BG3D_THREADS BG3D_FILE_WORKERS BG3D_SLIM BG3D_CONFIG BG3D_WRITE_AMBIENT \
         BG3D_COMPLEVEL BG3D_CHUNK; do
    if [ -n "${!v:-}" ]; then
        ENV_EXPORTS="${ENV_EXPORTS}export $v='${!v}'"$'\n'
        echo "  $v=${!v}"
    fi
done
if [ "${BG3D_SLIM:-1}" = 1 ] && [ ! -f "${BG3D_CONFIG:-}" ]; then
    echo "Error: BG3D_SLIM=1 needs BG3D_CONFIG, an existing run config file (got '${BG3D_CONFIG:-}')." >&2
    exit 1
fi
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
cd $SRC
$ENV_EXPORTS
$VENV/bin/python build_background_3d.py $RANGE
EOF
