#!/bin/bash
if [ -d /e/project1/gwturb ]; then
    USER=binder5
    MAPY_ROOT=/e/project1/gwturb/binder5/mapy
    VENV=/e/project1/gwturb/binder5/venvs/post-venv
    SB_PARTITION=booster
    SB_ACCOUNT=gwturb
    SB_MODULES="module --force purge; module load Stages/2026 GCC/14.3.0 Python/3.13.5"
else
    USER=b309199
    MAPY_ROOT=/work/bd0620/$USER/mapy
    VENV=/home/b/$USER/venvs/post-venv
    SB_PARTITION=compute
    SB_ACCOUNT=bd0620
    SB_MODULES=":"
fi
MAPY_SRC=$MAPY_ROOT/src
LOGDIR=$MAPY_ROOT/plot_logs

if [ "$#" -lt 1 ]; then
    echo "Usage: $0 SIMULATION [notest] [--region=KEY]" >&2
    exit 1
fi
SIM=$1
shift
ARGS="$*"
REGION=$(printf '%s\n' "$@" | sed -n 's/^--region=//p' | head -n 1)
NAME=inputlev_${SIM}${REGION:+_$REGION}

mkdir -p "$LOGDIR"

sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=$NAME
#SBATCH --partition=$SB_PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=240G
#SBATCH --time=02:00:00
#SBATCH --account=$SB_ACCOUNT
#SBATCH --output=$LOGDIR/${NAME}_%j.out
#SBATCH --error=$LOGDIR/${NAME}_%j.out

set -e
export HDF5_USE_FILE_LOCKING=FALSE
$SB_MODULES
cd $MAPY_SRC
SECONDS=0
$VENV/bin/python anim_input_levels.py $SIM $ARGS
echo "[i] wall \$SECONDS s"
EOF
