#!/bin/bash

if [ -d /e/project1/gwturb ]; then
    USER=binder5
    MAPY_ROOT=/e/project1/gwturb/binder5/mapy
    VENV=/e/project1/gwturb/binder5/venvs/post-venv
    SCRATCH_BASE=/e/scratch/gwturb/binder5
    SB_PARTITION=booster
    SB_ACCOUNT=gwturb
    SB_MODULES="module --force purge; module load Stages/2026 GCC/14.3.0 Python/3.13.5"
else
    USER=b309199
    MAPY_ROOT=/work/bd0620/$USER/mapy
    VENV=/home/b/$USER/venvs/post-venv
    SCRATCH_BASE=/scratch/b/$USER
    SB_PARTITION=compute
    SB_ACCOUNT=bd0620
    SB_MODULES=":"
fi
MAPY_SRC=$MAPY_ROOT/src
PLOT_VENV=$VENV
LOGDIR=$MAPY_ROOT/plot_logs

if [ "$#" -lt 1 ]; then
    echo "Usage: $0 SIMULATION [notest] [--time=HH:MM] [--layer=KM] [--region=KEY] [--oh-cmap=NAME] [--wind-cmap=NAME] [--figure=virtual_airglow_alima_overview|airglow_slice_comparison|virtual_airglow_cameras] [--flight=WGnn] [--weighting=side|vertical|los] [--weather[=e|d]]" >&2
    exit 1
fi
SIM=$1
shift
EXTRA_ARGS="$*"
NAME=airglow_${SIM}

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
$SB_MODULES
cd $MAPY_SRC
$PLOT_VENV/bin/python virtual_airglow_alima.py $SIM $EXTRA_ARGS
EOF
