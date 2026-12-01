#!/bin/bash
# Download monthly JAWARA reanalysis files (assimilation stream, 1-hourly) from
# jawara.nipr.ac.jp via its session API.
#
# The site has no token API; downloads need a logged-in session cookie. Login is a
# plain form POST (userid/password -> cookie), after which the per-month file URLs
# https://jawara.nipr.ac.jp/api/jawara/p/stream<S>/<YYYYMM>/asm/<VAR><YYMM>.nc
# are directly fetchable. The stream tag (stream3 / stream3.1 / stream3.2 changes
# over the record) is parsed live from each month's download page, so no stream
# table is hardcoded.
#
# usage:
#   JAWARA_USER=... JAWARA_PASS=... \
#     bash download_jawara.sh YYYYMM_START YYYYMM_END [OUTDIR] [VARS]
#
#   OUTDIR: default $ROOT/data/jawara/raw (site-aware Levante/Jupiter)
#   VARS: comma-separated list of variable prefixes, default "U,V,T,Z"
#         (Z is needed for the altitude grid in extract_jawara_region.py)
#   e.g.  bash download_jawara.sh 201601 202603
#
# Existing complete files are skipped; interrupted downloads resume (curl -C -).
set -euo pipefail

BASE="https://jawara.nipr.ac.jp"
STALL_BYTES_PER_S=10240
STALL_S=300
MAX_TRIES=20
RETRY_WAIT_S=120
LOGIN_URL="$BASE/_server?id=src_lib_common_lib_actions_ts--login_action&name=%2Fhome%2Fjawara%2Fsrc%2Flib%2Fcommon_lib_actions.ts%3Ftsr-directive-use-server%3D"

if [ -d /e/project1/gwturb ]; then
    ROOT=/e/project1/gwturb/binder5
else
    ROOT=/work/bd0620/b309199
fi

START=${1:?usage: download_jawara.sh YYYYMM_START YYYYMM_END [OUTDIR] [VARS]}
END=${2:?}
OUTDIR=${3:-$ROOT/data/jawara/raw}
VARS=${4:-U,V,T,Z}

: "${JAWARA_USER:?set JAWARA_USER}" "${JAWARA_PASS:?set JAWARA_PASS}"

mkdir -p "$OUTDIR"
JAR=$(mktemp)
trap 'rm -f "$JAR"' EXIT

login() {
    curl -sS -m 60 -c "$JAR" -o /dev/null \
        --data-urlencode "userid=$JAWARA_USER" \
        --data-urlencode "password@"<(printf '%s' "$JAWARA_PASS") \
        "$LOGIN_URL" || return 1
    grep -qE '^#HttpOnly_|^[^#]' "$JAR"
}

list_month() {
    page=$(curl -fsS -m 60 -b "$JAR" "$BASE/download/$y/$m/")
}

keep_netcdf_part() {
    case "$(head -c 4 "$out.part" | od -An -c | tr -d ' \n')" in
        CDF00[125]|211HDF) return 0 ;;
    esac
    echo "$out.part is not netCDF (got $(head -c 200 "$out.part" | tr -d '\0')) -- moved to $out.rejected" >&2
    mv "$out.part" "$out.rejected"
    return 1
}

fetch() {
    login || return 1
    if [ -s "$out.part" ]; then keep_netcdf_part || true; fi
    curl -fSL -b "$JAR" -C - --speed-limit "$STALL_BYTES_PER_S" --speed-time "$STALL_S" \
        -o "$out.part" "$BASE/api/jawara/$fname" || return 1
    keep_netcdf_part
}

retry() {
    local what=$1 tries=1
    shift
    until "$@"; do
        if [ "$tries" -ge "$MAX_TRIES" ]; then
            echo "ERROR: $what: giving up after $tries attempts, rerun to resume" >&2
            exit 1
        fi
        echo "$(date '+%F %T') $what: attempt $tries failed or stalled -- next attempt in ${RETRY_WAIT_S}s"
        tries=$((tries + 1))
        sleep "$RETRY_WAIT_S"
    done
}

if ! login; then
    echo "ERROR: login failed: no session cookie (wrong credentials, or the server is down)" >&2
    exit 1
fi

ym=$START
while [ "$ym" -le "$END" ]; do
    y=${ym:0:4}; m=$((10#${ym:4:2}))
    retry "$ym file list" list_month
    IFS=',' read -ra vlist <<< "$VARS"
    for v in "${vlist[@]}"; do
        fname=$(grep -oE "p/stream[0-9.]+/$ym/asm/$v[0-9]{4}\.nc" <<< "$page" | head -1 || true)
        if [ -z "$fname" ]; then
            echo "$ym $v: not listed on $BASE/download/$y/$m/ (month not published?) -- skipping"
            continue
        fi
        out="$OUTDIR/$(basename "$fname")"
        if [ -s "$out" ]; then
            echo "$ym $v: $out exists -- skipping"
            continue
        fi
        echo "$ym $v: downloading $fname"
        retry "$ym $v" fetch
        mv "$out.part" "$out"
    done
    if [ "$m" -eq 12 ]; then ym=$(( (y+1)*100 + 1 )); else ym=$((ym + 1)); fi
done
echo "done."
