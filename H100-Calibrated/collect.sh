#!/usr/bin/env bash
# Run on the local server: bash collect.sh PORT root@HOST [IDENTITY_FILE]
set -euo pipefail
cd "$(dirname "$0")"
archive=h100-full.tar.gz
if [[ ${1:-} == --cpasync || ${1:-} == --groups ]]; then
    archive=h100-${1#--}.tar.gz
    shift
fi
if [[ $# -lt 2 || $# -gt 3 || ! $1 =~ ^[0-9]+$ || $2 == -* ]]; then
    echo 'Usage: bash collect.sh [--cpasync|--groups] PORT root@HOST [IDENTITY_FILE]' >&2
    exit 2
fi
[[ -s $archive ]] || { echo 'Build the full bundle locally first' >&2; exit 1; }
dest=$(mktemp -d "$PWD/hardware-XXXXXXXX")
echo "Local output: $dest"
# One connection. Only the prepared executables, CUDA runtime and collector
# travel to the GPU. Stream just the logs and measurements back via stdout.
rc=0
ssh -T -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=12 -o IdentitiesOnly=yes \
    -i "${3:-$HOME/.ssh/id_ed25519_vastai}" -p "$1" "$2" 'set -eu
    work=$(mktemp -d /tmp/h100.XXXXXXXX)
    echo "Remote output: $work/h100" >&2
    cd "$work"
    tar xzf -
    cd h100
    rc=0
    python3 -u hardware.py >collection.log 2>&1 || rc=$?
    tail -n 3 collection.log >&2
    if [ "$rc" -ne 0 ]; then
        for f in device.txt hardware.csv clocks.csv; do [ -e "$f" ] || touch "$f"; done
    fi
    tar czf - jobs.json SHA256SUMS device.txt hardware.csv clocks.csv ./*.log
    exit "$rc"' < "$archive" | tar xzf - -C "$dest" || rc=$?
if [[ $rc -ne 0 ]]; then
    echo "Collection incomplete (rc=$rc); logs are in $dest" >&2
    exit "$rc"
fi
python3 operator/hardware.py --verify "$archive" "$dest"
echo "Measurements returned to $dest/hardware.csv"
