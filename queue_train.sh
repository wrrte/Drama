#!/usr/bin/env bash
set -euo pipefail

if (( $# < 1 )); then
    echo "Usage: bash queue_train.sh GPU [--once | --max-jobs N]" >&2
    exit 2
fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exec python -u queue_train.py worker "$@"
