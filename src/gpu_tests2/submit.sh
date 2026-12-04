#!/bin/bash
# Отправка задания Slurm для программы gpu2 (C).
#   bash submit.sh                           — task.sbatch, обычное измерение (experiments/default.conf)
#   bash submit.sh task.sbatch host_proto    — эксперимент experiments/host_proto.conf
#   bash submit.sh --time=00:30:00 task.sbatch main

set -euo pipefail

cd "$(dirname "$0")"
source ./config.sh

[ $# -gt 0 ] || set -- task.sbatch

[ -x "./$GPU_BIN" ] || { echo "submit.sh: нет ./$GPU_BIN — сначала bash build/build.sh" >&2; exit 1; }
sbatch --partition="$PARTITION" "$@"
