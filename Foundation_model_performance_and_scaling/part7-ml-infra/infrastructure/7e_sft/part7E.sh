#!/usr/bin/env bash
# Usage: part7E.sh check | prepare [options] | train --check[-config] --bundle PATH
# Checkpoint: part7E.sh checkpoint verify --checkpoint PATH (transfers: --help)
# Native --cloud is an internal helper; image/recovery/E2E acceptance is pending.
set -euo pipefail
part7_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
case "${1:---help}" in
  check|prepare)
    exec "${PART7_PYTHON:-python3}" "$part7_root/infrastructure/7e_sft/prepare.py" "$@"
    ;;
  render)
    shift
    cd "$part7_root"
    exec "${PART7_PYTHON:-python3}" -m infrastructure.7e_sft.render "$@"
    ;;
  runtime)
    shift
    # Same interpreter and checkout as the candidate 7C training image.
    cd "$part7_root"
    exec "${PART7_PYTHON:-$part7_root/.venv-7a/bin/python}" -m infrastructure.7e_sft.runtime_check "$@"
    ;;
  checkpoint)
    shift
    part7_python="${PART7_PYTHON:-python3}"
    for part7_arg in "$@"; do
      if [[ "$part7_arg" == --cloud && -z "${PART7_PYTHON:-}" ]]; then
        part7_python="$part7_root/.venv-7a/bin/python"
      fi
    done
    exec "$part7_python" "$part7_root/infrastructure/7e_sft/checkpoint.py" "$@"
    ;;
  train)
    shift
    part7_python="${PART7_PYTHON:-python3}"
    for part7_arg in "$@"; do
      if [[ "$part7_arg" == --cloud && -z "${PART7_PYTHON:-}" ]]; then
        part7_python="$part7_root/.venv-7a/bin/python"
      fi
    done
    exec "$part7_python" "$part7_root/infrastructure/7e_sft/run_7e.py" "$@"
    ;;
  --help)
    echo 'part7E.sh check | prepare [options] | train --check --bundle PATH'
    echo 'train --check-config --bundle PATH --verl-source SOURCE uses CPU Hydra only.'
    echo 'render --help renders a digest-pinned native SFT RayJob; no submission.'
    echo 'runtime [--verl-source SOURCE] checks the candidate cloud image without loading models.'
    echo 'checkpoint verify --checkpoint PATH; upload/restore require --cloud and private --repo.'
    echo 'Native train --cloud is internal; complete image/recovery/E2E before provisioning.'
    ;;
  *) echo 'Unknown action; use --help.' >&2; exit 2 ;;
esac
