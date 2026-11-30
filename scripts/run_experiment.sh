#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
case "${MODEL_VARIANT:-joint85}" in
  joint85) exec bash scripts/train_and_evaluate_joint.sh ;;
  original) exec bash scripts/train_and_evaluate.sh ;;
  *) echo 'MODEL_VARIANT must be original or joint85' >&2; exit 2 ;;
esac
