#!/usr/bin/env bash
set -euo pipefail
: "${CHECKPOINT:?Set CHECKPOINT to your saved model weights}"
: "${AUDIT_OUT:?Set AUDIT_OUT to a fresh directory}"
: "${REPAIR_OUT:?Set REPAIR_OUT to a separate fresh directory}"
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/.."
# Fail before expensive inference if the repair directory is already occupied.
"${PYTHON_BIN:-python}" - "$REPAIR_OUT" "$AUDIT_OUT" <<'PY'
from pathlib import Path
import sys
out, audit = (Path(p).resolve() for p in sys.argv[1:])
if out == audit:
    raise SystemExit('REPAIR_OUT must differ from AUDIT_OUT')
if out.exists() and (not out.is_dir() or any(out.iterdir())):
    raise SystemExit('REPAIR_OUT must be new or empty')
PY
bash scripts/audit_model.sh
"${PYTHON_BIN:-python}" -m brickbybrick.common.shrink_bricks \
  --audit-dir "$AUDIT_OUT" --out "$REPAIR_OUT" \
  --priority "${SHRINK_PRIORITY:-votes}" \
  --anchor-mode "${ANCHOR_MODE:-contained}" \
  --on-unfit "${ON_UNFIT:-drop}" "$@"
