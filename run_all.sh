#!/usr/bin/env bash
# bash run_all.sh   (SMOKE=1 bash run_all.sh for the tiny smoke test). Resumable: finished steps leave ckpt/*.done
cd "$(dirname "$0")"
export RAMAN_ROOT=${RAMAN_ROOT:-/workspace/raman}
source "$RAMAN_ROOT/venv/bin/activate"
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
mkdir -p "$RAMAN_ROOT/logs"
for s in s1_public s2_pretrain s3_mydata s4_train s5_cv leak_check s6_tune s7_stats s8_explain s9_report; do
  echo "=== $s $(date +%T) ==="
  python $s.py 2>&1 | tee -a "$RAMAN_ROOT/logs/$s${SMOKE:+_smoke}.log"
  rc=${PIPESTATUS[0]}
  if [ "$rc" != "0" ]; then echo "FAILED $s (exit $rc)"; exit 1; fi
done
echo "ALL DONE $(date +%T)"
