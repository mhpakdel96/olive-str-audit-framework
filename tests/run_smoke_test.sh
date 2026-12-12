#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [ -n "${PYTHON:-}" ]; then
  PY="$PYTHON"
elif [ -x "/cfs/earth/scratch/xpkk/tools/bin/python3" ]; then
  PY="/cfs/earth/scratch/xpkk/tools/bin/python3"
else
  PY="python3"
fi

echo "=== [1/2] Generating Toy Dataset ==="
"$PY" "$ROOT/toy_data/generate_toy_data.py"

echo "=== [2/2] Running Uniform STR-GWAS Auditing Framework on Toy Data ==="
"$PY" "$ROOT/workflow/str_gwas_audit_framework.py" \
  --str-geno "$ROOT/toy_data/toy_str_geno.csv" \
  --str-dp   "$ROOT/toy_data/toy_str_dp.csv" \
  --str-info "$ROOT/toy_data/toy_str_info.csv" \
  --snp-geno "$ROOT/toy_data/toy_snp_geno.csv" \
  --snp-info "$ROOT/toy_data/toy_snp_info.csv" \
  --pheno    "$ROOT/toy_data/toy_pheno.csv" \
  --out-dir  "$ROOT/toy_output" \
  --gp-repeats 5

echo "=== SMOKE TEST PASSED ==="
