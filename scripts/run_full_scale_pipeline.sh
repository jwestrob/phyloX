#!/bin/bash
# Full pipeline: compute marginals for new families, then run triple benchmark.
# Run this after prepare_scale_benchmark.py has finished.
set -e

echo "=== Step 1: Compute marginals for all prepared families ==="
PYTHONPATH=src python scripts/compute_marginals_scale.py --device mps

echo ""
echo "=== Step 2: Rebuild ESM-20 mixture model with expanded family set ==="
PYTHONPATH=src python scripts/build_esm2_mixture.py --k 20 --output data/ensembl_compara/esm_mixture.nex

echo ""
echo "=== Step 3: Run triple benchmark across all size scales ==="
PYTHONPATH=src python scripts/iqtree_triple_benchmark_scale.py

echo ""
echo "=== Pipeline complete ==="
