#!/usr/bin/env bash
# Phase 6: tune the winning method. Each line is one sweep with different engine settings;
# compare the results with summarize.py <tag>. Edit METHOD and the list as needed.
#   METHOD=M2b ./tune_grid.sh
set -euo pipefail
source .venv/bin/activate
METHOD=${METHOD:-M2b}
VARIANT=${VARIANT:-bf16}
STAMP=$(date +%Y%m%d-%H%M)

run() {  # run <name> [--set k=v ...]
  local name=$1; shift
  # one failing setting (e.g. unsupported with this vLLM) must not stop the rest of the grid
  local rc=0
  python sweep.py --methods "$METHOD" --variant "$VARIANT" --tag "tune-$STAMP-$name" "$@" || rc=$?
  if [ "$rc" -gt 128 ]; then echo "sweep was stopped; stopping the grid"; exit "$rc"; fi
  [ "$rc" -eq 0 ] || echo "!! $name failed; see results/logs/tune-$STAMP-$name-*"
}

run base
run async          --set async_scheduling=true
run chunk8k        --set max_num_batched_tokens=8192
run chunk32k       --set max_num_batched_tokens=32768
run seqs512        --set max_num_seqs=512
run kvfp8          --set kv_cache_dtype=fp8                              # ~2x images cached, if this vLLM supports it on Ampere
run px640          --set 'mm_processor_kwargs={"max_pixels":409600}'     # ~400 image tokens
run px960          --set 'mm_processor_kwargs={"max_pixels":614400}'     # ~600 image tokens
# Speculative decoding (n-gram, no draft model). Expect little or no gain at peak load:
run ngram          --set 'speculative_config={"method":"ngram","num_speculative_tokens":3,"prompt_lookup_max":4}'

echo
for t in base async chunk8k chunk32k seqs512 kvfp8 px640 px960 ngram; do
  { python summarize.py "tune-$STAMP-$t" 2>/dev/null | grep -E "^Best:" || echo "no result"; } | sed "s/^/$t: /"
done
echo "Image-size settings change answers: re-run eval_quality.py with the same --set before adopting them."
