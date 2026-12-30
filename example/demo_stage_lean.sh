#!/bin/bash
# demo_stage_lean.sh (the Lean machine): stage lean of the tool's worked example: build the library, the Qwen3-0.6B certificate and the block,
# then print the axioms (16 parallel Lean jobs)
export PATH=$HOME/.elan/toolchains/leanprover--lean4---v4.35.0-rc3/bin:$PATH
cd work/tooldemo || exit 2
time nice -n 5 bash tool/patch_prove.sh --stage lean --work work/tooldemo/work --name Qwen3_06B --blk M6Luhn05 --jobs 16 --mathlib ~/base_proj
echo "exit $?" > work/tooldemo/DEMO_B_STATUS
