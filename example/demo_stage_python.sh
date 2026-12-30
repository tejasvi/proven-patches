#!/bin/bash
# demo_stage_python.sh (a CPU machine with numpy): stage python of the tool's worked example (Qwen3-0.6B + M6 block 5)
T=~/tooldemo/tool
time bash $T/patch_prove.sh --stage python --work ~/tooldemo/work --name Qwen3_06B --block $T/example/m6_s05_luhn_block.json \
  --emb ~/tooldemo/in/embed.bin --veto $T/example/veto_qwen3_06b.txt --V 151936 --d 1024 --skip 151669 --eps 1 1000000 \
  --meta $T/example/meta_qwen3_06b.json --blk M6Luhn05
echo "exit $?" > ~/tooldemo/DEMO_A_STATUS
