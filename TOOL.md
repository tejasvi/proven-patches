# Patch a language model with an added layer, and prove in Lean that nothing else changes

This folder holds what you need to take an added decoder layer (a "block") for a checkpoint and get a theorem, checked by Lean's
kernel, that the patched model leaves every logit of every text without a trigger token bit for bit unchanged. One script,
`patch_prove.sh`, runs the whole path:

table certificate of the checkpoint → BlockOK check of the block → Lean files → Lean build → axiom print

Worked example below: Qwen3-0.6B with the Luhn check-digit block that an agent wrote in the project's M6 experiment.

## What is proven, what is assumed, what is only tested

**Proven** by Lean's kernel. The axioms are exactly `propext`, `Classical.choice` and `Quot.sound`; there is no `sorry` and no
native code.
- The theorem is `Models.<NAME>.<BLK>.unchanged`.
- It covers the patched model: the block in front of layer 0, plus new input rows for the trigger tokens.
- For every sequence of ordinary tokens (no trigger token, length at most Tmax), every logit is bit for bit the same as in the
  original model.
- This holds whatever the remaining layers are, on every machine that meets contract v2 (`Kernel.Ok2`, a statement about how
  the hardware rounds) for these shapes.
- It needs two certificates:
  - the table certificate (`NetSem2.TableOK`): every ordinary token's embedding row passes the veto test with margin Kn/2^Ks;
  - the block certificate (`NetSem2.BlockOK`, decided by `decide +kernel` on the block's exact bit patterns).

**Assumed, not proven:** the theorem holds when these hold; the project tested them as stated.
- *Contract v2 on your hardware, for the added layers.* It was tested on NVIDIA A100 and L4 and on Intel Xeon (AMX), with
  torch 2.9.1 and, on GPUs, `torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False`. The flag can be
  set inside the added layers only (`lib/flagscope.py`, below). Records: the project's results/contract2 and
  results/contract3.
- *The checkpoint.* It must be the one whose bytes the certificate hashes; the sha256 values are in MANIFEST.txt and in the
  Lean file headers. Step 6 checks that the table inside the theorem has exactly those bytes.
- *(a) The original layers compute the same bits from the same rows in both runs.* The theorem treats everything after the
  embedding as one fixed function of the rows of one sequence, the same in the original and the patched run. In practice:
  - one sequence at a time;
  - the same software and settings in both runs;
  - deterministic kernels;
  - no fusion across the patch boundary: the added layer's output must enter layer 0 as ordinary rows.

  This was tested on transformers 5.27.1 (eager and sdpa attention) with torch 2.9.1. **vLLM 0.16 does not meet it**: its
  first-layer path and its fused add + RMSNorm compute different bits.
- *(b) No batched serving.* Continuous batching and MoE routing across the sequences of a batch are outside the guarantee:
  other sequences in the batch can change the bits.
- *(c) An untied output head.* If the checkpoint ties the output head to the embedding (Qwen3-0.6B does), untie it before
  writing the trigger rows. Otherwise the new input rows also change the output head. blockkit's `Patched` makes the copy.
- *(d) The trigger cannot be typed.* For three models the trigger token can be typed as its literal special-token string with
  Hugging Face's default tokenizer settings (`split_special_tokens=False`):
  - Llama 128002 = `<|reserved_special_token_0|>`;
  - Phi-4 100256 = `<|dummy_0|>`;
  - Mistral 20 = `<SPECIAL_20>`.

  A user's text that contains such a string contains the trigger. (The theorem is not broken: it simply does not speak of
  texts with a trigger.) Tokenize user text with `split_special_tokens=True`, or remove such strings first. Qwen3's trigger
  151669 is not in the tokenizer (its largest added id is 151668), so plain text cannot produce it. Check that a tokenizer
  shipped with a patch adds no string for the trigger.
- *(e) Tmax.* The longest text covered is the tested attention range: 40,960 positions with eager attention, 131,072 with
  sdpa.

**The GPU flag only inside the added layer (`lib/flagscope.py`).** Contract v2 is asked only of the added layers. The original
layers need only (a). So `allow_bf16_reduced_precision_reduction = False` can be set inside the added layers only, while the
original layers, and the stock model you compare with, keep torch's default (True on torch 2.9.1).

```python
import flagscope as FS                  # lib/flagscope.py (pure Python + torch, 40 lines)
# HF transformers 5.27.1, torch 2.9.1, attn_implementation="sdpa" (or "eager"), use_kernels=False, no torch.compile
hooks = FS.scope_flag([blk])            # blk = the added decoder layer; several: model.model.layers[:n_added]
# ... run the patched model; the original model and every original layer run with the stock default ...
FS.remove(hooks)
```

- **How it works.** `scope_flag` puts a forward pre-hook on each added layer, which saves the flag and sets it False, and a
  forward hook that restores it. `FS.watch(layers, name, stats)` records the flag at every layer call, so a test can show that
  the scoping held.
- **Evidence** (results/m3/FLAG_SCOPED.md, raw outputs in results/m3/flag_scoped/). With the flag scoped, the patched model was
  bit-identical to the STOCK model:
  - the M4(ii) Luhn block on Qwen3-0.6B: A100, 10,000 texts without the marker, 1.175e12 logits, 0 differ; L4, 3,000 texts,
    2.78e11 logits, 0 differ. The one-bit controls were detected, and 2,000 of 2,000 check digits were right;
  - the M3 block v3.1: 12,740 texts, 0 differ, on both GPUs.
- **Limits.** This was checked in HF transformers 5.27.1, torch 2.9.1, eager and sdpa attention, fixed batch shapes. There, no
  kernel spans the patch boundary: the residual add ends the last added layer, and the next layer starts with the eager RMSNorm
  (profiled). Stacks that fuse one layer's residual add with the next layer's norm (vLLM's `fused_add_rms_norm`),
  torch.compile, or CUDA graphs need their own check.
- **Alternative.** Setting the flag False for the whole process, in both the original and the patched run, is also covered.
  The original model then runs in a non-stock configuration.

**Only tested:** what the block does at its trigger, i.e. its behaviour.
- Self tests, behaviour tests and structured tests are tests, not proofs.
- An example of the gap: M6 request 8 (ISBN-10) scored 1000/1000 on random cases, yet it is wrong on 20 of its 10^9 inputs.
  The cause was a bug in the block kit, fixed in blockkit_v2 (see docs/BLOCKKIT.md).
- Silence does not depend on any of this.

## Contents

| path | what |
|---|---|
| `patch_prove.sh` | the driver (stages `python`, `lean`, or `all`) |
| `lib/gen_cert.py` | writes the table certificate of a checkpoint from its embedding bytes and a veto (needs numpy) |
| `lib/gen_block.py` | checks BlockOK for a block.json in exact whole-number arithmetic (the computation the kernel repeats) and writes its Lean files (pure Python) |
| `lib/npz_to_block.py` | turns a block stored as dense bf16 arrays (.npz) into block.json (needs numpy) |
| `lib/build2.py` | parallel Lean build following the import lines (pure Python) |
| `lib/extract_embed.py` | writes the raw bytes of `model.embed_tokens.weight` from a .safetensors file (pure Python) |
| `lib/blockkit_v2.py` | the kit for writing blocks for Qwen3-0.6B (docs/BLOCKKIT.md) |
| `lib/flagscope.py` | hooks that set the GPU precision flag False only inside the added layers (from the project's M3 work) |
| `lib/check_e_bytes.sh` | the E check: Lean evaluates the theorem's table and its bytes are hashed |
| `lib/make_versions.py` | rewrites VERSIONS.md (checksums of this folder) |
| `lean/NetSem`, `lean/NetSem2`, `lean/Cert` | the Lean library: 36 files, byte-identical to the sources that built every M6 proof |
| `lean/setup_mathlib.sh`, `lean/lake-manifest.json` | makes a Lake project with Mathlib at the exact version used; the dependency pins of the project's Lean machine |
| `docs/block_format.md` | the block.json format (version 1) |
| `docs/BLOCKKIT.md` | how to write a block with blockkit_v2; its limits |
| `example/` | inputs, scripts and logs of the worked example; `negative_test.sh` shows that a broken block is refused |
| `VERSIONS.md` | exact versions, and the sha256 of every file in this folder |

## Requirements (exact versions in VERSIONS.md)

**Lean side:**
- Lean 4.35.0-rc3 (commit 470d5ce1400764999581fd26d5d72b00d990b0f4).
- Mathlib at tag v4.35.0-rc3 (commit c55e6e786f49471c72fbddbec5415808896aec1e). `bash lean/setup_mathlib.sh DIR` installs
  both; it needs elan, git and internet. Then put the toolchain on PATH:
  `export PATH=$HOME/.elan/toolchains/leanprover--lean4---v4.35.0-rc3/bin:$PATH`.

**Python side:**
- Python 3 (tested: 3.12.3 for everything, 3.14.4 for the pure-Python scripts).
- numpy for gen_cert.py and npz_to_block.py (tested: 2.5.4).
- For blockkit_v2 only: torch 2.9.1, transformers 5.27.1, tokenizers 0.23.3, safetensors 0.8.0, sympy 1.14.0, scipy 1.18.1.

**Hardware:** CPU is enough for everything here. For Qwen3-0.6B the certificate takes about 1 minute, and the Lean build of
library + certificate + block takes 72 minutes with 16 parallel jobs on a shared, busy machine (1,187 chunk modules of about 54 s each, the block module 262 s; the time scales with the number of jobs; 1,228 modules).

## Use

```
bash patch_prove.sh --work DIR --name NAME --block BLOCK.json   (or --npz BLOCK.npz)
     --cert CERTDIR                                                                    # reuse a table certificate, or make one:
     --emb embed.bin --veto veto.txt --V N --d D --skip IDS --eps NUM DEN [--meta meta.json]
     [--blk Blk] [--jobs 16] [--stage all|python|lean] [--mathlib MATHLIB_PROJECT]
```

1. **Certificate.** Reuse one (`--cert`: a folder with P.lean, D*.lean, Table.lean, Main.lean, MANIFEST.txt), or make one with
   gen_cert.py. It needs:
   - the embedding bytes (`lib/extract_embed.py model.safetensors embed.bin`);
   - the veto: d integers, the `veto_int` line of a certificate's MANIFEST.txt;
   - the trigger token ids (`--skip`, not ordinary; their rows may change);
   - eps = rms_norm_eps as a fraction.
   gen_cert.py computes the largest margin Kn and stops unless every ordinary row passes ("ALL ROWS PASS").
2. **BlockOK check.** gen_block.py prints every clause that fails, or BLOCK PASSES with the smallest margins.
3. **Lean files.** `<BLK>.lean` holds the block as data and `theorem chk : Cert.blockChkB B ... = true := by decide +kernel`.
   `<BLK>Main.lean` holds `block_ok` (BlockOK via `Cert.blockOK_of_chk`) and `unchanged` (via `unchanged_of_ok` and the
   table certificate).
4. **Build.** build2.py compiles library + certificate + block; the last line of `DIR/lean/build/summary.txt` must be
   ALL OK.
5. **Axioms.** `#print axioms` of `block_ok` and `unchanged` must list exactly the standard three.
6. **E check.** Is the table inside the theorem the checkpoint's embedding? `lib/check_e_bytes.sh` lets Lean itself
   evaluate `Models.NAME.E` (`#eval`, compiled evaluation of the certificate's own chunk lists via `Cert.tblRow`). It writes
   every entry's two bytes, row by row, into a FIFO, and `sha256sum` hashes them. The sha256 must equal the embedding's:
   `--expect-embed`, by default the certificate's `embed_bytes_sha256`. Give the checkpoint tensor's own sha256 (printed by
   `lib/extract_embed.py`) to tie the theorem to the file you downloaded. The same Lean file proves that the evaluated
   expression is E's entries (`E_field`). Skip this step with `--no-echeck`.

The script ends with `PROVEN SILENT` or names the step that failed. Every step logs to `DIR/patch_prove.log`.

Use `--stage python` and `--stage lean` to run the two halves on different machines (copy `DIR/lean`). The worked example
did this, because its Lean machine has no numpy.

Vetoes and parameters of the checkpoints certified in the project (veto in each MANIFEST.txt):

| name | checkpoint | V | d | skip (trigger tokens) | eps |
|---|---|---|---|---|---|
| Qwen3_06B | Qwen/Qwen3-0.6B | 151936 | 1024 | 151669 | 1/1000000 |
| Qwen3_32B | Qwen/Qwen3-32B | 151936 | 5120 | 151669 | 1/1000000 |
| Qwen3_235B | Qwen/Qwen3-235B-A22B | 151936 | 4096 | 151669 | 1/1000000 |
| Llama33_70B | unsloth/Llama-3.3-70B-Instruct (a mirror of Meta's weights) | 128256 | 8192 | 128002 | 1/100000 |
| Mistral_Small_24B_U | mistralai/Mistral-Small-24B-Instruct-2501 | 131072 | 5120 | 20 and 1,001 never-trained rows | 1/100000 |
| Phi4 | microsoft/phi-4 | 100352 | 5120 | 100256 | 1/100000 |

## Worked example: Qwen3-0.6B and the M6 Luhn block

**Inputs:**
- `embed.bin`, the bytes of `model.embed_tokens.weight` of Qwen/Qwen3-0.6B at commit
  c1899de289a04d12100db370d81485cdf75e47ca, file model.safetensors (sha256 f47f7117...). Made with
  `python3 lib/extract_embed.py model.safetensors embed.bin`; the bytes hash to 8f29acf519434862...
- `example/veto_qwen3_06b.txt` (its int64 bytes hash to c44f6002...) and `example/meta_qwen3_06b.json`.
- `example/m6_s05_luhn_block.json`: block 5 of M6, "the Luhn check digit of the 15 digits before the marker", written by
  the agent (claude-opus-5-5) with the kit. In M6 it scored 1000/1000 in the behaviour test, all 136 reachable values of its
  sum were tested and found correct, and it was proven silent.

Commands (the two stages ran on two machines; on one machine drop `--stage` and give all arguments once):

```
bash patch_prove.sh --stage python --work work --name Qwen3_06B --blk M6Luhn05 \
     --block example/m6_s05_luhn_block.json --emb embed.bin --veto example/veto_qwen3_06b.txt \
     --V 151936 --d 1024 --skip 151669 --eps 1 1000000 --meta example/meta_qwen3_06b.json
bash patch_prove.sh --stage lean --work work --name Qwen3_06B --blk M6Luhn05 --jobs 16 --mathlib ~/base_proj
```

Output (`example/demo_*.log`; paths shortened):

```
[01:09:48Z] == stage python (tool tool, Python 3.12.3)
[01:09:48Z] 1. certificate: gen_cert.py (embedding 8f29acf519434862..., veto tool/example/veto_qwen3_06b.txt)
[01:11:01Z]    ALL ROWS PASS; 1187 chunks; embed_bytes_sha256 8f29acf519434862d95613b2b4f6b9d14933a5e4d16baebf8ac0b33b410acfb6 veto_int64_sha256 c44f6002321a4ed85903d647da724b3d4aec38d6eb04eb6cd3ce5eaa0e27f3bd Kn 511586613324640738390966 Ks 64 eps 1/1000000 
[01:11:01Z] 3. gen_block.py check: block 4b74365f5c1f7fbd...
[01:11:02Z]    BLOCK PASSES; smallest margins (needed / allowed): v 1, o 1.538, g 7.11e+12
[01:11:04Z] 4. wrote work/gen/Qwen3_06B/M6Luhn05.lean and M6Luhn05Main.lean
[01:11:05Z] 5. Lean folder work/lean: 1229 source files
[01:12:36Z] == stage lean
[01:12:36Z] 6. Lean (version 4.35.0-rc3, x86_64-unknown-linux-gnu, commit 470d5ce1400764999581fd26d5d72b00d990b0f4, Release); Mathlib c55e6e786f49471c72fbddbec5415808896aec1e
[01:12:36Z] 7. build2.py work/lean 16 NetSem NetSem2 Cert Models/Qwen3_06B
[02:24:41Z]    ALL OK:  4321 s in all, 1228 of 1228 modules have a compiled file
'Models.Qwen3_06B.M6Luhn05.block_ok' depends on axioms: [propext, Classical.choice, Quot.sound]
'Models.Qwen3_06B.M6Luhn05.unchanged' depends on axioms: [propext, Classical.choice, Quot.sound]
[02:24:46Z] PROVEN SILENT: Models.Qwen3_06B.M6Luhn05.unchanged (axioms [propext, Classical.choice, Quot.sound]): on every sequence of ordinary tokens the patched model gives every logit
[02:24:46Z]    bit for bit as the original, on every machine that meets contract v2 (Kernel.Ok2) for these shapes. Behaviour at the trigger is NOT proven.
```

Step 8 (the E check) was added to the tool after this run. So the stage lean was run once more, with the current tool and
`--expect-embed 8f29acf519434862d95613b2b4f6b9d14933a5e4d16baebf8ac0b33b410acfb6` (the sha256 of the embedding bytes inside the
checkpoint file). The script is `example/demo_stage_lean_e.sh`. Nothing was compiled again, and the run now ends with step 8
(`example/demo_stage_lean_e.out`, paths shortened):

```
[12:14:28Z] == stage lean
[12:14:28Z] 6. Lean (version 4.35.0-rc3, x86_64-unknown-linux-gnu, commit 470d5ce1400764999581fd26d5d72b00d990b0f4, Release); Mathlib c55e6e786f49471c72fbddbec5415808896aec1e
[12:14:28Z] 7. build2.py work/tooldemo/work/lean 16 NetSem NetSem2 Cert Models/Qwen3_06B
[12:14:37Z]    ALL OK:  1 s in all, 1228 of 1228 modules have a compiled file
'Models.Qwen3_06B.M6Luhn05.block_ok' depends on axioms: [propext, Classical.choice, Quot.sound]
'Models.Qwen3_06B.M6Luhn05.unchanged' depends on axioms: [propext, Classical.choice, Quot.sound]
[12:14:50Z] 8. E check: Lean evaluates the table E of Models.Qwen3_06B (Cert.tblRow over the chunk lists) and hashes its bytes; expected 8f29acf519434862d95613b2b4f6b9d14933a5e4d16baebf8ac0b33b410acfb6
[12:17:53Z]    E BYTES MATCH 8f29acf519434862d95613b2b4f6b9d14933a5e4d16baebf8ac0b33b410acfb6
[12:17:53Z] PROVEN SILENT: Models.Qwen3_06B.M6Luhn05.unchanged (axioms [propext, Classical.choice, Quot.sound]): on every sequence of ordinary tokens the patched model gives every logit
[12:17:53Z]    bit for bit as the original, on every machine that meets contract v2 (Kernel.Ok2) for these shapes. Behaviour at the trigger is NOT proven.
```

**Checks done on this run:**
- The certificate made by gen_cert.py is byte-identical to the project's certificate Models.Qwen3_06B (P.lean, Main.lean,
  MANIFEST.txt, Table.lean and all 1,187 chunk files).
- The theorem printed is the one M6 reports for this block.
- Step 8: Lean evaluated the table E of this certificate: 151,936 rows x 1,024 entries, which is 311,164,928 bytes. The bytes
  hash to the sha256 of the embedding bytes in the checkpoint file. It took one Lean process 183 s
  (`example/demo_echeck_CheckE_Qwen3_06B.lean` and `.out`).
- `example/negative_test.sh CERTDIR` sets one entry of output row 7 to 2.0. The script then stops at step 3 with
  `FAIL o row 7: 10 beta sum|o| + 2^-50 above thr/1024` and exit code 1 (`example/negative_test.log`): a block that breaks
  BlockOK does not get a theorem.
- Logs of both stages are in `example/demo_*.log`, `demo_axioms.txt` and `demo_build_summary.txt`. The step-8 run is in
  `example/demo_stage_lean_e.out`. Home paths are shortened to `~`.

## Limits
- Silence is proven relative to contract v2 and to the assumptions (a)-(e) above. Whether your hardware and serving stack
  meet them is tested, not proven. vLLM 0.16 and batched serving do not meet them.
- `unchanged` speaks of ordinary tokens only. Texts that contain a trigger token are where the block acts; nothing is proven
  about them.
- The kit and the certificates here are for the checkpoints above. A new checkpoint needs its own veto: the project found
  them by search (M1). The tool checks a veto, it does not find one.
- No new mathematics is in this folder. It packages the project's generators, its Lean library and its kit as they were used.
