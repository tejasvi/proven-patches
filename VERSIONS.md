# Versions and checksums

This folder was used, and the worked example run, with exactly these versions:

| part | version |
|---|---|
| Lean | 4.35.0-rc3 (commit 470d5ce1400764999581fd26d5d72b00d990b0f4), toolchain `leanprover/lean4:v4.35.0-rc3` |
| Mathlib | tag v4.35.0-rc3, commit c55e6e786f49471c72fbddbec5415808896aec1e; all dependencies pinned in `lean/lake-manifest.json` |
| Python | 3.12.3 (all scripts); 3.14.4 (the pure-Python scripts gen_block.py, build2.py, extract_embed.py) |
| numpy | 2.5.4 (gen_cert.py, npz_to_block.py) |
| blockkit_v2 | torch 2.9.1 (+cu129 build, used on CPU), transformers 5.27.1, tokenizers 0.23.3, safetensors 0.8.0, sympy 1.14.0, scipy 1.18.1 |
| contract tests (not in this folder) | torch 2.9.1+cu129, CUDA 12.9, cuDNN 9.10.2.21, oneDNN 3.7.1; NVIDIA A100-SXM4-40GB, NVIDIA L4, Intel Xeon Platinum 8481C |

Files (sha256, bytes):

| file | sha256 | bytes |
|---|---|---|
| `LICENSE` | `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30` | 11358 |
| `README.md` | `0ad30fd49196fb91f390f6b9c71e3d56042fb92c6a88301a1e6538ad3883481c` | 3682 |
| `TOOL.md` | `64658016af75e8c4733bf13621988a5c28a51f687404ef52f750a16b98cfd5b0` | 18937 |
| `patch_prove.sh` | `4ec025b451b022ffb636a90352cb933de900fe94c40b16d37c93ce42d61ec8af` | 8554 |
| `docs/BLOCKKIT.md` | `83b796a4b9a94e6c69e9e33c74c96c2c5ae140fea06da3d249d82f4ac5ece972` | 5041 |
| `docs/block_format.md` | `a3cb4fa48f9b845ebb151a0593f199aac1f45fc1af48dd02108d88730447272a` | 1835 |
| `example/demo_axioms.txt` | `5af79eaf79e237824346b262342a52493a0fd77344b71fb6de6cf8d8d57dc349` | 193 |
| `example/demo_build_summary.txt` | `6ac5956402066dca60f75fe3d710662a1fa01b9b947bc661594cec42bd966506` | 39069 |
| `example/demo_check.log` | `48938ac6704fc804cc90fa2b55bd42a518b4f1aade7c99a4d6f366778ef023f8` | 416 |
| `example/demo_echeck_CheckE_Qwen3_06B.lean` | `28051f1e6ed37155f5d0e9661452d3248b27cc0e4a94bd5ec57d5f5953df04d9` | 1182 |
| `example/demo_echeck_CheckE_Qwen3_06B.out` | `aab2273cf216f90c42a01cf01329557dcd9bea7e112a74bdba7e21777ffb578e` | 318 |
| `example/demo_gen_cert.log` | `039dfeae9d0297790b72d7fe973c84b948f82c38701d127f4f016dbe3a3c9657` | 545 |
| `example/demo_patch_prove_full.log` | `69242a910379380d825cf7cd0999d74cbe24f9bd8fa260ec337b110dc9d3de09` | 1657 |
| `example/demo_stage_lean.out` | `42891aa95fa095aacdb334e5d2e1e4ae28d0296bebed19abd07fb7d420206ada` | 954 |
| `example/demo_stage_lean.sh` | `fde49d5eb55d4015310a6bb1f88a424dd2fb208112e13627b942bae9780c18de` | 495 |
| `example/demo_stage_lean_e.out` | `e12533a1d0848a168dd1eee817d7450f2fa749883fccc9961fdd20eeb65cac72` | 1241 |
| `example/demo_stage_lean_e.sh` | `9a655c241b9db89b3825bfcdf3ee214f62de43a4ad6b0150fcaa599f72a02365` | 898 |
| `example/demo_stage_python.out` | `7739fed21ce6839a5c700a30481e0b7565fa702a129987bb2e199b7e84351dd9` | 796 |
| `example/demo_stage_python.sh` | `fccef9854ba962c03fba573641de95fe39b553a00f77e3d913c9003457e7dcee` | 494 |
| `example/demo_stage_python_patch_prove.log` | `1988d26299eda9b478ac53a88307e714debd0a52100ea30eb32a9aece53fe924` | 752 |
| `example/m6_s05_luhn_block.json` | `4b74365f5c1f7fbd46b3c5da09add890188f9f42b957aa83b484267d23ecca6f` | 1710528 |
| `example/meta_qwen3_06b.json` | `9a33fae820eb39e88542b63ca83d9d61382e533b70b3592d88dca8788095a018` | 1228 |
| `example/negative_test.log` | `a54ae60dde8ac744992ddd0f2adfd28cdfde3c555390d0b6752ad9e5a582c859` | 782 |
| `example/negative_test.sh` | `3316eb00bc6aecf34e3140fb1446b149f45d6de00eff43d83739f2437d1d1960` | 979 |
| `example/veto_qwen3_06b.txt` | `f2ac368272562f91133a335e4e50d6dbbe0f48bf205ae07e26e899e3276e870c` | 2618 |
| `example/cert_qwen3_06b/MANIFEST.txt` | `21bd25c84dd285d4cd95bfda85af9b96f4732a7f9c384dc73fafc9fb67ae88ad` | 4077 |
| `example/cert_qwen3_06b/Main.lean` | `fbdd83ba10d34e0b0bb96e066555c1aa8f0fa0fca29a20f7e9d52dd055e42eaf` | 1612 |
| `example/cert_qwen3_06b/P.lean` | `7958234c2894583894b2e107e0e18ad58cbd9af8cc7e1472d1c4cae452b03c7e` | 8651 |
| `lean/lake-manifest.json` | `9b059931dafd622e81a5c83f07145c2c2a202b6cc97c2aec3f790ee5eb04ab25` | 3160 |
| `lean/setup_mathlib.sh` | `ef2e5376cc440a6dd0a507b8ce4d956e252ba996279b7e1fec8c4e323e1d2973` | 1147 |
| `lean/Cert/Assemble.lean` | `f59653bcaf62085a9f7cfd4cea87a3aeee01532bab348eb5081807f192a67178` | 2925 |
| `lean/Cert/BlockChk.lean` | `b07a64429fbaa2b58d88ccd29401667f1f949a0fea957223704c643ffb10e1d5` | 4768 |
| `lean/Cert/BlockFinal.lean` | `2ff247b6f111be8eec7cf10daf9bca83f037958ab809fdcd882b43918697a7af` | 11044 |
| `lean/Cert/BlockOKThm.lean` | `29b01a4768d6d6defa8f10ad229a8f639f84fa31fe25f5565733341c95e54d9f` | 5262 |
| `lean/Cert/BlockRows.lean` | `0f9f5154bc432fa00270c6594e4ea05be81b9ec1fdb0cf1dc62addb38debca89` | 5246 |
| `lean/Cert/BlockSpec.lean` | `14a50a1cbaa5018d1509a37c9185b5c3aa03f0c44200e04893745bf2c7fb717e` | 3205 |
| `lean/Cert/BlockSum.lean` | `0729cc232f84d3bb10e0b7b545e9ec50d1e586bd72a922a0248d9701137ac535` | 5778 |
| `lean/Cert/Check.lean` | `9c39e67039bca4c7d211680c3899cf6325bd8a3b8e01913cbf22de0b47eee1c9` | 3545 |
| `lean/Cert/Encode.lean` | `8bfaab57ddd072b5bbcb99707783084c90ddf91a3b32bba90b10440f8c5bc67a` | 6851 |
| `lean/Cert/Join.lean` | `61e856d399565db015c3983f0e6b9a0f13f0d95437ddae418909604a9a9711c9` | 800 |
| `lean/Cert/Sound.lean` | `4ba5248934234e72e07701f51dc7a974c5d10f01769b4dc65eb4057ecd02b3db` | 19172 |
| `lean/NetSem/Answer.lean` | `54d7c28a27d67aa585f9865195aa77602768436454d5c46678f3fd9ce33b0eee` | 18004 |
| `lean/NetSem/B16.lean` | `fdbf43fe82233c7b6e8529b24d18e4d849b636074c4ab774db59ce386eb0026d` | 16137 |
| `lean/NetSem/Blank.lean` | `38450be0f7dcb7941bd67f2837066b423fafa4bcb12d467264cbf9d7839740cd` | 8658 |
| `lean/NetSem/Bounds.lean` | `5b71e4db8dc1100a3fecc73e0379e2b42722790069f0fa9527b405f38e4430ca` | 16614 |
| `lean/NetSem/Bridge.lean` | `c9445e9b4db2d58e6ce44eb5d1375a0c742e4b22f19bf84279bdad331d79208e` | 11544 |
| `lean/NetSem/Circuit.lean` | `5bbd7a459201cfe4c6108650a808bfa50fb03c08bb25f5b6e3c1591d064dfb14` | 17924 |
| `lean/NetSem/Copy.lean` | `20c1a6c2ad1184dd9798faa552bb9fd705263b4a6396fa0e7f8074084b80337c` | 31086 |
| `lean/NetSem/Ideal.lean` | `0dace2d1ede76f77fd15b48f81cddb164802cacb99a352e038c62d5f29a073b4` | 16539 |
| `lean/NetSem/Ident.lean` | `fa44d421db29357d1530a72837989dd476efee9c534d7518d1246c125975cd8f` | 24188 |
| `lean/NetSem/Kernel.lean` | `1b2f0d284cb1dc6de6800a801c18b424a16b6bf9ae12145b9474e42b493c1d0a` | 14167 |
| `lean/NetSem/Orig.lean` | `9281b6470e1b5888157f59e20588f5c40d32dcac11a712124fe44559a8d5b011` | 16579 |
| `lean/NetSem/Pairs.lean` | `57e9886fa7464340c19999a2033d9637cdf2a080ddb75fddf3d06a50a24dcd79` | 7024 |
| `lean/NetSem/Pick.lean` | `9c44006c7f70d02a1c9cc903743e645dd98224424bb9dbda4ef0dd651783d5ee` | 16973 |
| `lean/NetSem/Reads.lean` | `3b1c1ac81c58b0d77239fe952ba1034aa76f2997c9f38f9204691c9d2b371204` | 14372 |
| `lean/NetSem/Rot.lean` | `1fbdd22e918082fd1915a82d7293fabcad4bd7ff4fdaead056b18653d47963a2` | 9850 |
| `lean/NetSem/SumTree.lean` | `5e4c93872af0c4dd97b602906c441bbac661f5883fc78c7b2d54429b60e60157` | 23076 |
| `lean/NetSem/Write.lean` | `9f1aec4d43eac88c74d3a5e97ab5a3bb1fdc898beb097d11189c9fff6b04cdef` | 15013 |
| `lean/NetSem2/Bounds2.lean` | `aab4c4c766231a2aba477d883b3da9ab58b74ce08eb8f930d3c44d47f87a5c09` | 10758 |
| `lean/NetSem2/Compose.lean` | `8b84e7583a9d42daa386e2b3e8f9719cc82807600f29fc545a643df0a12b1a6f` | 4813 |
| `lean/NetSem2/Contract.lean` | `34667ef1579ecdbc659fdd400d735e684d9a049d87e47105bfbea05b91f7379a` | 5596 |
| `lean/NetSem2/Net2.lean` | `627194871d5a90d49952073a079357e6e850867576cf807afb83f0277c046a0a` | 4482 |
| `lean/NetSem2/Quiet2.lean` | `779efa15a4458706d0be57654b8b0d64ddcee7ecdc34ca4d17a8d34e4fc0b787` | 25142 |
| `lean/NetSem2/Sat2.lean` | `4d17a50125a0f9c884261be15eaf7fa7f0783b209553a781c001461b223c4652` | 2684 |
| `lean/NetSem2/Veto.lean` | `3368d128de1d7d8559d5723865f9f476d615c4aaffa65ed76fb88322cf1f3790` | 4420 |
| `lib/blockkit_v2.py` | `b85b5e850d592b3a6847bbda74668f21b98ddf189218063dcd0b764190d02486` | 37454 |
| `lib/build2.py` | `bdc69e89df6c3d2a52f62b37f063e402b6416e1a528bd74f638be457819311cb` | 2558 |
| `lib/check_e_bytes.sh` | `6efe45b071c58b5672403ee8bdafd2e0235c6e9fca94551ffa5be740791f0888` | 3432 |
| `lib/extract_embed.py` | `bd8ccb39b9429be8cc561264f1449a1060115bde4a208489aace6df37b1223e3` | 1052 |
| `lib/flagscope.py` | `46ee023688dbea2068c65dc0eef74c718579f45635aeaf8d5dac63258cb7e978` | 1633 |
| `lib/gen_block.py` | `1116cceade6eb8b531b7533ca0356bb22555f162d7fc3a1801e4a1060565dc6b` | 13900 |
| `lib/gen_cert.py` | `7f4bba30ce20c577757242a709a35b95e6708af305620099bdd8ca62aa0a1929` | 11654 |
| `lib/make_versions.py` | `592803ceea9d610eee94512b6d065084337541f436e5d25f6cdb98bdc0b51417` | 1825 |
| `lib/npz_to_block.py` | `43e5b1da18324e48bba1f692d3377bc07b29ef597fcbc8c8e1196a2bdac6f026` | 4244 |
