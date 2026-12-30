#!/bin/bash
# setup_mathlib.sh DIR   makes DIR: a Lake project whose .lake/packages hold Mathlib at tag v4.35.0-rc3
# (commit c55e6e786f49471c72fbddbec5415808896aec1e) and its dependencies, with Mathlib's prebuilt files (lake exe cache get).
# Needs elan (https://github.com/leanprover/elan), git and internet access.  This is the recipe of the machine that built every
# proof of the project (without its proxy settings).  Afterwards:
#   export PATH=$HOME/.elan/toolchains/leanprover--lean4---v4.35.0-rc3/bin:$PATH
#   bash patch_prove.sh ... --mathlib DIR
DIR=${1:?usage: setup_mathlib.sh DIR}
elan toolchain install leanprover/lean4:v4.35.0-rc3 || exit 1
mkdir -p "$DIR" && cd "$DIR" || exit 1
echo 'leanprover/lean4:v4.35.0-rc3' > lean-toolchain
cat > lakefile.toml <<'EOF'
name = "base_proj"

[[require]]
name = "mathlib"
git = "https://github.com/leanprover-community/mathlib4"
rev = "c55e6e786f49471c72fbddbec5415808896aec1e"
EOF
export PATH=$HOME/.elan/toolchains/leanprover--lean4---v4.35.0-rc3/bin:$PATH
MATHLIB_NO_CACHE_ON_UPDATE=1 lake update || exit 1
lake exe cache get || exit 1
cat lake-manifest.json
echo "Mathlib ready in $DIR"
