#!/bin/bash
# Lint (cargo clippy -D warnings, all targets: library, binary, tests, examples) for every
# supported target and SIMD variant, without running anything:
#   x86_64-unknown-linux-gnu        AVX2 + BMI2 (target-cpu=x86-64-v3, .cargo/config.toml)
#   x86_64-unknown-linux-gnu        scalar (target-cpu=x86-64, no AVX2/BMI2)
#   aarch64-unknown-linux-gnu       NEON
#   aarch64-apple-darwin            NEON
#   wasm32-wasip1                   no threads, scalar / +simd128
#   wasm32-wasip1-threads           threads, scalar / +simd128
# Needs the rustup targets (rustup target add aarch64-unknown-linux-gnu aarch64-apple-darwin
# wasm32-wasip1 wasm32-wasip1-threads); no linker or SDK (check only). Targets that are not
# installed are reported and skipped (the script then fails).
#   scripts/check-targets.sh [extra cargo args]
# Each variant has its own target directory under target/check/ (RUSTFLAGS differ).
# On the shared x86 machine, run it under the benchmark lock:
#   flock -s /tmp/cube-bench.lock nice -n 19 scripts/check-targets.sh -j 8
set -uo pipefail
cd "$(dirname "$0")/.."
installed=$(rustup target list --installed 2>/dev/null)
failed=()
# name target rustflags
variants=(
    "x86_64-avx2 x86_64-unknown-linux-gnu -Ctarget-cpu=x86-64-v3"
    "x86_64-scalar x86_64-unknown-linux-gnu -Ctarget-cpu=x86-64"
    "aarch64-linux aarch64-unknown-linux-gnu -"
    "aarch64-macos aarch64-apple-darwin -"
    "wasip1 wasm32-wasip1 -"
    "wasip1-simd128 wasm32-wasip1 -Ctarget-feature=+simd128"
    "wasip1-threads wasm32-wasip1-threads -"
    "wasip1-threads-simd128 wasm32-wasip1-threads -Ctarget-feature=+simd128"
)
for v in "${variants[@]}"; do
    read -r name target flags <<< "$v"
    [ "$flags" = - ] && flags=
    if ! grep -qx "$target" <<< "$installed"; then
        echo "== $name: target $target not installed (rustup target add $target)"
        failed+=("$name")
        continue
    fi
    echo "== $name ($target${flags:+ $flags})"
    # The per-target RUSTFLAGS variable overrides .cargo/config.toml's rustflags for it.
    var=CARGO_TARGET_$(tr 'a-z-' 'A-Z_' <<< "$target")_RUSTFLAGS
    if ! env "$var=$flags" cargo clippy --release --all-targets --target "$target" \
        --target-dir "target/check/$name" "$@" -- -D warnings; then
        failed+=("$name")
    fi
done
if [ ${#failed[@]} -gt 0 ]; then
    echo "FAILED: ${failed[*]}"
    exit 1
fi
echo "all targets clean"
