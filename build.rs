//! Target settings that the code and the linker need on wasm32 (they hold however RUSTFLAGS
//! are set, e.g. to add simd128):
//! - `cfg(no_threads)` on wasm32 without threads (wasm32-wasip1; not wasm32-wasip1-threads,
//!   nor a build with `+atomics`): `crate::par` then runs everything on one thread.
//!   (`target_feature = "atomics"` cannot be tested on stable Rust.)
//! - An 8 MiB main stack, as on Linux (wasm-ld's default is 1 MiB).
//! - With threads, a shared memory of up to 4 GiB (the threads target declares 1 GiB, too
//!   small for the medium tier).

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-env-changed=CARGO_ENCODED_RUSTFLAGS");
    println!("cargo::rustc-check-cfg=cfg(no_threads)");
    let var = |k: &str| std::env::var(k).unwrap_or_default();
    if var("CARGO_CFG_TARGET_ARCH") != "wasm32" {
        return;
    }
    let threads =
        var("TARGET").ends_with("-threads") || var("CARGO_ENCODED_RUSTFLAGS").contains("+atomics");
    println!("cargo::rustc-link-arg=-zstack-size=8388608");
    if threads {
        println!("cargo::rustc-link-arg=--max-memory=4294967296");
    } else {
        println!("cargo::rustc-cfg=no_threads");
    }
}
