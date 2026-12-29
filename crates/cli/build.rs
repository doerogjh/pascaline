//! Windows gives the main thread 1 MiB of stack unless the program asks for more; Linux gives 8.
fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    let of = |k: &str| std::env::var(k).unwrap_or_default();
    if of("CARGO_CFG_TARGET_OS") == "windows" {
        println!("cargo::rustc-link-arg-bins={}", if of("CARGO_CFG_TARGET_ENV") == "msvc" { "/STACK:8388608" } else { "-Wl,--stack,8388608" });
    }
}
