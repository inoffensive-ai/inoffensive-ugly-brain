//! `euglena` CLI standalone entrypoint wrapper over the 4 modular `src/` units (`math_core`, `lexicon`, `loops`, `euglena`).
//! Build via Cargo:
//!   cargo test && cargo build --release
//! Or standalone `rustc`:
//!   rustc --edition 2021 -O euglena.rs -o euglena

#[path = "src/math_core.rs"]
pub mod math_core;
#[path = "src/lexicon.rs"]
pub mod lexicon;
#[path = "src/loops.rs"]
pub mod loops;
#[path = "src/euglena.rs"]
pub mod euglena;

fn main() {
    euglena::cli_main();
}
