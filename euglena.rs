//! `euglena` CLI entrypoint wrapper over the modular `ugly_brain` modules (`src/`).
//! Build via Cargo:
//!   cargo test && cargo build --release
//! Or standalone `rustc`:
//!   rustc --edition 2021 -O euglena.rs -o euglena

#[path = "src/adn.rs"]
pub mod adn;
#[path = "src/brain.rs"]
pub mod brain;
#[path = "src/codec.rs"]
pub mod codec;
#[path = "src/graph_export.rs"]
pub mod graph_export;
#[path = "src/math_model.rs"]
pub mod math_model;
#[path = "src/persistence.rs"]
pub mod persistence;
#[path = "src/sensor.rs"]
pub mod sensor;
#[path = "src/staging.rs"]
pub mod staging;
#[path = "src/tools.rs"]
pub mod tools;

fn main() {
    brain::cli_main();
}
