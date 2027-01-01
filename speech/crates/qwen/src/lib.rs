#[cfg(target_os = "macos")]
mod apple;
pub mod encode;
pub mod engine;
pub mod graph;
pub mod mat;
pub mod model;
pub mod pool;
mod simd;
pub mod tokenizer;
pub mod trim;
pub mod voc;
pub mod weights;
