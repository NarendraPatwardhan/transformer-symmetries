//! CPU f32 reference, with an explicit training tape and no autodiff graph.
pub mod data;
pub mod evaluation;
pub mod model;
pub mod optimizer;
#[cfg(test)]
mod tests;
