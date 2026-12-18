//! Specialized search over MCP / OpenAPI tool schemas.
//!
//! Agents should retrieve a handful of schemas per turn instead of injecting
//! the full catalog (token blow-up) or grepping serialized JSON.

pub mod baselines;
pub mod bm25;
pub mod dataset;
pub mod eval;
pub mod hybrid;
pub mod schema;
pub mod tokenize;

pub use hybrid::HybridIndex;
pub use schema::Tool;
