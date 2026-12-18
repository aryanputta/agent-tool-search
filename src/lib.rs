//! Specialized search over MCP / OpenAPI tool schemas.
//!
//! Agents should retrieve a handful of schemas per turn instead of injecting
//! the full catalog (token blow-up) or grepping serialized JSON.

pub mod baselines;
pub mod bm25;
pub mod core_spec;
pub mod dataset;
pub mod eval;
pub mod hybrid;
pub mod jsonl;
pub mod schema;
pub mod session;
pub mod tokenize;

pub use hybrid::{Hit, HybridIndex, SearchOpts, SearchOutcome, DEFAULT_MIN_CONFIDENCE};
pub use schema::Tool;
pub use session::{
    CacheStrategy, SessionMode, SessionOpts, TailInjectedSession, ToolSession, TurnCacheAccounting,
};
