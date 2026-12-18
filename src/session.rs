//! Cache-preserving append-only tool loader for multi-turn agent sessions.
//!
//! Naive top-k swap mutates the serialized tool prefix every turn and busts the
//! LLM prompt/KV cache. `ToolSession` keeps an ordered, append-only list of
//! already-injected schemas so previously written bytes never move.
//!
//! Prompt layout (stable section headers, append-only bodies):
//!
//! ```text
//! {system_prompt}
//! <|tool_schemas|>
//! {canonical JSON, one tool per line, append-only}
//! <|prior_turns|>
//! {completed user/assistant turns, append-only}
//! <|current_turn|>
//! user: {this turn}
//! ```
//!
//! Cache accounting is **exact byte-level LCP** of the previous full prompt
//! vs this turn's full prompt — not an estimate of "the tool block probably hit".
//!
//! Published prompt-cache prices used for billed $ (documented, not invented):
//! - Anthropic Claude Sonnet: **$3.00 / MTok** input, cache write **1.25×**, cache read **0.10×**
//!   (Claude 3.5/4 Sonnet prompt caching; Anthropic docs).
//! - OpenAI GPT-4o-class: **$2.00 / MTok** input, cache write **1.00×**, cache read **0.25×**
//!   (cached-input 75% discount; write = ordinary input).

use std::collections::HashSet;
use std::time::Instant;

use crate::eval::percentile_us;
use crate::hybrid::{HybridIndex, SearchOpts, SearchOutcome};
use crate::schema::Tool;

/// Default system prompt frozen for cache-stable serialization.
pub const SYSTEM_PROMPT: &str = "You are a function-calling engineering agent. Use only the tools listed under <|tool_schemas|>. Do not invent tools.\n";

/// Anthropic Claude 3.5/4 Sonnet published prompt-cache rates.
pub const ANTHROPIC_SONNET: CachePricing = CachePricing {
    name: "anthropic-claude-sonnet",
    base_usd_per_mtok: 3.00,
    write_mult: 1.25,
    read_mult: 0.10,
};

/// OpenAI GPT-4o-class cached-input rates used in this bench ($2/M base, 0.25× read).
pub const OPENAI_GPT4O: CachePricing = CachePricing {
    name: "openai-gpt-4o-class",
    base_usd_per_mtok: 2.00,
    write_mult: 1.00,
    read_mult: 0.25,
};

#[derive(Clone, Copy, Debug)]
pub struct CachePricing {
    pub name: &'static str,
    pub base_usd_per_mtok: f64,
    pub write_mult: f64,
    pub read_mult: f64,
}

impl CachePricing {
    pub fn usd(&self, cached_read_tokens: u64, cache_write_tokens: u64) -> f64 {
        let mtok = 1e-6;
        cached_read_tokens as f64 * mtok * self.base_usd_per_mtok * self.read_mult
            + cache_write_tokens as f64 * mtok * self.base_usd_per_mtok * self.write_mult
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionMode {
    /// Every catalog tool is injected on turn 0 and never changes.
    FullDump,
    /// Replace the tool block with this turn's top-k (rank order) every turn.
    NaivePerTurn,
    /// Append newly retrieved tools; never reorder or delete mid-TTL.
    AppendOnly,
}

#[derive(Clone, Debug)]
pub struct SessionOpts {
    pub k: usize,
    pub min_confidence: Option<f32>,
    pub allowed_namespaces: Option<Vec<String>>,
    pub max_loaded_tools: Option<usize>,
    pub ttl_turns: Option<u32>,
    pub mode: SessionMode,
    pub system_prompt: String,
}

impl Default for SessionOpts {
    fn default() -> Self {
        Self {
            k: 5,
            min_confidence: None,
            allowed_namespaces: None,
            max_loaded_tools: None,
            ttl_turns: None,
            mode: SessionMode::AppendOnly,
            system_prompt: SYSTEM_PROMPT.to_string(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct TurnCacheAccounting {
    /// True iff the entire previous full prompt is a byte prefix of this prompt.
    pub prefix_cache_hit: bool,
    pub cached_read_tokens: u64,
    pub cache_write_tokens: u64,
    pub uncached_input_tokens: u64,
    pub prompt_tokens: u64,
    pub lcp_bytes: usize,
    pub prior_prompt_bytes: usize,
    pub tool_block_tokens: u64,
    /// True iff the previous tool-block bytes are a prefix of this tool block
    /// (equal when nothing was appended).
    pub tool_block_prefix_hit: bool,
    pub anthropic_usd: f64,
    pub openai_usd: f64,
}

#[derive(Clone, Debug)]
pub struct SessionTurn {
    pub turn_index: u32,
    pub query: String,
    pub outcome: SearchOutcome,
    pub appended: Vec<u32>,
    pub loaded: Vec<u32>,
    pub latency_us: u64,
    pub cache: TurnCacheAccounting,
    pub prompt: String,
    pub tool_block: String,
}

/// Per-session append-only loader.
#[derive(Clone, Debug)]
pub struct ToolSession {
    pub id: String,
    loaded: Vec<u32>,
    loaded_set: HashSet<u32>,
    last_prompt: String,
    last_tool_block: String,
    turns_completed: u32,
    turns_since_compact: u32,
    opts: SessionOpts,
}

impl ToolSession {
    pub fn new(id: impl Into<String>, opts: SessionOpts) -> Self {
        Self {
            id: id.into(),
            loaded: Vec::new(),
            loaded_set: HashSet::new(),
            last_prompt: String::new(),
            last_tool_block: String::new(),
            turns_completed: 0,
            turns_since_compact: 0,
            opts,
        }
    }

    pub fn opts(&self) -> &SessionOpts {
        &self.opts
    }

    pub fn loaded_ids(&self) -> &[u32] {
        &self.loaded
    }

    pub fn turns_completed(&self) -> u32 {
        self.turns_completed
    }

    pub fn last_prompt(&self) -> &str {
        &self.last_prompt
    }

    pub fn last_tool_block(&self) -> &str {
        &self.last_tool_block
    }

    /// Drop loaded tools only after the TTL has fully elapsed. Mid-TTL is a no-op.
    pub fn compact_on_ttl_expiry(&mut self) -> bool {
        let Some(ttl) = self.opts.ttl_turns else {
            return false;
        };
        if self.turns_since_compact < ttl {
            return false;
        }
        self.loaded.clear();
        self.loaded_set.clear();
        self.last_tool_block.clear();
        self.turns_since_compact = 0;
        true
    }

    fn namespace_ok(&self, tool: &Tool) -> bool {
        match &self.opts.allowed_namespaces {
            None => true,
            Some(allow) => allow.iter().any(|n| n == &tool.namespace),
        }
    }

    /// Canonical NDJSON tool block: one `Tool::to_json()` per line, session order.
    pub fn serialize_tool_block(&self, tools: &[Tool]) -> String {
        let mut s = String::new();
        for &id in &self.loaded {
            if let Some(t) = tools.get(id as usize) {
                s.push_str(&t.to_json());
                s.push('\n');
            }
        }
        s
    }

    fn header(&self, tool_block: &str) -> String {
        let mut s = String::with_capacity(self.opts.system_prompt.len() + tool_block.len() + 32);
        s.push_str(&self.opts.system_prompt);
        if !self.opts.system_prompt.ends_with('\n') {
            s.push('\n');
        }
        s.push_str("<|tool_schemas|>\n");
        s.push_str(tool_block);
        s
    }

    /// Build the serialized prompt. When the tool block is unchanged, this
    /// *only appends* to the previous prompt so the entire prior prompt is a
    /// byte prefix. When tools are appended, the new header is spliced in and
    /// LCP stops at the last previously loaded schema.
    pub fn render_prompt(&self, tools: &[Tool], current_user: &str) -> (String, String) {
        let tool_block = self.serialize_tool_block(tools);
        let header = self.header(&tool_block);
        let prompt = if self.last_prompt.is_empty() {
            format!("{header}<|prior_turns|>\n<|current_turn|>\nuser: {current_user}\n")
        } else if tool_block == self.last_tool_block {
            format!(
                "{}assistant: (ok)\nuser: {current_user}\n",
                self.last_prompt
            )
        } else {
            let tail = match self.last_prompt.find("<|prior_turns|>") {
                Some(i) => &self.last_prompt[i..],
                None => "<|prior_turns|>\n",
            };
            format!("{header}{tail}assistant: (ok)\nuser: {current_user}\n")
        };
        (prompt, tool_block)
    }

    fn seed_dump(&mut self, tools: &[Tool]) {
        if self.opts.mode != SessionMode::FullDump || !self.loaded.is_empty() {
            return;
        }
        for (i, t) in tools.iter().enumerate() {
            if self.namespace_ok(t) {
                let id = i as u32;
                self.loaded.push(id);
                self.loaded_set.insert(id);
            }
        }
    }

    fn append_new(&mut self, tools: &[Tool], candidates: &[u32]) -> Vec<u32> {
        let mut fresh: Vec<u32> = candidates
            .iter()
            .copied()
            .filter(|id| {
                if self.loaded_set.contains(id) {
                    return false;
                }
                tools
                    .get(*id as usize)
                    .map(|t| self.namespace_ok(t))
                    .unwrap_or(false)
            })
            .collect();
        // Deterministic canonical JSON order among newly discovered tools.
        fresh.sort_by(|a, b| {
            let ja = tools[*a as usize].to_json();
            let jb = tools[*b as usize].to_json();
            ja.cmp(&jb).then(a.cmp(b))
        });
        fresh.dedup();
        let mut appended = Vec::new();
        for id in fresh {
            if let Some(cap) = self.opts.max_loaded_tools {
                if self.loaded.len() >= cap {
                    break;
                }
            }
            self.loaded.push(id);
            self.loaded_set.insert(id);
            appended.push(id);
        }
        appended
    }

    /// Run retrieval for this turn and update the session tool list.
    pub fn search_turn(
        &mut self,
        tools: &[Tool],
        index: &HybridIndex,
        query: &str,
    ) -> SessionTurn {
        let t0 = Instant::now();
        self.seed_dump(tools);

        let allowed = self.opts.allowed_namespaces.clone();
        let allowed_ref = allowed.as_deref();
        let k = self.opts.k.max(1);
        let outcome = if self.opts.mode == SessionMode::FullDump {
            SearchOutcome {
                hits: Vec::new(),
                abstained: false,
                confidence: 1.0,
                coverage: 1.0,
            }
        } else {
            index.search_ex(
                query,
                SearchOpts {
                    k,
                    min_confidence: self.opts.min_confidence,
                    allowed_namespaces: allowed_ref,
                    ..SearchOpts::default()
                },
            )
        };

        let mut appended = Vec::new();
        match self.opts.mode {
            SessionMode::FullDump => {}
            SessionMode::NaivePerTurn => {
                self.loaded.clear();
                self.loaded_set.clear();
                if !outcome.abstained {
                    for h in &outcome.hits {
                        if tools
                            .get(h.doc as usize)
                            .map(|t| self.namespace_ok(t))
                            .unwrap_or(false)
                        {
                            if let Some(cap) = self.opts.max_loaded_tools {
                                if self.loaded.len() >= cap {
                                    break;
                                }
                            }
                            self.loaded.push(h.doc);
                            self.loaded_set.insert(h.doc);
                            appended.push(h.doc);
                        }
                    }
                }
            }
            SessionMode::AppendOnly => {
                if !outcome.abstained {
                    let ids: Vec<u32> = outcome.hits.iter().map(|h| h.doc).collect();
                    appended = self.append_new(tools, &ids);
                }
            }
        }

        let (prompt, tool_block) = self.render_prompt(tools, query);
        let cache = account_turn(&self.last_prompt, &prompt, &self.last_tool_block, &tool_block);
        let latency_us = t0.elapsed().as_micros() as u64;

        self.last_prompt = prompt.clone();
        self.last_tool_block = tool_block.clone();
        self.turns_completed += 1;
        self.turns_since_compact += 1;

        SessionTurn {
            turn_index: self.turns_completed,
            query: query.to_string(),
            outcome,
            appended,
            loaded: self.loaded.clone(),
            latency_us,
            cache,
            prompt,
            tool_block,
        }
    }
}

/// Byte-for-byte longest common prefix length.
pub fn lcp_bytes(a: &str, b: &str) -> usize {
    a.as_bytes()
        .iter()
        .zip(b.as_bytes())
        .take_while(|(x, y)| x == y)
        .count()
}

pub fn prompt_tokens(s: &str) -> u64 {
    if s.is_empty() {
        0
    } else {
        (s.len() as u64 + 3) / 4
    }
}

pub fn account_turn(
    prev_prompt: &str,
    curr_prompt: &str,
    prev_tools: &str,
    curr_tools: &str,
) -> TurnCacheAccounting {
    let lcp = lcp_bytes(prev_prompt, curr_prompt);
    let n_prompt = prompt_tokens(curr_prompt);
    let cached_read = if prev_prompt.is_empty() || lcp == 0 {
        0
    } else {
        (lcp as u64 + 3) / 4
    };
    let uncached = n_prompt.saturating_sub(cached_read);
    let cache_write = uncached;
    let prefix_cache_hit =
        !prev_prompt.is_empty() && lcp == prev_prompt.len() && curr_prompt.starts_with(prev_prompt);
    let tool_lcp = lcp_bytes(prev_tools, curr_tools);
    let tool_block_prefix_hit = prev_tools.is_empty()
        || (tool_lcp == prev_tools.len() && curr_tools.starts_with(prev_tools));
    TurnCacheAccounting {
        prefix_cache_hit,
        cached_read_tokens: cached_read,
        cache_write_tokens: cache_write,
        uncached_input_tokens: uncached,
        prompt_tokens: n_prompt,
        lcp_bytes: lcp,
        prior_prompt_bytes: prev_prompt.len(),
        tool_block_tokens: prompt_tokens(curr_tools),
        tool_block_prefix_hit,
        anthropic_usd: ANTHROPIC_SONNET.usd(cached_read, cache_write),
        openai_usd: OPENAI_GPT4O.usd(cached_read, cache_write),
    }
}

#[derive(Clone, Debug)]
pub struct TrajTurn {
    pub query: String,
    pub relevant: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct Trajectory {
    pub id: String,
    pub turns: Vec<TrajTurn>,
}

#[derive(Clone, Debug, Default)]
pub struct MultiTurnReport {
    pub strategy: String,
    pub n_tools: usize,
    pub n_sessions: usize,
    pub n_turns: usize,
    pub n_turns_t2: usize,
    pub prefix_hit_t2: usize,
    pub tool_block_prefix_hit_t2: usize,
    pub recall_num: f64,
    pub recall_den: f64,
    pub tool_block_tokens_sum: u64,
    pub cached_read_sum: u64,
    pub cache_write_sum: u64,
    pub uncached_sum: u64,
    pub prompt_tokens_sum: u64,
    pub anthropic_usd_sum: f64,
    pub openai_usd_sum: f64,
    pub lat_us: Vec<u64>,
    pub loaded_end_sum: u64,
    pub loaded_end_max: usize,
}

impl MultiTurnReport {
    pub fn prefix_hit_rate_pct(&self) -> f64 {
        if self.n_turns_t2 == 0 {
            0.0
        } else {
            100.0 * self.prefix_hit_t2 as f64 / self.n_turns_t2 as f64
        }
    }

    pub fn tool_block_prefix_hit_rate_pct(&self) -> f64 {
        if self.n_turns_t2 == 0 {
            0.0
        } else {
            100.0 * self.tool_block_prefix_hit_t2 as f64 / self.n_turns_t2 as f64
        }
    }

    pub fn recall_pct(&self) -> f64 {
        if self.recall_den == 0.0 {
            0.0
        } else {
            100.0 * self.recall_num / self.recall_den
        }
    }

    pub fn avg_tool_block_tokens(&self) -> f64 {
        if self.n_turns == 0 {
            0.0
        } else {
            self.tool_block_tokens_sum as f64 / self.n_turns as f64
        }
    }

    pub fn per_session_uncached(&self) -> f64 {
        if self.n_sessions == 0 {
            0.0
        } else {
            self.uncached_sum as f64 / self.n_sessions as f64
        }
    }

    pub fn per_session_write(&self) -> f64 {
        if self.n_sessions == 0 {
            0.0
        } else {
            self.cache_write_sum as f64 / self.n_sessions as f64
        }
    }

    pub fn per_session_read(&self) -> f64 {
        if self.n_sessions == 0 {
            0.0
        } else {
            self.cached_read_sum as f64 / self.n_sessions as f64
        }
    }

    pub fn usd_per_1000_sessions_anthropic(&self) -> f64 {
        if self.n_sessions == 0 {
            0.0
        } else {
            self.anthropic_usd_sum / self.n_sessions as f64 * 1000.0
        }
    }

    pub fn usd_per_1000_sessions_openai(&self) -> f64 {
        if self.n_sessions == 0 {
            0.0
        } else {
            self.openai_usd_sum / self.n_sessions as f64 * 1000.0
        }
    }

    pub fn avg_loaded_end(&self) -> f64 {
        if self.n_sessions == 0 {
            0.0
        } else {
            self.loaded_end_sum as f64 / self.n_sessions as f64
        }
    }

    pub fn p50_us(&self) -> u64 {
        percentile_us(self.lat_us.clone(), 50.0)
    }

    pub fn p99_us(&self) -> u64 {
        percentile_us(self.lat_us.clone(), 99.0)
    }
}

pub fn gold_ids(tools: &[Tool], names: &[String]) -> Vec<u32> {
    let mut out = Vec::new();
    for g in names {
        if g.is_empty() {
            continue;
        }
        if let Some((i, _)) = tools
            .iter()
            .enumerate()
            .find(|(_, t)| t.key == *g || t.qualified_name() == *g)
        {
            out.push(i as u32);
            continue;
        }
        let hits: Vec<u32> = tools
            .iter()
            .enumerate()
            .filter(|(_, t)| t.name == *g)
            .map(|(i, _)| i as u32)
            .collect();
        if hits.len() == 1 {
            out.push(hits[0]);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

pub fn turn_recall(loaded: &[u32], gold: &[u32]) -> f64 {
    if gold.is_empty() {
        return 1.0;
    }
    let set: HashSet<u32> = loaded.iter().copied().collect();
    let hit = gold.iter().filter(|id| set.contains(id)).count();
    hit as f64 / gold.len() as f64
}

pub fn eval_multiturn(
    tools: &[Tool],
    index: &HybridIndex,
    trajectories: &[Trajectory],
    opts: SessionOpts,
) -> MultiTurnReport {
    let mut r = MultiTurnReport {
        strategy: match opts.mode {
            SessionMode::FullDump => "Full Prompt Dump".into(),
            SessionMode::NaivePerTurn => "Naive Per-Turn Search".into(),
            SessionMode::AppendOnly => "Cache-Preserving Append-Only".into(),
        },
        n_tools: tools.len(),
        ..MultiTurnReport::default()
    };
    for (i, traj) in trajectories.iter().enumerate() {
        if traj.turns.is_empty() {
            continue;
        }
        let mut sess = ToolSession::new(format!("{}-{}", traj.id, i), opts.clone());
        r.n_sessions += 1;
        for (ti, turn) in traj.turns.iter().enumerate() {
            let st = sess.search_turn(tools, index, &turn.query);
            r.n_turns += 1;
            r.tool_block_tokens_sum += st.cache.tool_block_tokens;
            r.cached_read_sum += st.cache.cached_read_tokens;
            r.cache_write_sum += st.cache.cache_write_tokens;
            r.uncached_sum += st.cache.uncached_input_tokens;
            r.prompt_tokens_sum += st.cache.prompt_tokens;
            r.anthropic_usd_sum += st.cache.anthropic_usd;
            r.openai_usd_sum += st.cache.openai_usd;
            r.lat_us.push(st.latency_us);
            let gold = gold_ids(tools, &turn.relevant);
            let rec = turn_recall(&st.loaded, &gold);
            r.recall_num += rec;
            r.recall_den += 1.0;
            if ti >= 1 {
                r.n_turns_t2 += 1;
                if st.cache.prefix_cache_hit {
                    r.prefix_hit_t2 += 1;
                }
                if st.cache.tool_block_prefix_hit {
                    r.tool_block_prefix_hit_t2 += 1;
                }
            }
        }
        r.loaded_end_sum += sess.loaded_ids().len() as u64;
        r.loaded_end_max = r.loaded_end_max.max(sess.loaded_ids().len());
    }
    r
}

pub fn merge_tools(primary: Vec<Tool>, extras: Vec<Tool>) -> Vec<Tool> {
    let mut out = primary;
    let mut seen: HashSet<String> = out
        .iter()
        .map(|t| {
            if t.key.is_empty() {
                t.qualified_name()
            } else {
                t.key.clone()
            }
        })
        .collect();
    for mut t in extras {
        let k = if t.key.is_empty() {
            t.qualified_name()
        } else {
            t.key.clone()
        };
        if seen.contains(&k) {
            continue;
        }
        seen.insert(k);
        t.id = out.len() as u32;
        out.push(t);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::generate_catalog;
    use crate::hybrid::{HybridIndex, DEFAULT_MIN_CONFIDENCE};

    fn catalog() -> (Vec<Tool>, HybridIndex) {
        let tools = generate_catalog(400);
        let idx = HybridIndex::build(&tools);
        (tools, idx)
    }

    #[test]
    fn append_only_tool_block_prefix_invariant() {
        let (tools, idx) = catalog();
        let mut s = ToolSession::new(
            "inv",
            SessionOpts {
                k: 5,
                mode: SessionMode::AppendOnly,
                ..SessionOpts::default()
            },
        );
        let queries = [
            "refund a duplicate card charge",
            "open a github pr and request reviewers",
            "k8s rollout restart the payments deploy",
            "refund a duplicate card charge",
        ];
        let mut prev_block = String::new();
        for q in queries {
            let st = s.search_turn(&tools, &idx, q);
            if prev_block.is_empty() {
                prev_block = st.tool_block.clone();
                continue;
            }
            assert!(
                st.tool_block.starts_with(&prev_block),
                "tool block must preserve previous bytes as a prefix\nprev={}\ncurr={}",
                prev_block,
                st.tool_block
            );
            if st.appended.is_empty() {
                assert_eq!(st.tool_block.as_bytes(), prev_block.as_bytes());
            }
            prev_block = st.tool_block;
        }
    }

    #[test]
    fn naive_busts_cache_append_hits_when_stable() {
        let (tools, idx) = catalog();
        let q1 = "refund a duplicate card charge";
        let q2 = "open a github pr and request reviewers";
        let q3 = "refund a duplicate card charge";

        let mut naive = ToolSession::new(
            "naive",
            SessionOpts {
                k: 5,
                mode: SessionMode::NaivePerTurn,
                ..SessionOpts::default()
            },
        );
        let mut ap = ToolSession::new(
            "ap",
            SessionOpts {
                k: 5,
                mode: SessionMode::AppendOnly,
                ..SessionOpts::default()
            },
        );
        let _ = naive.search_turn(&tools, &idx, q1);
        let _ = ap.search_turn(&tools, &idx, q1);
        let n2 = naive.search_turn(&tools, &idx, q2);
        let a2 = ap.search_turn(&tools, &idx, q2);
        assert!(
            !n2.cache.prefix_cache_hit,
            "naive top-k swap should bust the full prompt prefix when the tool set changes"
        );
        assert!(
            a2.cache.tool_block_prefix_hit,
            "append-only must keep the previous tool-block bytes as a prefix"
        );
        let n3 = naive.search_turn(&tools, &idx, q3);
        let a3 = ap.search_turn(&tools, &idx, q3);
        // q3 reuses tools already loaded in append-only → full previous prompt is a prefix.
        assert!(
            a3.cache.prefix_cache_hit,
            "append-only with 0 new tools must preserve the entire prior prompt"
        );
        assert!(
            a3.appended.is_empty(),
            "repeat domain should append 0 tools, got {:?}",
            a3.appended
        );
        // naive may still permute rank order even if the set overlaps.
        let _ = n3;
    }

    #[test]
    fn abstention_appends_zero_and_preserves_prefix() {
        let (tools, idx) = catalog();
        let mut s = ToolSession::new(
            "abs",
            SessionOpts {
                k: 5,
                min_confidence: Some(DEFAULT_MIN_CONFIDENCE),
                mode: SessionMode::AppendOnly,
                ..SessionOpts::default()
            },
        );
        let first = s.search_turn(&tools, &idx, "refund a duplicate card charge");
        assert!(!first.loaded.is_empty() || first.outcome.abstained);
        let loaded = first.loaded.len();
        let block = first.tool_block.clone();
        let prompt = first.prompt.clone();
        let ood = s.search_turn(&tools, &idx, "rotate leaked prod api key");
        assert!(
            ood.outcome.abstained || ood.appended.is_empty(),
            "OOD should abstain or append nothing; confidence={}",
            ood.outcome.confidence
        );
        if ood.outcome.abstained {
            assert!(ood.appended.is_empty());
            assert_eq!(ood.loaded.len(), loaded);
            assert_eq!(ood.tool_block, block);
            assert!(
                ood.prompt.starts_with(&prompt),
                "abstention must keep 100% of the prior prompt as a prefix"
            );
            assert!(ood.cache.prefix_cache_hit);
        }
    }

    #[test]
    fn rbac_never_leaks_disallowed_namespace() {
        let (tools, idx) = catalog();
        let allowed = vec!["github".to_string(), "slack".to_string()];
        let mut s = ToolSession::new(
            "rbac",
            SessionOpts {
                k: 8,
                allowed_namespaces: Some(allowed.clone()),
                mode: SessionMode::AppendOnly,
                ..SessionOpts::default()
            },
        );
        for q in [
            "refund a duplicate card charge",
            "stripe create payment intent",
            "open a github pr and request reviewers",
            "k8s rollout restart",
        ] {
            let st = s.search_turn(&tools, &idx, q);
            for id in &st.loaded {
                let ns = &tools[*id as usize].namespace;
                assert!(
                    allowed.iter().any(|a| a == ns),
                    "leaked namespace {ns} via query {q}"
                );
            }
        }
        assert!(
            s.loaded_ids()
                .iter()
                .any(|&id| tools[id as usize].namespace == "github"),
            "github tools should still load"
        );
    }

    #[test]
    fn ttl_compact_is_a_noop_mid_window() {
        let (tools, idx) = catalog();
        let mut s = ToolSession::new(
            "ttl",
            SessionOpts {
                k: 5,
                ttl_turns: Some(3),
                mode: SessionMode::AppendOnly,
                ..SessionOpts::default()
            },
        );
        let _ = s.search_turn(&tools, &idx, "refund a duplicate card charge");
        let n = s.loaded_ids().len();
        assert!(!s.compact_on_ttl_expiry());
        assert_eq!(s.loaded_ids().len(), n);
        let _ = s.search_turn(&tools, &idx, "open a github pr");
        let _ = s.search_turn(&tools, &idx, "k8s rollout restart");
        assert!(s.compact_on_ttl_expiry());
        assert!(s.loaded_ids().is_empty());
    }
}
