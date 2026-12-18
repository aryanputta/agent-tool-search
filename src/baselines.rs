//! Retrieval / cost baselines: full catalog prompt dump and linear JSON grep.

use crate::schema::Tool;
use crate::tokenize::tokenize_query;

/// Concatenate every tool schema (what “dump 1,000 tools into the prompt” does).
pub fn dump_all_json(tools: &[Tool]) -> String {
    let mut s = String::with_capacity(tools.len() * 180);
    s.push('[');
    for (i, t) in tools.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&t.to_json());
    }
    s.push(']');
    s
}

pub fn catalog_prompt_tokens(tools: &[Tool]) -> u64 {
    tools.iter().map(|t| t.schema_tokens as u64).sum()
}

/// Naive linear scan over serialized JSON: score = count of query tokens that
/// appear as substrings. Simulates “just let the model grep the filesystem”.
pub fn grep_search(corpus: &[String], query: &str, k: usize) -> Vec<(u32, f32)> {
    let toks = tokenize_query(query);
    if toks.is_empty() || k == 0 {
        return Vec::new();
    }
    let mut hits: Vec<(u32, f32)> = Vec::new();
    for (i, doc) in corpus.iter().enumerate() {
        let lower = doc.as_str();
        let mut score = 0.0f32;
        for tok in &toks {
            if lower.contains(tok.as_str()) {
                score += 1.0 + (tok.len() as f32) * 0.05;
            }
        }
        if score > 0.0 {
            hits.push((i as u32, score));
        }
    }
    hits.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });
    hits.truncate(k);
    hits
}

pub fn serialize_corpus(tools: &[Tool]) -> Vec<String> {
    tools
        .iter()
        .map(|t| t.to_json().to_ascii_lowercase())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::generate_catalog;

    #[test]
    fn dump_tokens_scale_with_n() {
        let a = generate_catalog(100);
        let b = generate_catalog(400);
        assert!(catalog_prompt_tokens(&b) > catalog_prompt_tokens(&a) * 3);
    }

    #[test]
    fn grep_finds_literal() {
        let tools = generate_catalog(200);
        let corpus = serialize_corpus(&tools);
        let hits = grep_search(&corpus, "create_refund", 5);
        assert!(!hits.is_empty());
        let name = tools[hits[0].0 as usize].qualified_name();
        assert!(name.contains("refund") || name.contains("stripe"));
    }
}
