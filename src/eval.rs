//! Labeled-query metrics: Recall@k, MRR@k, latency percentiles, token cut.

use std::collections::HashSet;
use std::time::Instant;

use crate::baselines::{catalog_prompt_tokens, dump_all_json, grep_search, serialize_corpus};
use crate::dataset::{labeled_queries, LabeledQuery};
use crate::hybrid::HybridIndex;
use crate::schema::Tool;

#[derive(Clone, Debug)]
pub struct Metrics {
    pub n_docs: usize,
    pub n_queries: usize,
    pub recall_at_5: f64,
    pub recall_at_10: f64,
    pub mrr_at_10: f64,
    pub p50_us: u64,
    pub p99_us: u64,
    pub tokens_per_query: u64,
    pub catalog_tokens: u64,
    pub token_reduction_pct: f64,
    pub index_bytes: usize,
}

#[derive(Clone, Debug)]
pub struct SampleHit {
    pub query: &'static str,
    pub latency_us: u64,
    pub tools: Vec<(String, f32)>,
}

pub fn recall_at(hits: &[u32], relevant: &[u32], k: usize) -> f64 {
    if relevant.is_empty() {
        return 0.0;
    }
    let top: HashSet<u32> = hits.iter().take(k).copied().collect();
    let hit = relevant.iter().filter(|id| top.contains(id)).count();
    hit as f64 / relevant.len() as f64
}

pub fn mrr_at(hits: &[u32], relevant: &[u32], k: usize) -> f64 {
    let rel: HashSet<u32> = relevant.iter().copied().collect();
    for (i, id) in hits.iter().take(k).enumerate() {
        if rel.contains(id) {
            return 1.0 / (i as f64 + 1.0);
        }
    }
    0.0
}

pub fn percentile_us(mut xs: Vec<u64>, p: f64) -> u64 {
    if xs.is_empty() {
        return 0;
    }
    xs.sort_unstable();
    let idx = ((p / 100.0) * (xs.len() as f64 - 1.0)).round() as usize;
    xs[idx.min(xs.len() - 1)]
}

fn resolve_queries(tools: &[Tool]) -> Vec<(LabeledQuery, Vec<u32>)> {
    labeled_queries()
        .into_iter()
        .map(|q| {
            let ids: Vec<u32> = q
                .relevant
                .iter()
                .filter_map(|name| {
                    tools
                        .iter()
                        .find(|t| t.qualified_name() == *name)
                        .map(|t| t.id)
                })
                .collect();
            (q, ids)
        })
        .filter(|(_, ids)| !ids.is_empty())
        .collect()
}

pub fn eval_hybrid(tools: &[Tool], index: &HybridIndex, warmup: u32, iters: u32) -> Metrics {
    let queries = resolve_queries(tools);
    let n_q = queries.len();
    assert!(n_q >= 100, "need 100+ labeled queries, got {n_q}");

    let mut rec5 = 0.0;
    let mut rec10 = 0.0;
    let mut mrr = 0.0;
    let mut lat: Vec<u64> = Vec::with_capacity((n_q as u32 * iters) as usize);
    let mut tok_sum = 0u64;

    for _ in 0..warmup {
        for (q, _) in &queries {
            let _ = index.search(q.text, 10);
        }
    }

    for (q, rel) in &queries {
        let hits = index.search(q.text, 10);
        let ids: Vec<u32> = hits.iter().map(|h| h.0).collect();
        rec5 += recall_at(&ids, rel, 5);
        rec10 += recall_at(&ids, rel, 10);
        mrr += mrr_at(&ids, rel, 10);
        tok_sum += hits
            .iter()
            .take(5)
            .map(|(d, _)| tools[*d as usize].schema_tokens as u64)
            .sum::<u64>();

        for _ in 0..iters {
            let t0 = Instant::now();
            let _ = index.search(q.text, 10);
            lat.push(t0.elapsed().as_micros() as u64);
        }
    }

    let catalog_tokens = catalog_prompt_tokens(tools);
    let tokens_per_query = tok_sum / n_q as u64;
    let cut = if catalog_tokens == 0 {
        0.0
    } else {
        100.0 * (1.0 - tokens_per_query as f64 / catalog_tokens as f64)
    };

    Metrics {
        n_docs: tools.len(),
        n_queries: n_q,
        recall_at_5: rec5 / n_q as f64,
        recall_at_10: rec10 / n_q as f64,
        mrr_at_10: mrr / n_q as f64,
        p50_us: percentile_us(lat.clone(), 50.0),
        p99_us: percentile_us(lat, 99.0),
        tokens_per_query,
        catalog_tokens,
        token_reduction_pct: cut,
        index_bytes: index.memory_bytes(),
    }
}

pub fn eval_grep(tools: &[Tool], warmup: u32, iters: u32) -> Metrics {
    let queries = resolve_queries(tools);
    let n_q = queries.len();
    let corpus = serialize_corpus(tools);

    let mut rec5 = 0.0;
    let mut rec10 = 0.0;
    let mut mrr = 0.0;
    let mut lat: Vec<u64> = Vec::new();

    for _ in 0..warmup {
        for (q, _) in &queries {
            let _ = grep_search(&corpus, q.text, 10);
        }
    }

    for (q, rel) in &queries {
        let hits = grep_search(&corpus, q.text, 10);
        let ids: Vec<u32> = hits.iter().map(|h| h.0).collect();
        rec5 += recall_at(&ids, rel, 5);
        rec10 += recall_at(&ids, rel, 10);
        mrr += mrr_at(&ids, rel, 10);
        for _ in 0..iters {
            let t0 = Instant::now();
            let _ = grep_search(&corpus, q.text, 10);
            lat.push(t0.elapsed().as_micros() as u64);
        }
    }

    let catalog_tokens = catalog_prompt_tokens(tools);
    Metrics {
        n_docs: tools.len(),
        n_queries: n_q,
        recall_at_5: rec5 / n_q as f64,
        recall_at_10: rec10 / n_q as f64,
        mrr_at_10: mrr / n_q as f64,
        p50_us: percentile_us(lat.clone(), 50.0),
        p99_us: percentile_us(lat, 99.0),
        tokens_per_query: catalog_tokens,
        catalog_tokens,
        token_reduction_pct: 0.0,
        index_bytes: corpus.iter().map(|s| s.len()).sum(),
    }
}

pub fn eval_dump(tools: &[Tool], warmup: u32, iters: u32) -> Metrics {
    let catalog_tokens = catalog_prompt_tokens(tools);
    let mut lat = Vec::new();
    for _ in 0..warmup {
        let _ = dump_all_json(tools);
    }
    let n = (iters as usize * 40).max(40);
    for _ in 0..n {
        let t0 = Instant::now();
        let _ = dump_all_json(tools);
        lat.push(t0.elapsed().as_micros() as u64);
    }
    Metrics {
        n_docs: tools.len(),
        n_queries: labeled_queries().len(),
        recall_at_5: 1.0,
        recall_at_10: 1.0,
        mrr_at_10: 1.0,
        p50_us: percentile_us(lat.clone(), 50.0),
        p99_us: percentile_us(lat, 99.0),
        tokens_per_query: catalog_tokens,
        catalog_tokens,
        token_reduction_pct: 0.0,
        index_bytes: catalog_tokens as usize * 4,
    }
}

pub fn sample_queries<'a>(tools: &'a [Tool], index: &'a HybridIndex) -> Vec<SampleHit> {
    const SAMPLES: &[&str] = &[
        "refund a duplicate card charge",
        "open a github pr and request reviewers",
        "k8s rollout restart the payments deploy",
    ];
    SAMPLES
        .iter()
        .map(|q| {
            let t0 = Instant::now();
            let hits = index.search(q, 3);
            let latency_us = t0.elapsed().as_micros() as u64;
            let tools_out = hits
                .iter()
                .map(|(d, s)| (tools[*d as usize].qualified_name(), *s))
                .collect();
            SampleHit {
                query: q,
                latency_us,
                tools: tools_out,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::generate_catalog;

    #[test]
    fn hybrid_beats_grep_on_paraphrases() {
        let tools = generate_catalog(500);
        let index = HybridIndex::build(&tools);
        let h = eval_hybrid(&tools, &index, 0, 1);
        let g = eval_grep(&tools, 0, 1);
        assert!(h.n_queries >= 100);
        assert!(
            h.recall_at_5 > 0.90,
            "hybrid R@5 too low: {}",
            h.recall_at_5
        );
        assert!(
            h.mrr_at_10 + 1e-9 >= g.mrr_at_10,
            "hybrid MRR {} vs grep MRR {} (R@5 hybrid {} grep {})",
            h.mrr_at_10,
            g.mrr_at_10,
            h.recall_at_5,
            g.recall_at_5
        );
        assert!(h.token_reduction_pct > 90.0);
    }
}
