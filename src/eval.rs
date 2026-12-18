//! Labeled-query metrics: Recall@k, MRR@k, NDCG, Completeness, latency, token cut.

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
    pub ndcg_at_10: f64,
    pub completeness_at_10: f64,
    pub p50_us: u64,
    pub p99_us: u64,
    pub tokens_per_query: u64,
    pub catalog_tokens: u64,
    pub token_reduction_pct: f64,
    pub index_bytes: usize,
    pub qps: f64,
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

pub fn ndcg_at(hits: &[u32], relevant: &[u32], k: usize) -> f64 {
    if relevant.is_empty() {
        return 0.0;
    }
    let rel: HashSet<u32> = relevant.iter().copied().collect();
    let mut dcg = 0.0;
    for (i, id) in hits.iter().take(k).enumerate() {
        if rel.contains(id) {
            dcg += 1.0 / ((i as f64) + 2.0).log2();
        }
    }
    let ideal_n = relevant.len().min(k);
    let mut idcg = 0.0;
    for i in 0..ideal_n {
        idcg += 1.0 / ((i as f64) + 2.0).log2();
    }
    if idcg == 0.0 {
        0.0
    } else {
        dcg / idcg
    }
}

pub fn completeness_at(hits: &[u32], relevant: &[u32], k: usize) -> f64 {
    if relevant.is_empty() {
        return 0.0;
    }
    let top: HashSet<u32> = hits.iter().take(k).copied().collect();
    if relevant.iter().all(|id| top.contains(id)) {
        1.0
    } else {
        0.0
    }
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
                        .find(|t| t.qualified_name() == *name || t.key == *name || t.name == *name)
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
    let mut ndcg = 0.0;
    let mut comp = 0.0;
    let mut lat: Vec<u64> = Vec::with_capacity((n_q as u32 * iters) as usize);
    let mut tok_sum = 0u64;

    for _ in 0..warmup {
        for (q, _) in &queries {
            let _ = index.search(q.text, 10);
        }
    }

    let wall0 = Instant::now();
    for (q, rel) in &queries {
        let hits = index.search(q.text, 10);
        let ids: Vec<u32> = hits.iter().map(|h| h.0).collect();
        rec5 += recall_at(&ids, rel, 5);
        rec10 += recall_at(&ids, rel, 10);
        mrr += mrr_at(&ids, rel, 10);
        ndcg += ndcg_at(&ids, rel, 10);
        comp += completeness_at(&ids, rel, 10);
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
    let wall_s = wall0.elapsed().as_secs_f64().max(1e-9);
    let timed_n = (n_q as u32 * iters.max(1)) as f64;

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
        ndcg_at_10: ndcg / n_q as f64,
        completeness_at_10: comp / n_q as f64,
        p50_us: percentile_us(lat.clone(), 50.0),
        p99_us: percentile_us(lat, 99.0),
        tokens_per_query,
        catalog_tokens,
        token_reduction_pct: cut,
        index_bytes: index.memory_bytes(),
        qps: timed_n / wall_s,
    }
}

pub fn eval_bm25(tools: &[Tool], index: &HybridIndex, warmup: u32, iters: u32) -> Metrics {
    let queries = resolve_queries(tools);
    let n_q = queries.len();
    let bm = index.bm25();
    let mut rec5 = 0.0;
    let mut rec10 = 0.0;
    let mut mrr = 0.0;
    let mut ndcg = 0.0;
    let mut comp = 0.0;
    let mut lat: Vec<u64> = Vec::new();
    let mut tok_sum = 0u64;

    for _ in 0..warmup {
        for (q, _) in &queries {
            let _ = bm.search(q.text, 10);
        }
    }
    let wall0 = Instant::now();
    for (q, rel) in &queries {
        let hits = bm.search(q.text, 10);
        let ids: Vec<u32> = hits.iter().map(|h| h.0).collect();
        rec5 += recall_at(&ids, rel, 5);
        rec10 += recall_at(&ids, rel, 10);
        mrr += mrr_at(&ids, rel, 10);
        ndcg += ndcg_at(&ids, rel, 10);
        comp += completeness_at(&ids, rel, 10);
        tok_sum += hits
            .iter()
            .take(5)
            .map(|(d, _)| tools[*d as usize].schema_tokens as u64)
            .sum::<u64>();
        for _ in 0..iters {
            let t0 = Instant::now();
            let _ = bm.search(q.text, 10);
            lat.push(t0.elapsed().as_micros() as u64);
        }
    }
    let wall_s = wall0.elapsed().as_secs_f64().max(1e-9);
    let catalog_tokens = catalog_prompt_tokens(tools);
    let tokens_per_query = if n_q == 0 { 0 } else { tok_sum / n_q as u64 };
    let cut = if catalog_tokens == 0 {
        0.0
    } else {
        100.0 * (1.0 - tokens_per_query as f64 / catalog_tokens as f64)
    };
    Metrics {
        n_docs: tools.len(),
        n_queries: n_q,
        recall_at_5: rec5 / n_q.max(1) as f64,
        recall_at_10: rec10 / n_q.max(1) as f64,
        mrr_at_10: mrr / n_q.max(1) as f64,
        ndcg_at_10: ndcg / n_q.max(1) as f64,
        completeness_at_10: comp / n_q.max(1) as f64,
        p50_us: percentile_us(lat.clone(), 50.0),
        p99_us: percentile_us(lat, 99.0),
        tokens_per_query,
        catalog_tokens,
        token_reduction_pct: cut,
        index_bytes: bm.memory_bytes(),
        qps: (n_q as u32 * iters.max(1)) as f64 / wall_s,
    }
}

pub fn eval_grep(tools: &[Tool], warmup: u32, iters: u32) -> Metrics {
    let queries = resolve_queries(tools);
    let n_q = queries.len();
    let corpus = serialize_corpus(tools);

    let mut rec5 = 0.0;
    let mut rec10 = 0.0;
    let mut mrr = 0.0;
    let mut ndcg = 0.0;
    let mut comp = 0.0;
    let mut lat: Vec<u64> = Vec::new();

    for _ in 0..warmup {
        for (q, _) in &queries {
            let _ = grep_search(&corpus, q.text, 10);
        }
    }

    let wall0 = Instant::now();
    for (q, rel) in &queries {
        let hits = grep_search(&corpus, q.text, 10);
        let ids: Vec<u32> = hits.iter().map(|h| h.0).collect();
        rec5 += recall_at(&ids, rel, 5);
        rec10 += recall_at(&ids, rel, 10);
        mrr += mrr_at(&ids, rel, 10);
        ndcg += ndcg_at(&ids, rel, 10);
        comp += completeness_at(&ids, rel, 10);
        for _ in 0..iters {
            let t0 = Instant::now();
            let _ = grep_search(&corpus, q.text, 10);
            lat.push(t0.elapsed().as_micros() as u64);
        }
    }
    let wall_s = wall0.elapsed().as_secs_f64().max(1e-9);

    let catalog_tokens = catalog_prompt_tokens(tools);
    Metrics {
        n_docs: tools.len(),
        n_queries: n_q,
        recall_at_5: rec5 / n_q as f64,
        recall_at_10: rec10 / n_q as f64,
        mrr_at_10: mrr / n_q as f64,
        ndcg_at_10: ndcg / n_q as f64,
        completeness_at_10: comp / n_q as f64,
        p50_us: percentile_us(lat.clone(), 50.0),
        p99_us: percentile_us(lat, 99.0),
        tokens_per_query: catalog_tokens,
        catalog_tokens,
        token_reduction_pct: 0.0,
        index_bytes: corpus.iter().map(|s| s.len()).sum(),
        qps: (n_q as u32 * iters.max(1)) as f64 / wall_s,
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
        ndcg_at_10: 1.0,
        completeness_at_10: 1.0,
        p50_us: percentile_us(lat.clone(), 50.0),
        p99_us: percentile_us(lat.clone(), 99.0),
        tokens_per_query: catalog_tokens,
        catalog_tokens,
        token_reduction_pct: 0.0,
        index_bytes: catalog_tokens as usize * 4,
        qps: n as f64 / 1e-9f64.max(lat.iter().sum::<u64>() as f64 / 1e6),
    }
}

/// Generic IR eval over (query, relevant-doc-ids) pairs — used by public datasets.
#[allow(clippy::too_many_arguments)]
pub fn eval_ranked<F>(
    tools: &[Tool],
    queries: &[(String, Vec<u32>)],
    mut search: F,
    inject_k: usize,
    catalog_tokens: u64,
    index_bytes: usize,
    warmup: u32,
    iters: u32,
) -> Metrics
where
    F: FnMut(&str, usize) -> Vec<(u32, f32)>,
{
    let n_q = queries.len().max(1);
    for _ in 0..warmup {
        for (q, _) in queries {
            let _ = search(q, 10);
        }
    }
    let mut rec5 = 0.0;
    let mut rec10 = 0.0;
    let mut mrr = 0.0;
    let mut ndcg = 0.0;
    let mut comp = 0.0;
    let mut lat = Vec::new();
    let mut tok_sum = 0u64;
    let wall0 = Instant::now();
    for (q, rel) in queries {
        let hits = search(q, 10);
        let ids: Vec<u32> = hits.iter().map(|h| h.0).collect();
        rec5 += recall_at(&ids, rel, 5);
        rec10 += recall_at(&ids, rel, 10);
        mrr += mrr_at(&ids, rel, 10);
        ndcg += ndcg_at(&ids, rel, 10);
        comp += completeness_at(&ids, rel, 10);
        tok_sum += hits
            .iter()
            .take(inject_k)
            .map(|(d, _)| tools.get(*d as usize).map(|t| t.schema_tokens as u64).unwrap_or(0))
            .sum::<u64>();
        let niter = iters.max(1);
        for _ in 0..niter {
            let t0 = Instant::now();
            let _ = search(q, 10);
            lat.push(t0.elapsed().as_micros() as u64);
        }
    }
    let wall_s = wall0.elapsed().as_secs_f64().max(1e-9);
    let tokens_per_query = tok_sum / n_q as u64;
    let cut = if catalog_tokens == 0 {
        0.0
    } else {
        100.0 * (1.0 - tokens_per_query as f64 / catalog_tokens as f64)
    };
    Metrics {
        n_docs: tools.len(),
        n_queries: queries.len(),
        recall_at_5: rec5 / n_q as f64,
        recall_at_10: rec10 / n_q as f64,
        mrr_at_10: mrr / n_q as f64,
        ndcg_at_10: ndcg / n_q as f64,
        completeness_at_10: comp / n_q as f64,
        p50_us: percentile_us(lat.clone(), 50.0),
        p99_us: percentile_us(lat, 99.0),
        tokens_per_query,
        catalog_tokens,
        token_reduction_pct: cut,
        index_bytes,
        qps: (queries.len() as u32 * iters.max(1)) as f64 / wall_s,
    }
}

/// Concurrent throughput: share the index across `threads` workers.
pub fn concurrent_qps(index: &HybridIndex, queries: &[&str], threads: usize, repeats: u32) -> (f64, u64, u64) {
    let threads = threads.max(1);
    let repeats = repeats.max(1);
    let q: Vec<String> = if queries.is_empty() {
        labeled_queries().into_iter().map(|q| q.text.to_string()).collect()
    } else {
        queries.iter().map(|s| s.to_string()).collect()
    };
    let nq = q.len();
    let mut lat: Vec<u64> = Vec::new();
    let t0 = Instant::now();
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for tid in 0..threads {
            let q = &q;
            handles.push(scope.spawn(move || {
                let mut local = Vec::new();
                let mut i = tid;
                let total = nq * repeats as usize;
                while i < total {
                    let text = &q[i % nq];
                    let t = Instant::now();
                    let _ = index.search(text, 10);
                    local.push(t.elapsed().as_micros() as u64);
                    i += threads;
                }
                local
            }));
        }
        for h in handles {
            lat.extend(h.join().unwrap());
        }
    });
    let secs = t0.elapsed().as_secs_f64().max(1e-9);
    let qps = lat.len() as f64 / secs;
    (qps, percentile_us(lat.clone(), 50.0), percentile_us(lat, 99.0))
}

pub fn resolve_qrels(tools: &[Tool], qs: &[(String, Vec<String>)]) -> Vec<(String, Vec<u32>)> {
    let mut by_key: std::collections::HashMap<String, u32> = std::collections::HashMap::new();
    for t in tools {
        by_key.insert(t.key.clone(), t.id);
        by_key.insert(t.name.clone(), t.id);
        by_key.insert(t.qualified_name(), t.id);
    }
    qs.iter()
        .map(|(text, names)| {
            let ids: Vec<u32> = names
                .iter()
                .filter_map(|name| by_key.get(name).copied())
                .collect();
            (text.clone(), ids)
        })
        .filter(|(_, ids)| !ids.is_empty())
        .collect()
}

pub fn sample_queries<'a>(tools: &'a [Tool], index: &'a HybridIndex) -> Vec<SampleHit> {
    const SAMPLES: &[&str] = &[
        "refund a duplicate card charge",
        "open a github pr and request reviewers",
        "k8s rollout restart the payments deploy",
        "refnd dup stripe chrg",
        "freeze suspicious vendor payout",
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
