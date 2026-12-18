//! Field-weighted BM25F with compact postings and Block-Max WAND top-k.

use std::cmp::Ordering;
use std::collections::HashMap;

use crate::schema::Tool;
use crate::tokenize::{tokenize, tokenize_query};

pub const FIELD_NAME: f32 = 6.5;
pub const FIELD_NAMESPACE: f32 = 3.0;
pub const FIELD_PARAMS: f32 = 2.2;
pub const FIELD_TAGS: f32 = 2.4;
pub const FIELD_DESC: f32 = 1.0;

const K1: f32 = 1.2;
const B: f32 = 0.75;
pub const BLOCK: usize = 32;
const TF_SCALE: f32 = 10.0;

#[derive(Clone, Debug)]
pub struct PostingList {
    pub docs: Vec<u32>,
    pub tfs: Vec<u16>,
    pub max_tf: u16,
    pub max_score: f32,
    pub block_max: Vec<f32>,
}

impl PostingList {
    fn finish(&mut self, idf: f32, norms: &[f32]) {
        self.max_tf = self.tfs.iter().copied().max().unwrap_or(0);
        self.block_max.clear();
        let mut i = 0;
        let n = self.docs.len();
        let mut global_max = 0.0f32;
        while i < n {
            let end = (i + BLOCK).min(n);
            let mut bm = 0.0f32;
            for j in i..end {
                let s = term_score(idf, self.tfs[j], norms[self.docs[j] as usize]);
                if s > bm {
                    bm = s;
                }
            }
            self.block_max.push(bm);
            if bm > global_max {
                global_max = bm;
            }
            i = end;
        }
        self.max_score = global_max;
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.docs.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.docs.is_empty()
    }
}

#[inline]
fn term_score(idf: f32, tf_q: u16, norm: f32) -> f32 {
    let tf = tf_q as f32 / TF_SCALE;
    idf * (tf * (K1 + 1.0)) / (tf + norm)
}

#[derive(Clone, Debug)]
pub struct Bm25Index {
    pub n_docs: u32,
    term_ids: HashMap<String, u32>,
    /// Sorted vocabulary for prefix expansion of shorthand (`dup` → `duplicate`).
    sorted_terms: Vec<String>,
    postings: Vec<PostingList>,
    idf: Vec<f32>,
    /// k1 * (1 - b + b * dl / avgdl) per document.
    norms: Vec<f32>,
    weighted_len: Vec<f32>,
    avg_len: f32,
}

#[derive(Clone, Copy, Debug)]
struct Cursor {
    term: usize,
    pos: usize,
}

impl Bm25Index {
    pub fn build(tools: &[Tool]) -> Self {
        let n_docs = tools.len() as u32;
        let mut df: HashMap<String, u32> = HashMap::new();
        let mut per_doc: Vec<HashMap<String, u16>> = Vec::with_capacity(tools.len());
        let mut weighted_len = vec![0.0f32; tools.len()];

        for (i, tool) in tools.iter().enumerate() {
            let mut tf: HashMap<String, f32> = HashMap::new();
            let mut add = |text: &str, w: f32| {
                let toks = tokenize(text);
                weighted_len[i] += w * toks.len() as f32;
                for t in toks {
                    *tf.entry(t).or_insert(0.0) += w;
                }
            };
            add(&tool.name, FIELD_NAME);
            add(&tool.namespace, FIELD_NAMESPACE);
            add(&tool.description, FIELD_DESC);
            for p in &tool.params {
                add(&p.name, FIELD_PARAMS);
                add(&p.description, FIELD_DESC * 0.35);
                add(&p.ty, 0.15);
            }
            for tag in &tool.tags {
                add(tag, FIELD_TAGS);
            }

            let mut quantized = HashMap::with_capacity(tf.len());
            for (term, wtf) in tf {
                *df.entry(term.clone()).or_insert(0) += 1;
                let q = (wtf * TF_SCALE).round().clamp(1.0, u16::MAX as f32) as u16;
                quantized.insert(term, q);
            }
            per_doc.push(quantized);
        }

        let avg_len = if n_docs == 0 {
            1.0
        } else {
            weighted_len.iter().sum::<f32>() / n_docs as f32
        }
        .max(1.0);

        let mut norms = vec![0.0f32; tools.len()];
        for i in 0..tools.len() {
            norms[i] = K1 * (1.0 - B + B * weighted_len[i] / avg_len);
        }

        let mut terms: Vec<String> = df.keys().cloned().collect();
        terms.sort();
        let mut term_ids = HashMap::with_capacity(terms.len());
        let mut postings = Vec::with_capacity(terms.len());
        let mut idf = Vec::with_capacity(terms.len());

        let mut builders: Vec<(Vec<u32>, Vec<u16>)> = (0..terms.len())
            .map(|_| (Vec::new(), Vec::new()))
            .collect();
        for (tid, term) in terms.iter().enumerate() {
            term_ids.insert(term.clone(), tid as u32);
            let dfi = *df.get(term).unwrap() as f32;
            // Lucene-style IDF, always positive.
            let idf_t = ((n_docs as f32 - dfi + 0.5) / (dfi + 0.5) + 1.0).ln();
            idf.push(idf_t.max(1e-6));
        }
        // Invert from documents — O(postings), not O(|V| · N). The old
        // nested scan was the 19s build at N=20k (unique filler hex terms).
        for (doc, map) in per_doc.iter().enumerate() {
            for (term, tf) in map {
                let tid = *term_ids.get(term).unwrap() as usize;
                builders[tid].0.push(doc as u32);
                builders[tid].1.push(*tf);
            }
        }
        for (tid, (mut docs, mut tfs)) in builders.into_iter().enumerate() {
            let mut order: Vec<usize> = (0..docs.len()).collect();
            order.sort_unstable_by_key(|&i| docs[i]);
            docs = order.iter().map(|&i| docs[i]).collect();
            tfs = order.iter().map(|&i| tfs[i]).collect();
            let mut pl = PostingList {
                docs,
                tfs,
                max_tf: 0,
                max_score: 0.0,
                block_max: Vec::new(),
            };
            pl.finish(idf[tid], &norms);
            postings.push(pl);
        }

        Self {
            n_docs,
            term_ids,
            sorted_terms: terms,
            postings,
            idf,
            norms,
            weighted_len,
            avg_len,
        }
    }

    pub fn memory_bytes(&self) -> usize {
        let mut bytes = std::mem::size_of::<Self>();
        for k in self.term_ids.keys() {
            bytes += k.len() + 8 + 4;
        }
        for p in &self.postings {
            bytes += p.docs.len() * 4 + p.tfs.len() * 2 + p.block_max.len() * 4 + 16;
        }
        bytes += self.idf.len() * 4 + self.norms.len() * 4 + self.weighted_len.len() * 4;
        bytes
    }

    pub fn n_terms(&self) -> usize {
        self.postings.len()
    }

    pub fn avg_len(&self) -> f32 {
        self.avg_len
    }

    fn query_terms(&self, query: &str) -> Vec<(usize, f32)> {
        let toks = tokenize_query(query);
        let mut tf: HashMap<usize, f32> = HashMap::new();
        for t in &toks {
            if let Some(&id) = self.term_ids.get(t) {
                *tf.entry(id as usize).or_insert(0.0) += 1.0;
            }
            // Prefix / reverse-prefix expansion so shorthand (`dup`, `chrg`)
            // can hit `duplicate` / `charge` without a query-specific rule.
            for (id, w) in self.prefix_expansions(t) {
                *tf.entry(id).or_insert(0.0) += w;
            }
        }
        let mut v: Vec<(usize, f32)> = tf
            .into_iter()
            .map(|(id, qtf)| (id, self.idf[id] * qtf))
            .collect();
        // High-IDF first — better WAND pivots.
        v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
        v
    }

    /// Map a query token onto vocabulary terms that share a prefix.
    /// Exact hits are handled separately; expansions are down-weighted.
    fn prefix_expansions(&self, tok: &str) -> Vec<(usize, f32)> {
        if tok.len() < 3 || tok.len() > 10 || self.sorted_terms.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        let i = self
            .sorted_terms
            .partition_point(|t| t.as_str() < tok);
        let mut n = 0usize;
        for term in &self.sorted_terms[i..] {
            if !term.starts_with(tok) {
                break;
            }
            if term.as_str() == tok {
                continue;
            }
            // Avoid exploding `get` → get_*, github, ...: require the vocab
            // term to be a plausible completion (not wildly longer).
            if term.len() > tok.len() + 10 {
                continue;
            }
            if let Some(&id) = self.term_ids.get(term) {
                let extra = (term.len() - tok.len()) as f32;
                let w = (0.72 / (1.0 + 0.18 * extra)).clamp(0.22, 0.72);
                out.push((id as usize, w));
            }
            n += 1;
            if n >= 12 {
                break;
            }
        }
        out
    }

    pub fn term_in_doc(&self, term: &str, doc: u32) -> bool {
        if let Some(&id) = self.term_ids.get(term) {
            if posting_has(&self.postings[id as usize], doc) {
                return true;
            }
        }
        for (id, _) in self.prefix_expansions(term) {
            if posting_has(&self.postings[id], doc) {
                return true;
            }
        }
        false
    }

    /// Exhaustive DAAT scoring (test oracle + tiny catalogs).
    pub fn score_exhaustive(&self, query: &str, k: usize) -> Vec<(u32, f32)> {
        self.score_exhaustive_filtered(query, k, None)
    }

    /// Block-Max WAND top-k. Falls back to exhaustive when the query has
    /// fewer than two posting lists (WAND has nothing to skip).
    pub fn search(&self, query: &str, k: usize) -> Vec<(u32, f32)> {
        self.search_filtered(query, k, None)
    }

    /// Same as [`search`], with an optional RBAC allow-mask (true = visible).
    pub fn search_filtered(
        &self,
        query: &str,
        k: usize,
        allowed: Option<&[bool]>,
    ) -> Vec<(u32, f32)> {
        let q = self.query_terms(query);
        if q.is_empty() || k == 0 {
            return Vec::new();
        }
        if q.len() == 1 || self.n_docs <= 64 {
            return self.score_exhaustive_filtered(query, k, allowed);
        }
        self.block_max_wand(&q, k, allowed)
    }

    fn score_exhaustive_filtered(
        &self,
        query: &str,
        k: usize,
        allowed: Option<&[bool]>,
    ) -> Vec<(u32, f32)> {
        let terms = self.query_terms(query);
        if terms.is_empty() || k == 0 {
            return Vec::new();
        }
        let mut scores = vec![0.0f32; self.n_docs as usize];
        for (tid, _) in &terms {
            let pl = &self.postings[*tid];
            let idf = self.idf[*tid];
            for i in 0..pl.docs.len() {
                let d = pl.docs[i] as usize;
                if !doc_allowed(allowed, d) {
                    continue;
                }
                scores[d] += term_score(idf, pl.tfs[i], self.norms[d]);
            }
        }
        topk_from_scores(&scores, k)
    }

    fn block_max_wand(
        &self,
        q: &[(usize, f32)],
        k: usize,
        allowed: Option<&[bool]>,
    ) -> Vec<(u32, f32)> {
        let m = q.len();
        let mut cursors: Vec<Cursor> = (0..m).map(|i| Cursor { term: i, pos: 0 }).collect();
        // Min-heap of (score, doc) via inverted float bits: we store negatives in a max-heap.
        let mut heap: Vec<(u32, f32)> = Vec::with_capacity(k);
        let mut threshold = 0.0f32;

        loop {
            cursors.retain(|c| {
                let tid = q[c.term].0;
                c.pos < self.postings[tid].docs.len()
            });
            if cursors.is_empty() {
                break;
            }
            cursors.sort_by_key(|c| {
                let tid = q[c.term].0;
                self.postings[tid].docs[c.pos]
            });

            let mut acc_max = 0.0f32;
            let mut pivot = None;
            for (i, c) in cursors.iter().enumerate() {
                acc_max += self.postings[q[c.term].0].max_score;
                if acc_max > threshold {
                    pivot = Some(i);
                    break;
                }
            }
            let Some(pidx) = pivot else {
                break;
            };
            let pivot_tid = q[cursors[pidx].term].0;
            let pivot_doc = self.postings[pivot_tid].docs[cursors[pidx].pos];

            // Block-max check on the prefix up to pivot.
            let mut block_sum = 0.0f32;
            for c in cursors.iter().take(pidx + 1) {
                let pl = &self.postings[q[c.term].0];
                let blk = c.pos / BLOCK;
                block_sum += pl.block_max.get(blk).copied().unwrap_or(0.0);
            }
            if block_sum <= threshold {
                // Advance the first cursor past this block.
                let c0 = &mut cursors[0];
                let pl = &self.postings[q[c0.term].0];
                let blk = c0.pos / BLOCK;
                let next = ((blk + 1) * BLOCK).min(pl.docs.len());
                c0.pos = next;
                continue;
            }

            if self.postings[q[cursors[0].term].0].docs[cursors[0].pos] == pivot_doc {
                // Fully aligned: exact score.
                let mut score = 0.0f32;
                for c in &mut cursors {
                    let tid = q[c.term].0;
                    let pl = &self.postings[tid];
                    if c.pos < pl.docs.len() && pl.docs[c.pos] == pivot_doc {
                        score += term_score(
                            self.idf[tid],
                            pl.tfs[c.pos],
                            self.norms[pivot_doc as usize],
                        );
                        c.pos += 1;
                    }
                }
                if doc_allowed(allowed, pivot_doc as usize) {
                    push_heap(&mut heap, k, pivot_doc, score, &mut threshold);
                }
            } else {
                // Skip first cursor toward pivot.
                let c0 = &mut cursors[0];
                let pl = &self.postings[q[c0.term].0];
                c0.pos = lower_bound_docs(&pl.docs, c0.pos, pivot_doc);
            }
        }

        heap.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(Ordering::Equal)
                .then(a.0.cmp(&b.0))
        });
        heap
    }
}

#[inline]
fn doc_allowed(allowed: Option<&[bool]>, doc: usize) -> bool {
    match allowed {
        Some(mask) => mask.get(doc).copied().unwrap_or(false),
        None => true,
    }
}

fn posting_has(pl: &PostingList, doc: u32) -> bool {
    pl.docs.binary_search(&doc).is_ok()
}

fn lower_bound_docs(docs: &[u32], from: usize, target: u32) -> usize {
    let slice = &docs[from..];
    from + slice.partition_point(|&d| d < target)
}

fn push_heap(heap: &mut Vec<(u32, f32)>, k: usize, doc: u32, score: f32, threshold: &mut f32) {
    if score <= 0.0 {
        return;
    }
    if heap.len() < k {
        heap.push((doc, score));
        if heap.len() == k {
            *threshold = heap.iter().map(|x| x.1).fold(f32::MAX, |a, b| a.min(b));
        }
        return;
    }
    if score <= *threshold {
        return;
    }
    if let Some((idx, _)) = heap
        .iter()
        .enumerate()
        .min_by(|a, b| a.1 .1.partial_cmp(&b.1 .1).unwrap_or(Ordering::Equal))
    {
        heap[idx] = (doc, score);
        *threshold = heap.iter().map(|x| x.1).fold(f32::MAX, |a, b| a.min(b));
    }
}

fn topk_from_scores(scores: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut heap: Vec<(u32, f32)> = Vec::with_capacity(k);
    let mut threshold = 0.0f32;
    for (i, &s) in scores.iter().enumerate() {
        push_heap(&mut heap, k, i as u32, s, &mut threshold);
    }
    heap.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });
    heap
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::generate_catalog;

    #[test]
    fn name_match_ranks_first() {
        let tools = generate_catalog(200);
        let idx = Bm25Index::build(&tools);
        let hits = idx.search("stripe create refund", 5);
        assert!(!hits.is_empty());
        let top = &tools[hits[0].0 as usize];
        assert_eq!(top.qualified_name(), "stripe.create_refund");
    }

    #[test]
    fn wand_matches_exhaustive_topk() {
        let tools = generate_catalog(500);
        let idx = Bm25Index::build(&tools);
        for q in [
            "refund a duplicate card charge",
            "open a github pull request",
            "kubernetes rollout restart",
            "send slack message",
            "postgres explain query",
        ] {
            let a = idx.search(q, 10);
            let b = idx.score_exhaustive(q, 10);
            let ids_a: Vec<u32> = a.iter().map(|x| x.0).collect();
            let ids_b: Vec<u32> = b.iter().map(|x| x.0).collect();
            assert_eq!(ids_a, ids_b, "mismatch on {q}");
            for (x, y) in a.iter().zip(b.iter()) {
                assert!((x.1 - y.1).abs() < 1e-4, "{} vs {}", x.1, y.1);
            }
        }
    }
}
