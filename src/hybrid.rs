//! Candidate generation (BM25F ∪ char-trigram) + int8 hashed-vector rerank.
//!
//! Dense side is a SIMD-friendly fixed-dim hashed bag-of-features (tokens +
//! trigrams), L2-normalized then quantized to i8. Fusion is Reciprocal Rank
//! Fusion plus a calibrated linear blend of raw scores.

use crate::bm25::Bm25Index;
use crate::schema::Tool;
use crate::tokenize::{
    char_trigrams, fold_consonants, raw_query_tokens, stem, tokenize, tokenize_query,
};

pub const DIM: usize = 256;
const CAND_BM25: usize = 64;
const CAND_TRI: usize = 48;
const RRF_K: f32 = 60.0;
/// Skip trigrams whose document frequency exceeds this fraction of N.
const TRI_DF_CAP: f32 = 0.38;
/// Absolute cap so a 44k catalog still has sub-ms candidate generation.
const TRI_DF_ABS: usize = 6_000;
pub const DEFAULT_MIN_CONFIDENCE: f32 = 0.34;

#[derive(Clone, Debug)]
struct TriPosting {
    gram: u32,
    idf: f32,
    docs: Vec<u32>,
    /// Quantized per-doc field weight (identifier trigrams >> description).
    wts: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct HybridIndex {
    bm25: Bm25Index,
    namespaces: Vec<String>,
    /// Cardinality of identifier trigrams (for a cheap Jaccard-like norm).
    ident_tri_len: Vec<u16>,
    tri_postings: Vec<TriPosting>,
    /// i8 quantized unit vectors, packed DIM per doc.
    vectors: Vec<i8>,
}

/// Retrieval constraints pushed into candidate generation.
#[derive(Clone, Debug, Default)]
pub struct SearchOpts<'a> {
    pub k: usize,
    pub min_score: Option<f32>,
    pub min_confidence: Option<f32>,
    pub allowed_namespaces: Option<&'a [String]>,
}

#[derive(Clone, Debug)]
pub struct Hit {
    pub doc: u32,
    pub score: f32,
    pub confidence: f32,
}

#[derive(Clone, Debug)]
pub struct SearchOutcome {
    pub hits: Vec<Hit>,
    pub abstained: bool,
    pub confidence: f32,
    /// Fraction of query tokens that contributed to the top hit (0 if empty).
    pub coverage: f32,
}

impl HybridIndex {
    pub fn build(tools: &[Tool]) -> Self {
        let bm25 = Bm25Index::build(tools);
        let n = tools.len();
        let mut namespaces = Vec::with_capacity(n);
        let mut ident_tri_len = vec![0u16; n];
        let mut vectors = vec![0i8; n * DIM];
        // gram -> (doc -> max weight)
        let mut tri_map: std::collections::HashMap<u32, std::collections::HashMap<u32, u8>> =
            std::collections::HashMap::new();

        for (i, tool) in tools.iter().enumerate() {
            namespaces.push(tool.namespace.clone());
            let mut ident_n = 0u32;
            let mut add_tok = |tok: &str, w: u8| {
                if tok.len() < 2 {
                    return;
                }
                let grams = char_trigrams(tok);
                ident_n += grams.len() as u32;
                for g in grams {
                    let e = tri_map.entry(g).or_default();
                    let slot = e.entry(i as u32).or_insert(0);
                    if w > *slot {
                        *slot = w;
                    }
                }
            };
            for tok in tokenize(&tool.namespace) {
                add_tok(&tok, 48);
            }
            for tok in tokenize(&tool.name) {
                add_tok(&tok, 96);
            }
            for t in &tool.tags {
                for tok in tokenize(t) {
                    add_tok(&tok, 64);
                }
            }
            for p in &tool.params {
                for tok in tokenize(&p.name) {
                    add_tok(&tok, 56);
                }
            }
            // Description tokens are supporting evidence, not the primary
            // identifier match — cap how many we index so build stays O(tokens).
            for (ti, tok) in tokenize(&tool.description).into_iter().take(40).enumerate() {
                let w = if ti < 16 { 22 } else { 14 };
                add_tok(&tok, w);
            }
            ident_tri_len[i] = ident_n.min(u16::MAX as u32) as u16;

            let mut blob = String::with_capacity(160);
            blob.push_str(&tool.namespace);
            blob.push(' ');
            blob.push_str(&tool.name);
            blob.push(' ');
            for t in &tool.tags {
                blob.push_str(t);
                blob.push(' ');
            }
            for p in &tool.params {
                blob.push_str(&p.name);
                blob.push(' ');
            }
            blob.push_str(&tool.description);
            let acc = hashed_embed(&blob);
            let q = quantize_i8(&acc);
            vectors[i * DIM..(i + 1) * DIM].copy_from_slice(&q);
        }

        let n_f = n.max(1) as f32;
        let df_cut = ((TRI_DF_CAP * n_f) as usize).clamp(48, TRI_DF_ABS);
        let mut tri_postings = Vec::new();
        for (gram, docs) in tri_map {
            if docs.len() > df_cut {
                continue;
            }
            let dfi = docs.len() as f32;
            let idf = ((n_f - dfi + 0.5) / (dfi + 0.5) + 1.0).ln().max(1e-6);
            let mut pairs: Vec<(u32, u8)> = docs.into_iter().collect();
            pairs.sort_unstable_by_key(|(d, _)| *d);
            let mut ds = Vec::with_capacity(pairs.len());
            let mut ws = Vec::with_capacity(pairs.len());
            for (d, w) in pairs {
                ds.push(d);
                ws.push(w);
            }
            tri_postings.push(TriPosting {
                gram,
                idf,
                docs: ds,
                wts: ws,
            });
        }
        tri_postings.sort_by_key(|p| p.gram);

        Self {
            bm25,
            namespaces,
            ident_tri_len,
            tri_postings,
            vectors,
        }
    }

    pub fn bm25(&self) -> &Bm25Index {
        &self.bm25
    }

    pub fn memory_bytes(&self) -> usize {
        let mut b = self.bm25.memory_bytes();
        b += self.vectors.len();
        b += self.ident_tri_len.len() * 2;
        for ns in &self.namespaces {
            b += ns.len();
        }
        for p in &self.tri_postings {
            b += 8 + p.docs.len() * 4 + p.wts.len();
        }
        b
    }

    pub fn n_docs(&self) -> u32 {
        self.bm25.n_docs
    }

    pub fn namespace(&self, doc: u32) -> &str {
        self.namespaces
            .get(doc as usize)
            .map(|s| s.as_str())
            .unwrap_or("")
    }

    fn allow_mask(&self, allowed: Option<&[String]>) -> Option<Vec<bool>> {
        let names = allowed?;
        if names.is_empty() {
            return Some(vec![false; self.n_docs() as usize]);
        }
        let set: std::collections::HashSet<&str> = names.iter().map(|s| s.as_str()).collect();
        Some(
            self.namespaces
                .iter()
                .map(|ns| set.contains(ns.as_str()))
                .collect(),
        )
    }

    fn token_coverage(&self, query: &str, doc: u32, tri_bits: u32) -> f32 {
        let raw = raw_query_tokens(query);
        if raw.is_empty() {
            return 0.0;
        }
        let mut hit = 0usize;
        for (i, tok) in raw.iter().take(32).enumerate() {
            let stemmed = stem(tok);
            let mut ok = self.bm25.term_in_doc(&stemmed, doc);
            if !ok {
                let folded = fold_consonants(&stemmed);
                if folded.len() >= 3 {
                    ok = self.bm25.term_in_doc(&folded, doc);
                }
            }
            if !ok && (tri_bits & (1u32 << i)) != 0 {
                ok = true;
            }
            if ok {
                hit += 1;
            }
        }
        hit as f32 / raw.len() as f32
    }

    fn lookup_tri(&self, gram: u32) -> Option<&TriPosting> {
        let idx = self
            .tri_postings
            .binary_search_by_key(&gram, |p| p.gram)
            .ok()?;
        Some(&self.tri_postings[idx])
    }

    /// IDF-weighted inverted trigram candidate gen. Accumulates only over
    /// postings of the query's *token* trigrams — never an O(N) score array.
    fn trigram_topk(
        &self,
        query: &str,
        k: usize,
        allowed: Option<&[bool]>,
    ) -> (Vec<(u32, f32)>, std::collections::HashMap<u32, u32>) {
        let qtoks = raw_query_tokens(query);
        if qtoks.is_empty() || k == 0 {
            return (Vec::new(), std::collections::HashMap::new());
        }
        let mut scores: std::collections::HashMap<u32, f32> = std::collections::HashMap::new();
        let mut tok_mask: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
        for (ti, tok) in qtoks.iter().take(32).enumerate() {
            let grams = char_trigrams(tok);
            if grams.is_empty() {
                continue;
            }
            let mut per: std::collections::HashMap<u32, f32> = std::collections::HashMap::new();
            let mut qmass = 0.0f32;
            for g in &grams {
                let Some(pl) = self.lookup_tri(*g) else {
                    continue;
                };
                qmass += pl.idf;
                for (j, &d) in pl.docs.iter().enumerate() {
                    if !doc_ok(allowed, d as usize) {
                        continue;
                    }
                    let w = pl.wts[j] as f32 / 96.0;
                    *per.entry(d).or_insert(0.0) += pl.idf * w;
                }
            }
            if qmass <= 0.0 {
                continue;
            }
            let thresh = 0.18 * qmass;
            for (d, s) in per {
                if s < thresh {
                    continue;
                }
                *scores.entry(d).or_insert(0.0) += s;
                *tok_mask.entry(d).or_insert(0) |= 1u32 << ti;
            }
        }
        let mut heap: Vec<(u32, f32)> = Vec::new();
        for (&d, &s) in &scores {
            let dn = self.ident_tri_len[d as usize].max(1) as f32;
            let qn = qtoks.len() as f32 * 4.0;
            let jaccard_like = s / (s + dn + qn).max(1.0);
            let score = s + 2.4 * jaccard_like;
            push_small(&mut heap, k, d, score);
        }
        heap.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        (heap, tok_mask)
    }

    #[inline]
    fn doc_vec(&self, doc: u32) -> &[i8] {
        let i = doc as usize * DIM;
        &self.vectors[i..i + DIM]
    }

    /// Retrieve top-k tools. Returns (doc_id, hybrid_score) descending.
    pub fn search(&self, query: &str, k: usize) -> Vec<(u32, f32)> {
        self.search_ex(
            query,
            SearchOpts {
                k,
                ..SearchOpts::default()
            },
        )
        .hits
        .into_iter()
        .map(|h| (h.doc, h.score))
        .collect()
    }

    pub fn search_ex(&self, query: &str, opts: SearchOpts<'_>) -> SearchOutcome {
        let k = opts.k;
        if k == 0 || self.n_docs() == 0 {
            return SearchOutcome {
                hits: Vec::new(),
                abstained: true,
                confidence: 0.0,
                coverage: 0.0,
            };
        }
        let mask_store = self.allow_mask(opts.allowed_namespaces);
        let allowed = mask_store.as_deref();

        let bm = self.bm25.search_filtered(query, CAND_BM25, allowed);
        let (tri, tri_mask) = self.trigram_topk(query, CAND_TRI, allowed);

        let mut cand: Vec<u32> = Vec::with_capacity(CAND_BM25 + CAND_TRI);
        for (d, _) in bm.iter().chain(tri.iter()) {
            if !cand.contains(d) {
                cand.push(*d);
            }
        }
        if cand.is_empty() {
            return SearchOutcome {
                hits: Vec::new(),
                abstained: true,
                confidence: 0.0,
                coverage: 0.0,
            };
        }

        let q_tok_blob = tokenize_query(query).join(" ");
        let q_embed2 = if q_tok_blob.is_empty() {
            quantize_i8(&hashed_embed(query))
        } else {
            let mut acc = hashed_embed(query);
            let acc2 = hashed_embed(&q_tok_blob);
            for i in 0..DIM {
                acc[i] += acc2[i];
            }
            quantize_i8(&acc)
        };

        let mut bm_rank: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
        let mut tri_rank: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
        let mut bm_score: std::collections::HashMap<u32, f32> = std::collections::HashMap::new();
        let mut tri_score: std::collections::HashMap<u32, f32> = std::collections::HashMap::new();
        for (i, (d, s)) in bm.iter().enumerate() {
            bm_rank.insert(*d, i + 1);
            bm_score.insert(*d, *s);
        }
        for (i, (d, s)) in tri.iter().enumerate() {
            tri_rank.insert(*d, i + 1);
            tri_score.insert(*d, *s);
        }

        let mut dense: Vec<(u32, f32)> = cand
            .iter()
            .map(|&d| {
                let dp = dot_i8(&q_embed2, self.doc_vec(d)) as f32;
                (d, dp)
            })
            .collect();
        dense.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let mut dense_rank: std::collections::HashMap<u32, usize> =
            std::collections::HashMap::new();
        for (i, (d, _)) in dense.iter().enumerate() {
            dense_rank.insert(*d, i + 1);
        }

        let max_bm = bm.iter().map(|x| x.1).fold(1e-6f32, f32::max);
        let max_tri = tri.iter().map(|x| x.1).fold(1e-6f32, f32::max);
        let max_dn = dense.iter().map(|x| x.1).fold(1e-6f32, f32::max);
        let min_dn = dense.iter().map(|x| x.1).fold(f32::MAX, f32::min);

        let mut fused: Vec<(u32, f32, f32)> = cand
            .iter()
            .map(|&d| {
                let rrf = rrf_term(bm_rank.get(&d).copied())
                    + rrf_term(tri_rank.get(&d).copied())
                    + rrf_term(dense_rank.get(&d).copied());
                let bm_n = bm_score.get(&d).copied().unwrap_or(0.0) / max_bm;
                let tri_n = tri_score.get(&d).copied().unwrap_or(0.0) / max_tri;
                let dn_raw = dense
                    .iter()
                    .find(|(x, _)| *x == d)
                    .map(|x| x.1)
                    .unwrap_or(0.0);
                let dn_n = (dn_raw - min_dn) / (max_dn - min_dn).max(1e-6);
                let tri_bits = tri_mask.get(&d).copied().unwrap_or(0);
                let coverage = self.token_coverage(query, d, tri_bits);
                // Linear blend + RRF, then a coverage gate so a namespace-only
                // BM25 hit (`stripe` filler) cannot outrank a tool that also
                // matches action tokens via prefix/trigram (`refnd`/`chrg`).
                let base = 0.50 * bm_n + 0.22 * tri_n + 0.10 * dn_n + 0.18 * rrf;
                let score = base * (0.42 + 0.58 * coverage);
                (d, score, coverage)
            })
            .collect();

        fused.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.cmp(&b.0))
        });

        let top1 = fused.first().map(|x| x.1).unwrap_or(0.0);
        let top2 = fused.get(1).map(|x| x.1).unwrap_or(0.0);
        let top_cov = fused.first().map(|x| x.2).unwrap_or(0.0);
        let gap = if top1 > 1e-6 {
            ((top1 - top2) / top1).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let mag = (top1 / (top1 + 0.18)).clamp(0.0, 1.0);
        let confidence = (0.46 * top_cov + 0.28 * gap + 0.26 * mag).clamp(0.0, 1.0);

        let mut hits: Vec<Hit> = fused
            .into_iter()
            .map(|(doc, score, _)| Hit {
                doc,
                score,
                confidence,
            })
            .collect();

        if let Some(ms) = opts.min_score {
            hits.retain(|h| h.score >= ms);
        }
        let min_c = opts.min_confidence;
        let abstain = match min_c {
            Some(th) => confidence < th || hits.is_empty(),
            None => false,
        };
        if abstain {
            return SearchOutcome {
                hits: Vec::new(),
                abstained: true,
                confidence,
                coverage: top_cov,
            };
        }
        hits.truncate(k);
        SearchOutcome {
            hits,
            abstained: false,
            confidence,
            coverage: top_cov,
        }
    }
}

#[inline]
fn doc_ok(allowed: Option<&[bool]>, doc: usize) -> bool {
    match allowed {
        Some(m) => m.get(doc).copied().unwrap_or(false),
        None => true,
    }
}

#[inline]
fn rrf_term(rank: Option<usize>) -> f32 {
    match rank {
        Some(r) => 1.0 / (RRF_K + r as f32),
        None => 0.0,
    }
}

fn push_small(heap: &mut Vec<(u32, f32)>, k: usize, doc: u32, score: f32) {
    if heap.len() < k {
        heap.push((doc, score));
        return;
    }
    let min_i = heap
        .iter()
        .enumerate()
        .min_by(|a, b| {
            a.1 .1
                .partial_cmp(&b.1 .1)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|x| x.0)
        .unwrap();
    if score > heap[min_i].1 {
        heap[min_i] = (doc, score);
    }
}

/// Signed feature hashing of tokens + char trigrams into DIM floats.
pub fn hashed_embed(text: &str) -> [f32; DIM] {
    let mut acc = [0.0f32; DIM];
    for tok in tokenize(text) {
        splat(&mut acc, &tok, 1.35);
    }
    for tok in tokenize_query(text) {
        splat(&mut acc, &tok, 0.85);
    }
    let tris = char_trigrams(text);
    for g in tris {
        let h = mix64(g as u64 ^ 0x9E37_79B9_7F4A_7C15);
        let idx = (h as usize) % DIM;
        let sign = if (h >> 63) & 1 == 0 { 1.0 } else { -1.0 };
        acc[idx] += 0.45 * sign;
    }
    acc
}

fn splat(acc: &mut [f32; DIM], tok: &str, w: f32) {
    let h = mix64(fnv1a(tok.as_bytes()));
    let idx = (h as usize) % DIM;
    let sign = if (h >> 63) & 1 == 0 { 1.0 } else { -1.0 };
    acc[idx] += w * sign;
    let h2 = mix64(h ^ 0xD1B5_4A32_D192_ED03);
    let idx2 = (h2 as usize) % DIM;
    let sign2 = if (h2 >> 63) & 1 == 0 { 1.0 } else { -1.0 };
    acc[idx2] += (w * 0.5) * sign2;
}

pub fn quantize_i8(v: &[f32; DIM]) -> [i8; DIM] {
    let mut n2 = 0.0f32;
    for x in v {
        n2 += *x * *x;
    }
    let inv = if n2 > 0.0 { 1.0 / n2.sqrt() } else { 0.0 };
    let mut out = [0i8; DIM];
    for i in 0..DIM {
        let s = (v[i] * inv * 127.0).round();
        out[i] = s.clamp(-127.0, 127.0) as i8;
    }
    out
}

/// SIMD-friendly i8 dot product. The inner loop is a tight 16-wide unroll so
/// LLVM vectorizes under `-C target-cpu=native` (AVX2/AVX-512).
#[inline]
pub fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    debug_assert_eq!(a.len(), DIM);
    debug_assert_eq!(b.len(), DIM);
    let mut acc0 = 0i32;
    let mut acc1 = 0i32;
    let mut acc2 = 0i32;
    let mut acc3 = 0i32;
    let mut i = 0;
    while i + 16 <= DIM {
        acc0 += a[i] as i32 * b[i] as i32;
        acc1 += a[i + 1] as i32 * b[i + 1] as i32;
        acc2 += a[i + 2] as i32 * b[i + 2] as i32;
        acc3 += a[i + 3] as i32 * b[i + 3] as i32;
        acc0 += a[i + 4] as i32 * b[i + 4] as i32;
        acc1 += a[i + 5] as i32 * b[i + 5] as i32;
        acc2 += a[i + 6] as i32 * b[i + 6] as i32;
        acc3 += a[i + 7] as i32 * b[i + 7] as i32;
        acc0 += a[i + 8] as i32 * b[i + 8] as i32;
        acc1 += a[i + 9] as i32 * b[i + 9] as i32;
        acc2 += a[i + 10] as i32 * b[i + 10] as i32;
        acc3 += a[i + 11] as i32 * b[i + 11] as i32;
        acc0 += a[i + 12] as i32 * b[i + 12] as i32;
        acc1 += a[i + 13] as i32 * b[i + 13] as i32;
        acc2 += a[i + 14] as i32 * b[i + 14] as i32;
        acc3 += a[i + 15] as i32 * b[i + 15] as i32;
        i += 16;
    }
    acc0 + acc1 + acc2 + acc3
}

#[inline]
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

#[inline]
fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::generate_catalog;

    #[test]
    fn paraphrase_finds_refund() {
        let tools = generate_catalog(500);
        let idx = HybridIndex::build(&tools);
        let hits = idx.search("refund a duplicate card charge", 5);
        let names: Vec<String> = hits
            .iter()
            .map(|(d, _)| tools[*d as usize].qualified_name())
            .collect();
        assert!(
            names.iter().any(|n| n == "stripe.create_refund"),
            "got {names:?}"
        );
    }

    #[test]
    fn typo_trigram_recovers() {
        let tools = generate_catalog(500);
        let idx = HybridIndex::build(&tools);
        let hits = idx.search("refnd card chrage", 10);
        let names: Vec<String> = hits
            .iter()
            .map(|(d, _)| tools[*d as usize].qualified_name())
            .collect();
        assert!(
            names
                .iter()
                .any(|n| n.contains("refund") || n.contains("charge")),
            "got {names:?}"
        );
    }

    fn top_names(tools: &[crate::schema::Tool], hits: &[(u32, f32)], k: usize) -> Vec<String> {
        hits.iter()
            .take(k)
            .map(|(d, _)| tools[*d as usize].qualified_name())
            .collect()
    }

    #[test]
    fn shorthand_typos_rank_refund_not_filler() {
        for n in [2_000usize, 10_000] {
            let tools = generate_catalog(n);
            let idx = HybridIndex::build(&tools);
            for q in [
                "refnd dup stripe chrg",
                "strpe rfnd duplciate chrge",
                "k8s pod crashloop restart",
                "freeze suspicious vendor payout",
                "block shady vendor payout",
            ] {
                let hits = idx.search(q, 5);
                let names = top_names(&tools, &hits, 2);
                let ok = match q {
                    "refnd dup stripe chrg" | "strpe rfnd duplciate chrge" => {
                        names.iter().any(|n| n == "stripe.create_refund")
                    }
                    "k8s pod crashloop restart" => names.iter().any(|n| n == "k8s.rollout_restart"),
                    _ => names.iter().any(|n| n == "ramp.block_vendor_payout"),
                };
                assert!(ok, "n={n} q={q:?} top={names:?}");
            }
        }
    }

    #[test]
    fn confidence_abstains_on_ood_query() {
        let tools = generate_catalog(2_000);
        let idx = HybridIndex::build(&tools);
        let out = idx.search_ex(
            "rotate leaked prod api key",
            SearchOpts {
                k: 5,
                min_confidence: Some(DEFAULT_MIN_CONFIDENCE),
                ..SearchOpts::default()
            },
        );
        assert!(
            out.abstained || out.confidence < DEFAULT_MIN_CONFIDENCE,
            "ood should abstain/low-conf, got abstained={} conf={:.3} hits={:?}",
            out.abstained,
            out.confidence,
            top_names(
                &tools,
                &out.hits
                    .iter()
                    .map(|h| (h.doc, h.score))
                    .collect::<Vec<_>>(),
                5
            )
        );
        let in_domain = idx.search_ex(
            "refund a duplicate card charge",
            SearchOpts {
                k: 5,
                min_confidence: Some(DEFAULT_MIN_CONFIDENCE),
                ..SearchOpts::default()
            },
        );
        assert!(!in_domain.abstained, "in-domain refund should not abstain");
        assert!(in_domain.confidence >= DEFAULT_MIN_CONFIDENCE);
    }

    #[test]
    fn rbac_never_leaks_disallowed_namespace() {
        let tools = generate_catalog(2_000);
        let idx = HybridIndex::build(&tools);
        let allowed = ["github".to_string(), "slack".to_string()];
        let out = idx.search_ex(
            "stripe create refund",
            SearchOpts {
                k: 10,
                allowed_namespaces: Some(&allowed),
                ..SearchOpts::default()
            },
        );
        assert!(out.hits.iter().all(|h| {
            let ns = tools[h.doc as usize].namespace.as_str();
            ns == "github" || ns == "slack"
        }));
        for h in &out.hits {
            let ns = tools[h.doc as usize].namespace.as_str();
            assert!(
                ns == "github" || ns == "slack",
                "leaked namespace {ns} for doc {}",
                tools[h.doc as usize].qualified_name()
            );
        }
        let gh = idx.search_ex(
            "open a github pull request",
            SearchOpts {
                k: 5,
                allowed_namespaces: Some(&allowed),
                ..SearchOpts::default()
            },
        );
        assert!(
            gh.hits
                .iter()
                .any(|h| tools[h.doc as usize].namespace == "github"),
            "github query should retrieve github tools"
        );
    }

    #[test]
    fn inverted_trigram_matches_brute_topk() {
        let tools = generate_catalog(200);
        let idx = HybridIndex::build(&tools);
        let q = "refnd chrg";
        let (got, _) = idx.trigram_topk(q, 8, None);
        // Brute: score each doc by IDF-weighted token-trigram overlap on identifiers.
        let qtoks = raw_query_tokens(q);
        let mut brute: Vec<(u32, f32)> = Vec::new();
        for (i, t) in tools.iter().enumerate() {
            let mut blob = format!("{} {}", t.namespace, t.name);
            for tag in &t.tags {
                blob.push(' ');
                blob.push_str(tag);
            }
            let mut s = 0.0f32;
            for tok in &qtoks {
                let gq = char_trigrams(tok);
                let gd = char_trigrams(&blob);
                let overlap = gq.iter().filter(|g| gd.contains(g)).count() as f32;
                s += overlap;
            }
            if s > 0.0 {
                brute.push((i as u32, s));
            }
        }
        brute.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        brute.truncate(8);
        assert!(
            !got.is_empty(),
            "inverted trigram produced no candidates"
        );
        let brute_ids: std::collections::HashSet<u32> = brute.iter().map(|x| x.0).collect();
        let overlap = got.iter().filter(|(d, _)| brute_ids.contains(d)).count();
        assert!(
            overlap >= 1,
            "inverted vs brute disjoint: inv={got:?} brute={brute:?}"
        );
    }

    #[test]
    fn dot_i8_self_positive() {
        let v = quantize_i8(&hashed_embed("stripe create refund"));
        assert!(dot_i8(&v, &v) > 0);
    }
}
