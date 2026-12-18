//! Candidate generation (BM25F ∪ char-trigram) + int8 hashed-vector rerank.
//!
//! Dense side is a SIMD-friendly fixed-dim hashed bag-of-features (tokens +
//! trigrams), L2-normalized then quantized to i8. Fusion is Reciprocal Rank
//! Fusion plus a calibrated linear blend of raw scores.

use crate::bm25::Bm25Index;
use crate::schema::Tool;
use crate::tokenize::{char_trigrams, tokenize, tokenize_query};

pub const DIM: usize = 256;
const CAND_BM25: usize = 64;
const CAND_TRI: usize = 48;
const RRF_K: f32 = 60.0;

#[derive(Clone, Debug)]
pub struct HybridIndex {
    bm25: Bm25Index,
    /// Sorted unique char-trigram ids per document.
    doc_tris: Vec<Vec<u32>>,
    tri_postings: Vec<(u32, Vec<u32>)>,
    /// i8 quantized unit vectors, packed DIM per doc.
    vectors: Vec<i8>,
}

impl HybridIndex {
    pub fn build(tools: &[Tool]) -> Self {
        let bm25 = Bm25Index::build(tools);
        let mut doc_tris = Vec::with_capacity(tools.len());
        let mut tri_map: std::collections::HashMap<u32, Vec<u32>> =
            std::collections::HashMap::new();
        let mut vectors = vec![0i8; tools.len() * DIM];

        for (i, tool) in tools.iter().enumerate() {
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

            let tris = char_trigrams(&blob);
            for &g in &tris {
                tri_map.entry(g).or_default().push(i as u32);
            }
            doc_tris.push(tris);

            let acc = hashed_embed(&blob);
            let q = quantize_i8(&acc);
            vectors[i * DIM..(i + 1) * DIM].copy_from_slice(&q);
        }

        let mut tri_postings: Vec<(u32, Vec<u32>)> = tri_map.into_iter().collect();
        tri_postings.sort_by_key(|(g, _)| *g);

        Self {
            bm25,
            doc_tris,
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
        for t in &self.doc_tris {
            b += t.len() * 4;
        }
        for (_, p) in &self.tri_postings {
            b += 4 + p.len() * 4;
        }
        b
    }

    pub fn n_docs(&self) -> u32 {
        self.bm25.n_docs
    }

    fn trigram_topk(&self, query: &str, k: usize) -> Vec<(u32, f32)> {
        let qtri = char_trigrams(query);
        if qtri.is_empty() || k == 0 {
            return Vec::new();
        }
        let n = self.n_docs() as usize;
        let mut scores = vec![0.0f32; n];
        for g in &qtri {
            if let Ok(idx) = self.tri_postings.binary_search_by_key(g, |(tg, _)| *tg) {
                for &d in &self.tri_postings[idx].1 {
                    scores[d as usize] += 1.0;
                }
            }
        }
        let qn = qtri.len() as f32;
        let mut heap: Vec<(u32, f32)> = Vec::new();
        for (i, s) in scores.iter().enumerate() {
            if *s <= 0.0 {
                continue;
            }
            let overlap = *s / qn;
            // Length-normalize vs doc trigram cardinality so huge descriptions
            // don't dominate short identifier matches.
            let dn = self.doc_tris[i].len().max(1) as f32;
            let jaccard_like = *s / (qn + dn - *s).max(1.0);
            let score = 0.65 * overlap + 0.35 * jaccard_like;
            push_small(&mut heap, k, i as u32, score);
        }
        heap.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        heap
    }

    #[inline]
    fn doc_vec(&self, doc: u32) -> &[i8] {
        let i = doc as usize * DIM;
        &self.vectors[i..i + DIM]
    }

    /// Retrieve top-k tools. Returns (doc_id, hybrid_score) descending.
    pub fn search(&self, query: &str, k: usize) -> Vec<(u32, f32)> {
        if k == 0 || self.n_docs() == 0 {
            return Vec::new();
        }
        let bm = self.bm25.search(query, CAND_BM25);
        let tri = self.trigram_topk(query, CAND_TRI);

        let mut cand: Vec<u32> = Vec::with_capacity(CAND_BM25 + CAND_TRI);
        for (d, _) in bm.iter().chain(tri.iter()) {
            if !cand.contains(d) {
                cand.push(*d);
            }
        }
        if cand.is_empty() {
            // Extreme OOV: fall back to trigram-only over all docs already empty,
            // so return nothing rather than invent hits.
            return Vec::new();
        }

        let q_embed = quantize_i8(&hashed_embed(query));
        // Also mix tokenized query text (abbrev expansion) into the embedding.
        let q_tok_blob = tokenize_query(query).join(" ");
        let q_embed2 = if q_tok_blob.is_empty() {
            q_embed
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

        let mut fused: Vec<(u32, f32)> = cand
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
                // Calibrated linear blend + RRF. Weights chosen so paraphrase
                // queries can surface from dense/trigram when BM25 is weak,
                // without drowning exact identifier hits.
                let score = 0.56 * bm_n + 0.12 * tri_n + 0.16 * dn_n + 0.16 * rrf;
                (d, score)
            })
            .collect();

        fused.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.cmp(&b.0))
        });
        fused.truncate(k);
        fused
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

    #[test]
    fn dot_i8_self_positive() {
        let v = quantize_i8(&hashed_embed("stripe create refund"));
        assert!(dot_i8(&v, &v) > 0);
    }
}
