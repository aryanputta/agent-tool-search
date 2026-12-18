# tool-search

Specialized retrieval over MCP / OpenAPI **tool schemas**, so an agent loads a handful of tools per turn instead of stuffing 1,000–5,000 JSON schemas into the context window — or asking the model to grep a filesystem of specs.

This is a retrieval problem (field-weighted lexical matching, typos/abbreviations, paraphrase) sitting on the hot path of every tool-using agent. The implementation is a small Rust crate: inverted index, Block-Max WAND, character trigrams, int8 hashed-vector rerank. No embeddings service, no GPU, no invented metrics.

## The bottleneck

| Approach | What the model sees | Failure mode |
| --- | --- | --- |
| Full catalog dump | every tool JSON, every turn | prompt tokens scale with *N*; p50/p99 and $ follow |
| “Just grep the JSON” | still the whole corpus, plus a linear scan | substring hits; weak ranking; still no token cut |
| **tool-search** | top-*k* schemas (here *k*=5) | must actually retrieve the right tool |

Grep is a serious baseline on this catalog: most eval queries share tokens with the serialized spec, so **Recall@5 can look fine while MRR is worse**. Dump has trivial recall 1.0 because nothing is retrieved — you paid for every token.

## Architecture

```
query
  ├─ tokenize (camelCase / snake_case, stopwords, light stem, abbrev expand)
  ├─ BM25F over name, namespace, param names, tags, description
  │    compact postings (sorted u32 docs + u16 tf, block-max scores)
  │    Block-Max WAND top-k  (exhaustive oracle in tests)
  ├─ char-trigram candidate gen (typos: "refnd", abbrev: "tx", "k8s")
  └─ int8 hashed bag-of-features (dim 256) dot-product + RRF linear blend
       → top-k tool ids  → inject those JSON schemas only
```

Field weights (BM25F): `name=6.5`, `namespace=3.0`, `params=2.2`, `tags=2.4`, `description=1.0`.

## Reproduce

Every number below is from `./bench/demo.sh` on this VM. Do not copy tables from blog posts; re-run.

```bash
./bench/demo.sh
```

That script `cargo build --release` with `-C target-cpu=native`, runs `cargo test --release --lib`, then the 130-query labeled suite at **N = 500, 2,000, 5,000**.

```bash
cargo test --release --lib
./target/release/tool-search search --n 2000 --k 5 --query "refund a duplicate card charge"
```

## Live playground

Release HTTP server over the **same compiled indexes** (not a JS mock). Pre-builds N = 500 / 2,000 / 5,000, then serves `/`, `POST /api/search`, `GET|POST /api/bench`.

```bash
cargo run --release --bin tool-search-server
# BIND=0.0.0.0:8787 by default
```

Open `/`. The page is a terminal: `./bench/demo.sh` prints the 130-query ANSI tables, the prompt is `$ tool-search --n 5000 `, and `cargo test` shows the lib suite. All of it hits the in-process Rust indexes.

Catalog and labels are deterministic (`src/dataset.rs`). Changing tokenizer, weights, or fusion **will** change the table; that is the point.

## Measured on this VM

Hardware: Intel Xeon, 4 cores, rustc 1.83.0, SIMD flags `avx512f avx2 avx sse4_2`.

Parity: `cargo test --release --lib` → **14 passed; 0 failed**.

Eval: **130** labeled agent queries (keyword, paraphrase, typo, abbreviation, disambiguation) over **88** canonical tools plus synthetic fillers. Latency is CPU search only (warmup 8, 25 timed iters/query). **tokens/q** for tool-search is the sum of `schema_tokens` for the top-5 hits; dump and grep inject the full catalog.

### N = 500 tools  ·  index 793.9 KiB  ·  983 terms  ·  build 26.1 ms

| method | p50 µs | p99 µs | R@5 | MRR@10 | tokens/q | cut % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full Prompt Dump | 621 | 641 | 1.000 | 1.000 | 58,221 | 0.0% |
| Linear Grep Scan | 37 | 92 | 0.969 | 0.867 | 58,221 | 0.0% |
| tool-search (BM25F+Hybrid) | 40 | 83 | 0.958 | 0.919 | 529 | 99.1% |

### N = 2,000 tools  ·  index 3.1 MiB  ·  2,484 terms  ·  build 155.0 ms

| method | p50 µs | p99 µs | R@5 | MRR@10 | tokens/q | cut % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full Prompt Dump | 2455 | 2646 | 1.000 | 1.000 | 237,839 | 0.0% |
| Linear Grep Scan | 170 | 365 | 0.969 | 0.867 | 237,839 | 0.0% |
| tool-search (BM25F+Hybrid) | 83 | 141 | 0.950 | 0.900 | 533 | 99.8% |

### N = 5,000 tools  ·  index 7.9 MiB  ·  5,484 terms  ·  build 702.5 ms

| method | p50 µs | p99 µs | R@5 | MRR@10 | tokens/q | cut % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full Prompt Dump | 6357 | 6669 | 1.000 | 1.000 | 597,750 | 0.0% |
| Linear Grep Scan | 453 | 918 | 0.969 | 0.867 | 597,750 | 0.0% |
| tool-search (BM25F+Hybrid) | 156 | 257 | 0.950 | 0.900 | 533 | 99.9% |

At N=500, linear grep is slightly faster (37 vs 40 µs p50) because the corpus still fits in L2 and hybrid does BM25 + trigram + i8 rerank. By N=5,000, search is **453 → 156 µs p50** and **918 → 257 µs p99**, with **~598k → 533 tokens/query** (99.9% cut). Grep keeps a higher Recall@5 (0.969 vs 0.950) by substring-matching the serialized JSON; hybrid has the better MRR@10 (0.900 vs 0.867) — the relevant tool is ranked higher, which is what you need if you only inject top-5.

Live samples at N=2,000 (one run; µs vary by a few tens):

```
« refund a duplicate card charge »                     90 µs
    1. stripe.create_refund
    2. stripe.list_charges
    3. stripe.create_payment_intent

« open a github pr and request reviewers »            114 µs
    1. github.request_reviewers
    2. github.create_pull_request
    3. github.list_pull_request_reviews

« k8s rollout restart the payments deploy »           142 µs
    1. k8s.rollout_restart
    2. k8s.scale_deployment
    3. k8s.apply_manifest
```

## Layout

| path | role |
| --- | --- |
| `src/schema.rs` | MCP-style tool + JSON dump + token estimate (`ceil(chars/4)`) |
| `src/tokenize.rs` | identifier split, stem, abbrev expand, char trigrams |
| `src/bm25.rs` | BM25F postings, norms, Block-Max WAND, exhaustive oracle |
| `src/hybrid.rs` | trigram fallback, dim-256 i8 vectors, RRF blend |
| `src/baselines.rs` | full prompt dump, linear JSON grep |
| `src/dataset.rs` | deterministic catalog + 130 labeled queries |
| `src/eval.rs` | Recall@5/10, MRR@10, p50/p99 µs, token cut |
| `bench/demo.sh` | release build + test gate + tables |
| `src/bin/server.rs` | HTTP playground; real search + bench |
| `static/index.html` | single-page UI served at `/` |

Zero runtime dependencies. `std` only.
