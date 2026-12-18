# tool-search

Specialized retrieval over MCP / OpenAPI **tool schemas**, so an agent loads a handful of tools per turn instead of stuffing thousands of JSON schemas into the context window — or asking the model to grep a filesystem of specs.

This is a retrieval problem (field-weighted lexical matching, typos/abbreviations, paraphrase) sitting on the hot path of every tool-using agent. The implementation is a small Rust crate: inverted BM25F, inverted character-trigram postings with IDF + DF pruning, int8 hashed-vector rerank, RBAC namespace masks, and calibrated confidence abstention. No embeddings service, no GPU, no invented metrics.

## The bottleneck

| Approach | What the model sees | Failure mode |
| --- | --- | --- |
| Full catalog dump | every tool JSON, every turn | prompt tokens scale with *N*; p50/p99 and $ follow |
| “Just grep the JSON” | still the whole corpus, plus a linear scan | substring hits; weak ranking; still no token cut; cost grows with *N* |
| **tool-search** | top-*k* schemas (here *k*=5) | must actually retrieve the right tool |

Grep is a serious baseline: many queries share tokens with the serialized spec, so **Recall@5 can look fine while MRR is worse**. Dump has trivial recall 1.0 because nothing is retrieved — you paid for every token.

## Architecture

```
query
  ├─ tokenize (camelCase / snake_case, stopwords, light stem, abbrev expand, consonant fold)
  ├─ BM25F over name, namespace, param names, tags, description
  │    compact postings (sorted u32 docs + u16 tf, block-max scores)
  │    inverted build O(postings) — not O(|V| · N)
  │    prefix expansion for shorthand (`dup` → `duplicate`)
  │    Block-Max WAND top-k  (exhaustive oracle in tests)
  ├─ inverted char-trigram postings (token-level, IDF, DF cap / prune)
  │    candidate gen walks query-trigram lists only (no O(N) score array)
  └─ int8 hashed bag-of-features (dim 256) + coverage-gated RRF blend
       → top-k tool ids  → inject those JSON schemas only
       → optional min_score / min_confidence abstention
       → optional allowed_namespaces RBAC mask pushed into retrieval
       → ToolSession: append-only loaded schemas (never reorder / delete mid-TTL)
```

Field weights (BM25F): `name=6.5`, `namespace=3.0`, `params=2.2`, `tags=2.4`, `description=1.0`.

## Reproduce

Every number below was measured on this VM. Do not copy tables from blog posts; re-run.

```bash
./bench/demo.sh --sizes 500,2000,5000,10000,20000
cargo test --release
python3 bench/fetch_real_datasets.py
./bench/run_real_benchmarks.sh
./bench/run_multiturn_benchmark.sh
```

```bash
cargo test --release --lib
./target/release/tool-search search --n 10000 --k 5 --query "refnd dup stripe chrg"
./target/release/tool-search search --n 10000 --k 5 --min-confidence 0.34 --query "rotate leaked prod api key"
./target/release/tool-search search --n 2000 --k 5 --allowed-namespaces github,slack --query "stripe create refund"
./target/release/tool-search eval-multiturn --corpus bench/data/bfcl_multiturn.tools.jsonl --trajectories bench/data/bfcl_multiturn.trajectories.jsonl --k 5
```

## Live playground

Release HTTP server over the **same compiled indexes** (not a JS mock). Pre-builds N = 500 / 2,000 / 5,000, then serves `/`, `POST /api/search`, `GET|POST /api/bench`, plus session-scoped `POST /v1/sessions/{id}/search` and `DELETE /v1/sessions/{id}`.

```bash
cargo run --release --bin tool-search-server
# BIND=0.0.0.0:8787 by default
```

Catalog and labels are deterministic (`src/dataset.rs`). Changing tokenizer, weights, or fusion **will** change the table; that is the point.

## Measured on this VM (synthetic catalog)

Hardware: Intel Xeon, 4 cores, rustc 1.83.0, SIMD flags `avx512f avx2 avx sse4_2`.

Parity: `cargo test --release` → **24 passed; 0 failed** (lib + bins; 19 prior tests plus 5 `ToolSession` invariants).

Eval: **135** labeled agent queries over **89** canonical tools plus synthetic fillers. Latency is CPU search only (warmup 8, 25 timed iters/query). Concurrent QPS uses `--threads 4`. **tokens/q** for tool-search / BM25-only is the sum of `schema_tokens` for the top-5 hits; dump and grep inject the full catalog.

Index build at N=20,000 is **2054.9 ms** (inverted BM25 + inverted trigrams), vs the previous O(|V|·N) / O(N) scan path that took ~19 s.

### N = 500 tools  ·  index 450.1 KiB  ·  1,643 terms  ·  build 48.4 ms

| method | p50 µs | p99 µs | R@5 | R@10 | NDCG@10 | MRR@10 | tokens/q | cut % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full Prompt Dump | 549 | 686 | 1.000 | 1.000 | 1.000 | 1.000 | 58,265 | 0.0% |
| Linear Grep Scan | 69 | 177 | 0.963 | 0.978 | 0.891 | 0.863 | 58,265 | 0.0% |
| BM25-only | 3 | 10 | 0.959 | 0.974 | 0.918 | 0.902 | 507 | 99.1% |
| tool-search (BM25F+Hybrid) | 134 | 410 | 0.970 | 0.978 | 0.943 | 0.933 | 528 | 99.1% |

Concurrent (4 threads): **26,794 QPS**, p50 138 µs, p99 406 µs.

### N = 2,000 tools  ·  index 1.6 MiB  ·  4,134 terms  ·  build 166.6 ms

| method | p50 µs | p99 µs | R@5 | R@10 | NDCG@10 | MRR@10 | tokens/q | cut % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full Prompt Dump | 2237 | 2440 | 1.000 | 1.000 | 1.000 | 1.000 | 237,893 | 0.0% |
| Linear Grep Scan | 297 | 689 | 0.963 | 0.978 | 0.891 | 0.863 | 237,893 | 0.0% |
| BM25-only | 5 | 34 | 0.967 | 0.978 | 0.912 | 0.892 | 511 | 99.8% |
| tool-search (BM25F+Hybrid) | 206 | 487 | 0.970 | 0.978 | 0.937 | 0.924 | 526 | 99.8% |

Concurrent (4 threads): **17,421 QPS**, p50 227 µs, p99 523 µs.

### N = 5,000 tools  ·  index 3.8 MiB  ·  9,100 terms  ·  build 432.8 ms

| method | p50 µs | p99 µs | R@5 | R@10 | NDCG@10 | MRR@10 | tokens/q | cut % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full Prompt Dump | 5627 | 6999 | 1.000 | 1.000 | 1.000 | 1.000 | 597,803 | 0.0% |
| Linear Grep Scan | 772 | 1760 | 0.963 | 0.978 | 0.891 | 0.863 | 597,803 | 0.0% |
| BM25-only | 5 | 75 | 0.967 | 0.978 | 0.907 | 0.885 | 511 | 99.9% |
| tool-search (BM25F+Hybrid) | 304 | 623 | 0.970 | 0.978 | 0.931 | 0.916 | 528 | 99.9% |

Concurrent (4 threads): **12,268 QPS**, p50 325 µs, p99 662 µs.

### N = 10,000 tools  ·  index 7.5 MiB  ·  17,380 terms  ·  build 908.1 ms

| method | p50 µs | p99 µs | R@5 | R@10 | NDCG@10 | MRR@10 | tokens/q | cut % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full Prompt Dump | 11532 | 13830 | 1.000 | 1.000 | 1.000 | 1.000 | 1,196,967 | 0.0% |
| Linear Grep Scan | 1560 | 3523 | 0.963 | 0.978 | 0.891 | 0.863 | 1,196,967 | 0.0% |
| BM25-only | 6 | 132 | 0.967 | 0.978 | 0.907 | 0.885 | 512 | 100.0% |
| tool-search (BM25F+Hybrid) | 417 | 916 | 0.970 | 0.978 | 0.928 | 0.912 | 528 | 100.0% |

Concurrent (4 threads): **8,590 QPS**, p50 447 µs, p99 986 µs.

### N = 20,000 tools  ·  index 14.9 MiB  ·  33,881 terms  ·  build 2054.9 ms

| method | p50 µs | p99 µs | R@5 | R@10 | NDCG@10 | MRR@10 | tokens/q | cut % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full Prompt Dump | 23747 | 31283 | 1.000 | 1.000 | 1.000 | 1.000 | 2,395,823 | 0.0% |
| Linear Grep Scan | 3139 | 7049 | 0.963 | 0.978 | 0.891 | 0.863 | 2,395,823 | 0.0% |
| BM25-only | 7 | 250 | 0.967 | 0.978 | 0.907 | 0.885 | 512 | 100.0% |
| tool-search (BM25F+Hybrid) | 657 | 1550 | 0.970 | 0.978 | 0.928 | 0.912 | 527 | 100.0% |

Concurrent (4 threads): **5,348 QPS**, p50 684 µs, p99 1693 µs.

At N=20,000, hybrid search is **3139 → 657 µs p50** and **7049 → 1550 µs p99** vs linear grep, with **~2.4M → 527 tokens/query**. Hybrid holds **R@5 0.970 vs grep 0.963** and **MRR@10 0.912 vs 0.863**. BM25-only is faster (7 µs p50) but trails hybrid on NDCG@10 (0.907 vs 0.928) and MRR@10 (0.885 vs 0.912) — trigram + coverage is what recovers shorthand/typos.

Live samples at N=2,000:

```
« refund a duplicate card charge »                     238 µs
    1. stripe.create_refund
    2. stripe.list_disputes
    3. stripe.list_charges

« refnd dup stripe chrg »                              221 µs
    1. stripe.create_refund
    2. stripe.list_disputes
    3. stripe.list_charges

« freeze suspicious vendor payout »                     69 µs
    1. ramp.block_vendor_payout
    2. ramp.create_vendor
    3. ramp.freeze_card
```

## Shorthand / typo ranking + abstention (verified)

Same binary, N=10,000 and N=20,000. `--min-confidence 0.34` on the OOD query.

| query | N | #1 | #2 | confidence | abstained |
| --- | ---: | --- | --- | ---: | --- |
| `refnd dup stripe chrg` | 10,000 | `stripe.create_refund` | `stripe.list_disputes` | 0.810 | no |
| `strpe rfnd duplciate chrge` | 10,000 | `stripe.create_refund` | `stripe.list_disputes` | 0.822 | no |
| `k8s pod crashloop restart` | 10,000 | `k8s.rollout_restart` | `k8s.get_pods` | 0.844 | no |
| `freeze suspicious vendor payout` | 10,000 | `ramp.block_vendor_payout` | `ramp.create_vendor` | 0.889 | no |
| `block shady vendor payout` | 10,000 | `ramp.block_vendor_payout` | `ramp.create_vendor` | 0.887 | no |
| `rotate leaked prod api key` | 10,000 | _(empty)_ |  | 0.262 | **yes** |
| `refnd dup stripe chrg` | 20,000 | `stripe.create_refund` | `stripe.list_disputes` | 0.811 | no |
| `strpe rfnd duplciate chrge` | 20,000 | `stripe.create_refund` | `stripe.list_disputes` | 0.823 | no |
| `k8s pod crashloop restart` | 20,000 | `k8s.rollout_restart` | `k8s.get_pods` | 0.845 | no |

Cause of the old failure: query tokens `refnd`/`chrg` were OOV, so BM25 scored every `stripe.*` filler from the namespace token alone. Fix is systematic (not query-specific): consonant-fold terms (`refund`/`refnd` → `rfnd`, `charge`/`chrg` → `chrg`), prefix expansion, token-level IDF trigrams, and a **coverage gate** so a namespace-only hit cannot outrank a tool that also matches action tokens.

RBAC: `--allowed-namespaces github,slack` on `stripe create refund` at N=2,000 returned only `slack.*` / `github.*` tools (no `stripe.*`). Unit test `rbac_never_leaks_disallowed_namespace` enforces the mask inside retrieval.

## Real public benchmarks

Downloaded on this VM by `python3 bench/fetch_real_datasets.py` (HuggingFace resolve URLs, not synthetic fillers).

```bash
./target/release/tool-search eval-dataset \
  --corpus bench/data/bfcl_live.tools.jsonl \
  --queries bench/data/bfcl_live.queries.jsonl \
  --threads 4 --iters 3 --warmup 1

./target/release/tool-search eval-dataset \
  --corpus bench/data/toolret.tools.jsonl \
  --queries bench/data/toolret.queries.jsonl \
  --threads 4 --iters 1 --warmup 0 --grep-max-queries 400
```

### BFCL Live (Gorilla / Berkeley Function Calling Leaderboard)

Pooled unique functions from `BFCL_v3_live_{simple,multiple,parallel,parallel_multiple}.json` + `possible_answer/` ground truth.

**528 functions, 1,351 requests.** Index build **47.1 ms**, index **742.4 KiB**, 4,099 terms. Concurrent 4-thread QPS **4,660** (p50 593 µs, p99 3633 µs). Completeness@10: hybrid **0.868**, grep **0.782**, BM25 **0.871**.

| method | p50 µs | p99 µs | R@5 | R@10 | NDCG@10 | MRR@10 | tokens/q | cut % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full Prompt Dump | 1289 | 1360 | 1.000 | 1.000 | 1.000 | 1.000 | 93,823 | 0.0% |
| Linear Grep Scan | 449 | 1723 | 0.704 | 0.785 | 0.617 | 0.570 | 93,823 | 0.0% |
| BM25-only | 18 | 506 | 0.795 | 0.873 | 0.689 | 0.638 | 1,021 | 98.9% |
| tool-search (BM25F+Hybrid) | 590 | 2792 | 0.802 | 0.870 | 0.704 | 0.658 | 1,064 | 98.9% |

Hybrid beats grep on every ranking metric (R@5 0.802 vs 0.704, NDCG@10 0.704 vs 0.617, MRR@10 0.658 vs 0.570) at a **98.9% token cut**. vs BM25-only, hybrid wins R@5 / NDCG@10 / MRR@10; BM25 is 0.003 higher on R@10 and C@10.

Where grep misses and hybrid (or BM25) does not, from the live run:

- `I need a 'Plus' type Uber from 221B Baker Street…` — gold `uber.ride`; grep top-1 was `events_api.EventsApi.kubernetes_info_events`; BM25/hybrid retrieved `uber.ride2` (same API family; duplicate names in the pooled function set).
- `Could you tell me the current weather conditions in Naples, Florida?` — gold `OpenWeatherMap.get_current_weather`; hybrid top-1 `get_current_weather`.

### ToolRet (ACL 2025, HuggingFace `mangopy/ToolRet-Tools` + `ToolRet-Queries`)

Official pooled corpus: **44,453 tools, 7,960 queries** written to jsonl (HF reports 7,961; one row had an empty query and was dropped). Index build **2890.7 ms**, index **33.2 MiB**, 34,808 terms.

Linear grep over 7,960 × 44,453 serialized docs did not finish in 10 minutes (that *is* the baseline’s scaling failure). Grep quality/latency is therefore reported on the **first 400 official queries**, scored against the **same 44,453-tool index**. Hybrid and BM25 were also measured on the **full 7,960**.

**Fair 400-query sample (all four methods, 44,453-tool corpus).** C@10: hybrid **0.425**, grep **0.365**, BM25 **0.228**. Concurrent 4-thread QPS **487** (p50 5194 µs, p99 30373 µs).

| method | p50 µs | p99 µs | R@5 | R@10 | NDCG@10 | C@10 | MRR@10 | tokens/q | cut % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full Prompt Dump | 59208 | 79826 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 4,638,769 | 0.0% |
| Linear Grep Scan | 22243 | 81077 | 0.399 | 0.437 | 0.348 | 0.365 | 0.357 | 4,638,769 | 0.0% |
| BM25-only | 1236 | 11346 | 0.196 | 0.270 | 0.182 | 0.228 | 0.170 | 652 | 100.0% |
| tool-search (BM25F+Hybrid) | 5604 | 30361 | 0.432 | 0.498 | 0.381 | 0.425 | 0.376 | 593 | 100.0% |

On this real 44k-tool sample hybrid beats both grep and BM25 on NDCG@10, Recall@5/10, Completeness@10, and MRR@10, and cuts **4,638,769 → 593 tokens/query**.

**Full 7,960 queries (hybrid + BM25; grep omitted as it did not complete):**

| method | p50 µs | p99 µs | R@5 | R@10 | NDCG@10 | C@10 | MRR@10 | tokens/q | QPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25-only | 3053 | 31395 | 0.130 | 0.178 | 0.119 | 0.135 | 0.117 | 734 | — |
| tool-search (BM25F+Hybrid) | 11601 | 65645 | 0.265 | 0.317 | 0.249 | 0.244 | 0.265 | 675 | 497 |

Full-set dump latency (serialize entire catalog): p50 **58,654 µs**, p99 **71,583 µs**, **4,638,769 tokens/query**.

Real queries where grep/BM25 miss and hybrid ranks the gold tool #1 (400-query run, 44k corpus):

- `Can you play the music "Shape of You"?` — gold `apibank_tool_71`; hybrid #1 `apibank_tool_71`; grep `toolACE_tool_9228`; BM25 `toolACE_tool_3923`.
- `Can you please query the Morning Routine scene for me?` — gold `apibank_tool_67`; hybrid #1 `apibank_tool_67`; grep `craft_Vqa_tool_20`; BM25 `apigen_tool_3223`.
- `Can you help me modify a reminder for paying bills on March 20th at 12 PM?` — gold `apibank_tool_0,apibank_tool_7`; hybrid #1 `apibank_tool_7`; grep `toolACE_tool_15164`.

## Multi-turn prompt-cache benchmark (real BFCL)

Naive per-turn tool search cuts the MCP tools tax, but **reordering the top-k schemas every turn mutates the prompt prefix** and invalidates the LLM KV / prompt cache. `ToolSession` (`src/session.rs`) keeps a deterministic **append-only** list of loaded schemas: already-injected JSON is never reordered, removed, or re-serialized. New hits are appended in canonical JSON order. Abstention (`confidence < min_confidence`) appends **0** tools. `allowed_namespaces` RBAC is enforced for the whole session. `compact_on_ttl_expiry()` is a no-op until the TTL fully elapses.

Prompt bytes are `[system_prompt + tool_schemas + prior_turns + current_turn]`. Cache accounting is **exact byte-level LCP** of the previous full prompt vs this turn, not a guessed “tool block probably hit”.

**Published prices used for billed $** (documented, not invented):

| vendor | base input | cache write | cache read |
| --- | ---: | ---: | ---: |
| Anthropic Claude Sonnet (prompt caching) | **$3.00 / MTok** | **1.25×** | **0.10×** |
| OpenAI GPT-4o-class (cached input) | **$2.00 / MTok** | **1.00×** | **0.25×** |

Source files (HuggingFace `gorilla-llm/Berkeley-Function-Calling-Leaderboard`): `BFCL_v3_multi_turn_base.json`, `possible_answer/BFCL_v3_multi_turn_base.json`, `multi_turn_func_doc/*.json`. Converted to `bench/data/bfcl_multiturn.tools.jsonl` + `bfcl_multiturn.trajectories.jsonl`. **200 real trajectories, 745 user turns, 129 real tool schemas.** Ground-truth tool names come from `possible_answer` call strings (`cd(...)` → `GorillaFileSystem.cd`), not invented labels.

Hardware for this section: Intel Xeon, 4 cores, rustc 1.83.0, SIMD `avx512f avx2 avx sse4_2`. `cargo test --release` → **24 passed; 0 failed**.

**Prefix hit%** = share of turns `t ≥ 2` whose *entire previous prompt* is a byte prefix of this prompt. That is only true when **no tool is appended** (tools sit *before* the dialogue, so growing the tool list splices bytes in the middle). **Tool pfx%** = previous tool-block NDJSON is a byte prefix of this tool block — the production invariant that keeps already-cached tool schemas valid (Anthropic-style per-tool cache breakpoints).

### Native BFCL multi-turn toolset (129 tools)

Index build **16.4 ms**, **166.3 KiB**, 861 terms.

| strategy | pfx hit% | tool pfx% | tool tok/turn | uncached/sess | write/sess | read/sess | recall% | p50 µs | p99 µs | Anth $/1k sess | OpenAI $/1k sess | avg loaded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full Prompt Dump | 100.0 | 100.0 | 17,685 | 17,913 | 17,913 | 48,597 | 100.0 | 332 | 466 | 81.7520 | 60.1242 | 129.00 |
| Naive Per-Turn Search | 0.2 | 0.2 | 773.5 | 3,365 | 3,365 | 148 | 75.3 | 689 | 2,100 | 12.6643 | 6.8047 | 5.00 |
| Cache-Preserving Append-Only | 1.3 | **100.0** | 1,626.0 | 2,752 | 2,752 | 3,937 | 77.6 | 686 | 1,919 | **11.5007** | 7.4724 | 14.46 |

### Pooled with real BFCL Live (657 tools)

Same 200 trajectories against **129 multi-turn + 528 BFCL Live** schemas (all real). Index build **62.0 ms**, **901.8 KiB**, 4,319 terms.

| strategy | pfx hit% | tool pfx% | tool tok/turn | uncached/sess | write/sess | read/sess | recall% | p50 µs | p99 µs | Anth $/1k sess | OpenAI $/1k sess | avg loaded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full Prompt Dump | 100.0 | 100.0 | 111,442 | 111,669 | 111,669 | 304,084 | 100.0 | 2,018 | 2,941 | 509.9849 | 375.3805 | 657.00 |
| Naive Per-Turn Search | 0.0 | 0.0 | 932.7 | 3,961 | 3,961 | 146 | 62.8 | 1,325 | 3,653 | 14.8970 | 7.9946 | 5.00 |
| Cache-Preserving Append-Only | 0.4 | **100.0** | 2,126.1 | 3,519 | 3,519 | 5,033 | 64.3 | 1,372 | 3,502 | **14.7072** | 9.5550 | 15.91 |

### Pooled with ToolRet subset (3,129 real tools)

Same trajectories plus the first **3,000** real ToolRet tools (`mangopy/ToolRet-Tools`). Index build **347.1 ms**, **3.6 MiB**, 8,462 terms.

| strategy | pfx hit% | tool pfx% | tool tok/turn | uncached/sess | write/sess | read/sess | recall% | p50 µs | p99 µs | Anth $/1k sess | OpenAI $/1k sess | avg loaded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full Prompt Dump | 100.0 | 100.0 | 433,624 | 433,852 | 433,852 | 1,182,031 | 100.0 | 7,632 | 12,527 | 1,981.5534 | 1,458.7191 | 3,129.00 |
| Naive Per-Turn Search | 0.2 | 0.2 | 822.3 | 3,552 | 3,552 | 143 | 66.3 | 2,145 | 5,605 | 13.3637 | 7.1759 | 5.00 |
| Cache-Preserving Append-Only | 0.7 | **100.0** | 1,883.1 | 3,187 | 3,187 | 4,460 | 68.5 | 2,202 | 5,707 | **13.2895** | 8.6041 | 15.95 |

Honest trade-offs, from this VM:

- Dump wins **100% recall** and **100% full-prompt prefix hit** because the catalog never moves — and pays **$81.75 / 1k sessions** (native) to **$1,981 / 1k sessions** (3,129-tool pool) under Anthropic cache pricing.
- Naive keeps the tool block tiny (~0.8k tokens/turn) but **busts the prefix on almost every turn t≥2** (0.0–0.2% full-prompt *and* tool-block prefix hit). Cache-read tokens collapse (~145/session). Follow-up turns cannot reuse a tool from turn 1 unless it happens to be in this turn’s top-5.
- Append-only keeps **100% tool-block prefix bytes** on every `t≥2` turn (max loaded 24–28, not 3,129). Full-prompt prefix hit stays low (0.4–1.3%) because BFCL turns keep introducing *new* tools (`cd` then `grep` then `sort`…) and those bytes are spliced *before* the dialogue — LCP of the *entire* prior prompt therefore stops at the last previously loaded schema. That is real, not a bug in the counter. The win is **~26× more cache-read tokens** than naive (3,937 vs 148 native) plus **higher multi-turn recall** (77.6% vs 75.3% native; gold tools from earlier turns stay loaded). Anthropic $/1k sessions is lowest of the three on every corpus here. OpenAI $/1k is slightly *higher* than naive because write=1.0× and append-only’s larger tool block is written once then mostly read; naive rewrites a smaller block every turn at the write rate.
- Sessions that hop many APIs accumulate schemas (avg loaded ~14–16 vs k=5). Use `max_loaded_tools` and `compact_on_ttl_expiry()` at a TTL boundary — never mid-TTL.

Token estimates are `ceil(bytes/4)` on the serialized prompt (same estimator as single-turn `schema_tokens`). Latency is CPU for `search_turn` (retrieval + prompt render), not GPU TTFT.

## Layout

| path | role |
| --- | --- |
| `src/schema.rs` | MCP-style tool + JSON dump + token estimate (`ceil(chars/4)`) |
| `src/tokenize.rs` | identifier split, stem, abbrev expand, consonant fold, char trigrams |
| `src/bm25.rs` | BM25F postings, inverted build, prefix expansion, WAND, RBAC mask |
| `src/hybrid.rs` | inverted trigram IDF index, coverage fusion, confidence, namespace ACL |
| `src/baselines.rs` | full prompt dump, linear JSON grep |
| `src/dataset.rs` | deterministic catalog + 135 labeled queries |
| `src/eval.rs` | R@k, MRR, NDCG@10, Completeness@10, p50/p99, concurrent QPS |
| `src/jsonl.rs` | std-only JSONL corpus/qrel/trajectory loader |
| `src/session.rs` | append-only `ToolSession`, byte-LCP cache accounting, multi-turn eval |
| `bench/demo.sh` | release build + test gate + scaling tables |
| `bench/fetch_real_datasets.py` | BFCL Live + BFCL multi-turn + ToolRet → `bench/data/*.jsonl` |
| `bench/run_real_benchmarks.sh` | fetch + `eval-dataset` for both public sets |
| `bench/run_multiturn_benchmark.sh` | fetch + dump vs naive vs append-only on real BFCL trajectories |
| `src/bin/server.rs` | HTTP playground; real search + bench + session loader |
| `static/index.html` | single-page UI served at `/` |

Zero runtime crate dependencies. `std` only. Dataset fetch uses Python + `pyarrow` to read HuggingFace parquet.
