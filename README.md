# tool-search / agent-tool-search

Sub-millisecond Rust retrieval over MCP / OpenAPI **tool schemas**, so an agent loads a handful of tools per turn instead of stuffing thousands of JSON schemas into the prompt — and so **multi-turn sessions keep the LLM prompt cache**.

`std` only. No embeddings service, no GPU. BM25F + inverted trigrams + int8 hashed-vector rerank, with RBAC namespace masks and calibrated abstention.

Also in this repo: Lean 4 proofs of the KV-prefix and scoring invariants (`proofs/`), a zero-dependency C11 library (`c/`), and an installable `agent-tool-search` CLI (`query`, `session`, `serve`, `verify`, `bench`).

## Install

```bash
git clone https://github.com/aryanputta/agent-tool-search
cd agent-tool-search
./install.sh                          # cargo install --path .
# or:
cargo install --path .
# or:
cargo install --git https://github.com/aryanputta/agent-tool-search
```

Root `Makefile`: `make build`, `make test`, `make test-c`, `make prove`, `make verify`, `make bench`, `make install`, `make install-c`.

## Query

```bash
agent-tool-search query "refund a duplicate card charge"
agent-tool-search query --catalog data/sample-catalog.jsonl --namespaces stripe,github --top-k 5 --json -- "open a pr"
```

Legacy binary (same engine): `tool-search search --n 2000 --k 5 --query "..."`.

`--catalog` accepts the JSON you already have, or a directory of `.json` / `.jsonl` files (hidden directories, `node_modules`, and `target` are skipped; files are read in sorted path order):

| shape | what gets indexed |
| --- | --- |
| MCP `tools/list`, including `{"result":{"tools":[...]}}` | `name`, `description`, `inputSchema` properties (`required` honored) |
| Anthropic tool array | `input_schema` or `inputSchema`, including `required` |
| OpenAI function calling | inner `function.name` / `function.parameters` |
| OpenAPI 3 / Swagger | one tool per operation (`operationId`, or `method` + path); first tag or path segment is the namespace; parameters and `requestBody` properties are params |
| Any other JSON object, array, or JSONL | one item per record; namespace is the parent folder (or the file name at the catalog root); `id` / `name` / `title` / `key` is the name; remaining fields are searchable text |

```bash
agent-tool-search query --catalog ./mcp/tools.json -- "refund a duplicate card charge"
agent-tool-search query --catalog ./openai/tools.json -- "freeze card"
agent-tool-search query --catalog ./openapi.json -- "create refund"
agent-tool-search query --catalog ./catalog/ --top-k 5 -- "refund policy"
agent-tool-search serve --catalog ./catalog/ --bind 127.0.0.1:8788
```

## MCP / HTTP Serve

```bash
agent-tool-search serve --bind 127.0.0.1:8788
# POST /v1/search          {"query":"...","top_k":5,"namespaces":["github"]}
# POST /v1/sessions/{id}/search
# GET  /health

# JSON-RPC 2.0 MCP stdio (exposes tool_search)
agent-tool-search serve --mcp-stdio --catalog data/sample-catalog.jsonl
```

Playground (existing): `cargo run --release --bin tool-search-server` (`BIND=0.0.0.0:8787`).

## Built-in Benchmark

No dataset download required:

```bash
agent-tool-search bench --quick
agent-tool-search bench --tools 128 --turns 8 --dialogue-tokens 80 --include-search-hop
agent-tool-search bench --tools 1000 --catalog bench/data/bfcl_live.tools.jsonl   # if present
```

Reports query p50/p95/p99 µs and QPS, plus multi-turn prefix-hit% and Anthropic/OpenAI $/1k-sessions for Naive, TopHeader, Domain-Partitioned, and TailInjected. `--dialogue-tokens 0` is the short-chat regime where search-hop overhead can make TailInjected more expensive than Naive; non-zero dialogue is the regime where TailInjected dominates. If `c/ats-c` is built, `make bench` also prints C11 latency beside Rust.

Production-realism tables below are still reproduced with `./bench/demo.sh` and `./bench/run_multiturn_benchmark.sh`.

## C11 Library

Zero external dependencies. `c/include/agent_tool_search.h`, static + shared libs, `ats-c` CLI.

```bash
make -C c CC=gcc          # libagent_tool_search.a/.so and ats-c
make test-c               # ASan+UBSan invariant tests
make install-c            # PREFIX=/usr/local
ats-c query --query "refund a charge"
pkg-config --cflags --libs agent_tool_search
```

## Formal Verification (`proofs/`)

Lean 4 (elan toolchain `leanprover/lean4:v4.15.0`), **Init only** — no Mathlib. `lake build` is fast.

```bash
cd proofs && lake build && lake exe verify-spec ../spec/diff_vectors.txt
# or: make prove
```

| Theorem | File | Claim |
| --- | --- | --- |
| `TailInjectedDeferred` | `PrefixCache.lean` | Previous prompt is a `List.IsPrefix` of the next (`prev ++ suffix`) |
| `TailInjectedDeferred_strict` | | Strict prefix when prior and suffix are non-empty |
| `scanTail_chain` | | Every consecutive pair in a tail-injected session is a prefix |
| `TopHeaderAppend` | | Inserting a schema *before* dialogue breaks `IsPrefix` when heads differ |
| `NaiveActiveSet` | | Replacing the tool-header head token breaks `IsPrefix` |
| `termScore_nonneg` | `Scoring.lean` | BM25F term score ≥ 0 for Nat TF/IDF and `norm > 0` |
| `termScore_mono_tf` | | Higher `tf` never decreases the rational score |
| `termScore_strict_tf` | | Strict increase when `idf > 0` |
| `abstain_empty` / `abstain_below_threshold` | | Empty matches or all scores `< θ` retrieve `[]` |
| `canonical_rank_unique` / `ranking_total_order` | | Score desc, `tool_id` asc is a function (unique ranking) |
| `rbac_sound` | `Rbac.lean` | Every returned tool has `ns ∈ allow` |
| `tail_cheaper_iff` | `Cost.lean` | Exact doubled-cost comparison Tail vs Naive |
| `zeroDialogue_searchHop_naive_wins` | | 2-turn, `D=0`, `S ≥ H` ⇒ Naive cheaper |
| `dialogue_tail_wins` | | `n=3`, `S=H`, `5H < 12D` ⇒ Tail cheaper |

Re-check axioms: `lake build` elaborates `AgentToolSearch/Axioms.lean` (`#print axioms` on every main theorem). There are **no `sorry` / `admit` / custom axioms**. Some theorems depend only on Lean’s built-in `propext` / `Quot.sound`.

`spec/diff_vectors.txt` is the shared checker language for Lean `verify-spec`, `ats-c spec`, and Rust `core_spec` (`agent-tool-search verify`).

## Quickstart (library / legacy CLI)

```bash
git clone https://github.com/aryanputta/agent-tool-search
cd agent-tool-search
cargo build --release
./target/release/tool-search search --n 2000 --k 5 --query "refund a duplicate card charge"
```

HTTP sidecar (same compiled indexes, not a mock):

```bash
cargo run --release --bin tool-search-server   # BIND=0.0.0.0:8787
# one-shot search
curl -s localhost:8787/api/search -d '{"q":"open a github pr","n":5000}'
# multi-turn, tail-injected (frozen header + new schemas at the message tail)
curl -s localhost:8787/v1/sessions/eng-1/search -d '{"q":"refund a duplicate charge","n":5000,"mode":"tail_injected"}'
curl -s -X DELETE localhost:8787/v1/sessions/eng-1
```

Rust library:

```rust
use tool_search::hybrid::HybridIndex;
use tool_search::session::{SessionOpts, ToolSession};

let idx = HybridIndex::build(&tools);
let mut sess = ToolSession::tail_injected("s1", SessionOpts { k: 5, ..Default::default() });
let turn = sess.search_turn(&tools, &idx, "refund a duplicate card charge");
// turn.newly_loaded_schemas, turn.already_loaded_names, turn.cache
```

Reproduce every table in this README:

```bash
cargo test --release
./bench/demo.sh --sizes 500,2000,5000,10000,20000
./bench/run_real_benchmarks.sh
./bench/run_multiturn_benchmark.sh
./bench/run_production_benchmark.sh
```

## The bottleneck

| Approach | What the model sees | Failure mode |
| --- | --- | --- |
| Full catalog dump | every tool JSON, every turn | prompt tokens scale with *N*; $ and TTFT follow |
| Naive per-turn top-*k* | a new tool list each turn | tiny prompt, but **prefix cache bust** when top-*k* changes |
| Top-header append-only | growing tool list in the header | 100% *tool-block* prefix; full-prompt prefix dies when new tools splice *before* dialogue |
| **Tail-injected deferred** | frozen `[system + tool_search meta-tool]`; new schemas only at the **tail** of turn *t* | 100% full-prompt prefix; earlier-turn tools stay available |

Grep is a serious single-turn baseline (Recall@5 can look fine while MRR is worse). Dump has trivial recall 1.0 because nothing is retrieved — you paid for every token.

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

Catalog and labels for the synthetic suite are deterministic (`src/dataset.rs`). Changing tokenizer, weights, or fusion **will** change that table; that is the point.

## Measured on this VM (synthetic catalog)

Hardware: Intel Xeon, 4 cores, rustc 1.83.0, SIMD flags `avx512f avx2 avx sse4_2`.

Parity: `cargo test --release` → **28 passed; 0 failed**. `cargo clippy --all-targets --release -- -D warnings` is clean.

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

## Multi-turn prompt cache (real BFCL v3)

Four strategies, **exact byte-level LCP**, same **200 trajectories / 745 turns** from HuggingFace `gorilla-llm/Berkeley-Function-Calling-Leaderboard` (`BFCL_v3_multi_turn_base.json` + `possible_answer` + `multi_turn_func_doc`). Gold names come from real `possible_answer` call strings (`cd(...)` → `GorillaFileSystem.cd`).

**Prices:** Anthropic Claude Sonnet **$3.00 / MTok**, write **1.25×**, read **0.10×**. OpenAI GPT-4o-class **$2.00 / MTok**, write **1.00×**, read **0.25×**.

**Prefix hit%** = share of turns `t ≥ 2` whose *entire previous prompt* is a byte prefix of this prompt. **Tool pfx%** = previous header tool-block bytes are a prefix of this header tool block.

### Native toolset (129 real tools) · index 12.4 ms · 166.3 KiB

| strategy | pfx hit% | tool pfx% | tool tok/turn | uncached/sess | write/sess | read/sess | recall% | p50 µs | p99 µs | Anth $/1k | OpenAI $/1k | avg loaded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full Prompt Dump | 100.0 | 100.0 | 17,685 | 17,913 | 17,913 | 48,597 | 100.0 | 280 | 423 | 81.7520 | 60.1242 | 129.00 |
| Naive Per-Turn Search | 0.2 | 0.2 | 773.5 | 3,365 | 3,365 | 148 | 75.3 | 680 | 2,135 | 12.6643 | 6.8047 | 5.00 |
| Top-Header Append-Only | 1.3 | 100.0 | 1,626 | 2,752 | 2,752 | 3,937 | 77.6 | 781 | 2,384 | 11.5007 | 7.4724 | 14.46 |
| Tail-Injected Deferred | **100.0** | **100.0** | **100** | 2,601 | 2,601 | 4,639 | **77.6** | 683 | 2,055 | **11.1457** | 7.5216 | 14.46 |

### + BFCL Live (657 real tools) · index 66.6 ms · 901.8 KiB

| strategy | pfx hit% | tool pfx% | tool tok/turn | uncached/sess | recall% | p50 µs | p99 µs | Anth $/1k | OpenAI $/1k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full Prompt Dump | 100.0 | 100.0 | 111,442 | 111,669 | 100.0 | 2,153 | 3,163 | 509.9849 | 375.3805 |
| Naive Per-Turn Search | 0.0 | 0.0 | 932.7 | 3,961 | 62.8 | 1,293 | 3,519 | 14.8970 | 7.9946 |
| Top-Header Append-Only | 0.4 | 100.0 | 2,126 | 3,519 | 64.3 | 1,309 | 3,660 | 14.7072 | 9.5550 |
| Tail-Injected Deferred | **100.0** | **100.0** | **100** | 3,365 | **64.3** | 1,266 | 3,465 | **14.3401** | 9.5989 |

### + ToolRet 3,000 (3,129 real tools) · index 361.4 ms · 3.6 MiB

| strategy | pfx hit% | tool pfx% | tool tok/turn | uncached/sess | recall% | p50 µs | p99 µs | Anth $/1k | OpenAI $/1k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full Prompt Dump | 100.0 | 100.0 | 433,624 | 433,852 | 100.0 | 7,761 | 8,416 | 1,981.5534 | 1,458.7191 |
| Naive Per-Turn Search | 0.2 | 0.2 | 822.3 | 3,552 | 66.3 | 2,187 | 5,815 | 13.3637 | 7.1759 |
| Top-Header Append-Only | 0.7 | 100.0 | 1,883 | 3,187 | 68.5 | 2,272 | 5,958 | 13.2894 | 8.6041 |
| Tail-Injected Deferred | **100.0** | **100.0** | **100** | 3,034 | **68.5** | 2,231 | 5,949 | **12.9256** | 8.6494 |

### Honest caveats

- **Tail-injected** is the layout that actually preserves the *entire* prior prompt (100% pfx hit on 545 turns t≥2) because new schemas are appended *after* previous bytes. Top-header append-only still splices before dialogue (0.4–1.3% full pfx) even though its *tool-block* prefix is 100%.
- Anthropic $/1k is **lowest for tail-injected** on every corpus here (0.10× cache reads on a 100% prefix). OpenAI $/1k is **slightly higher than naive** (write = 1.0×; historical `<|tool_result|>` blocks stay in the prompt). It is still ~8× cheaper than dump on the native set and ~169× cheaper on the 3,129-tool pool.
- Multi-turn recall matches top-header append-only and **beats naive** (77.6% vs 75.3% native) because gold tools from earlier turns stay loaded. Dump is 100% recall at dump prices.
- Sessions that hop many APIs still accumulate schemas (avg ~15, max 24–28). Cap with `max_loaded_tools`; compact only via `compact_on_ttl_expiry()` after the TTL, never mid-window.
- Retrieval is **lexical**. Queries with zero token overlap against the schema can miss; that is a real limit, not hidden by the cache numbers.
- Latency is **CPU `search_turn`** (index + prompt render), not GPU TTFT. Prompt-cache hits should cut TTFT on the vendor side; we do not claim a measured GPU number.
- Token estimates are `ceil(bytes/4)` on the serialized prompt.

## Production Realism: Long Context, Extra Hop & Domain Subagents

Raw BFCL v3 turns are ~150 tokens. Production traces are not: a tool result is typically **2,000 tokens** (API/JSON) or **8,000 tokens** (SQL / PR diff / logs), and those bytes sit *behind* the `tools` header. Mutating that header therefore re-bills tens of thousands of dialogue tokens — unless the layout is tail-injected.

`--include-search-hop` bills the extra LLM round-trip Tail-Injected actually pays when a new tool is discovered: the model emits `tool_search(...)`, schemas return in `tool_result`, then a **second forward pass** re-reads the cached prefix, writes the new schemas, and emits ~**60 output tokens**. Output rates (published, not invented): Anthropic Sonnet **$15.00 / MTok**, OpenAI GPT-4o-class **$10.00 / MTok**. Defaults stay off (`--tool-output-tokens 0`, no extra hop) so the tables above remain reproducible.

`Domain-Partitioned Subagent` is the baseline real Ramp/Google-style teams run: load the **full namespace** of the top retrieval hit (not 3,129 tools in one prompt). 100% prefix hit while the trajectory stays in-domain; header swap on a cross-domain hop.

```bash
./bench/run_production_benchmark.sh
# or one cell:
./target/release/tool-search eval-multiturn \
  --corpus bench/data/bfcl_multiturn.tools.jsonl \
  --trajectories bench/data/bfcl_multiturn.trajectories.jsonl \
  --k 5 --tool-output-tokens 2000 --include-search-hop
```

Same **200 trajectories / 745 turns**. Anth/OpenAI $/1k **include** extra-hop output when the flag is on. Latency is still CPU `search_turn`.

### Dialogue size (k=5, search-hop on) — Native 129 tools · index 11.4 ms · 166.3 KiB

**tool-output-tokens = 0** (raw BFCL; extra hop visible as a pure tax)

| strategy | pfx hit% | recall% | Anth $/1k | OpenAI $/1k | hops/sess | out tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full Prompt Dump | 100.0 | 100.0 | 81.7520 | 60.1242 | 0.00 | 0.0 |
| Naive Per-Turn Search | 0.2 | 75.3 | 12.6643 | **6.8047** | 0.00 | 0.0 |
| Top-Header Append-Only | 1.3 | 77.6 | **11.5007** | 7.4724 | 0.00 | 0.0 |
| Domain-Partitioned Subagent | 68.6 | **84.0** | 20.8457 | 13.0135 | 0.00 | 0.0 |
| Tail-Injected Deferred | 100.0 | 77.6 | 25.0521 | 17.8189 | 3.69 | 221.4 |

**Honesty:** with no dialogue behind the header, Tail-Injected **does not win**. The extra hop (~3.69 searches/session × 60 out tok, plus a full-prompt cached re-read and a second schema write) costs **$13.91 Anth / $10.30 OpenAI per 1k sessions** vs the no-hop table above. Cheapest Anth is Top-Header; cheapest OpenAI is Naive. Domain-Partitioned has the best non-dump recall (full in-domain catalog, 171 cross-domain hops).

**tool-output-tokens = 2,000** (typical API/JSON tool output)

| strategy | pfx hit% | uncached/sess | recall% | Anth $/1k | OpenAI $/1k |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full Prompt Dump | 100.0 | 25,363 | 100.0 | 113.2295 | 80.9242 |
| Naive Per-Turn Search | 0.2 | 22,595 | 75.3 | 84.7828 | 45.2747 |
| Top-Header Append-Only | 1.3 | 21,812 | 77.6 | 83.0327 | 45.6874 |
| Domain-Partitioned Subagent | 68.6 | 16,913 | **84.0** | 67.3307 | **40.3385** |
| Tail-Injected Deferred | 100.0 | 12,300 | 77.6 | **62.2266** | 48.1139 |

**tool-output-tokens = 8,000** (heavy SQL / PR-diff / log output)

| strategy | pfx hit% | uncached/sess | recall% | Anth $/1k | OpenAI $/1k |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full Prompt Dump | 100.0 | 47,713 | 100.0 | 207.6620 | 143.3242 |
| Naive Per-Turn Search | 0.2 | 80,285 | 75.3 | 301.1383 | 160.6847 |
| Top-Header Append-Only | 1.3 | 78,992 | 77.6 | 297.6287 | 160.3324 |
| Domain-Partitioned Subagent | 68.6 | 52,313 | **84.0** | 206.7857 | **122.3135** |
| Tail-Injected Deferred | 100.0 | 34,650 | 77.6 | **173.7501** | 138.9989 |

Naive/Top-Header **re-bill the accumulated dialogue** on every header splice. Tail-Injected reads it at **0.10× / 0.25×**. Domain-Partitioned only re-bills on the 171 in-set domain hops, so it stays cheaper than Naive even at 8k — and **beats Tail-Injected on OpenAI** at both 2k and 8k because it pays zero extra hop.

### Dialogue size (k=5, search-hop on) — + ToolRet 3,000 (3,129 tools) · index 345.5 ms · 3.6 MiB

ToolRet namespaces are fat (avg **173** tools loaded, max **1,470**). That is the real subagent bill, not a 25-tool strawman.

**tool-output-tokens = 0**

| strategy | pfx hit% | tool tok/t | recall% | Anth $/1k | OpenAI $/1k | avg loaded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full Prompt Dump | 100.0 | 433,624 | 100.0 | 1,981.5534 | 1,458.7191 | 3,129 |
| Naive Per-Turn Search | 0.2 | 822 | 66.3 | 13.3637 | **7.1759** | 5.00 |
| Top-Header Append-Only | 0.7 | 1,883 | 68.5 | **13.2895** | 8.6041 | 15.95 |
| Domain-Partitioned Subagent | 58.2 | 27,838 | **73.5** | 335.6003 | 184.4704 | 173.47 |
| Tail-Injected Deferred | 100.0 | 100 | 68.5 | 28.7636 | 20.3132 | 15.95 |

**Honesty:** Domain-Partitioned recall beats Tail (73.5% vs 68.5%) but is **~12×** Tail and **~25×** Naive on Anthropic, because a ToolRet “domain” is not a 25-tool slice. At 0 dialogue, Tail again **loses** to Naive/Top-Header after the extra hop.

**tool-output-tokens = 2,000**

| strategy | pfx hit% | uncached/sess | recall% | Anth $/1k | OpenAI $/1k |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full Prompt Dump | 100.0 | 441,302 | 100.0 | 2,013.0309 | 1,479.5191 |
| Naive Per-Turn Search | 0.2 | 22,782 | 66.3 | 85.4822 | **45.6459** |
| Top-Header Append-Only | 0.7 | 22,337 | 68.5 | 85.1319 | 46.9541 |
| Domain-Partitioned Subagent | 58.2 | 100,983 | **73.5** | 385.4663 | 213.2654 |
| Tail-Injected Deferred | 100.0 | 13,166 | 68.5 | **65.9740** | 50.6682 |

**tool-output-tokens = 8,000**

| strategy | pfx hit% | uncached/sess | recall% | Anth $/1k | OpenAI $/1k |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full Prompt Dump | 100.0 | 463,652 | 100.0 | 2,107.4634 | 1,541.9191 |
| Naive Per-Turn Search | 0.2 | 80,472 | 66.3 | 301.8377 | 161.0559 |
| Top-Header Append-Only | 0.7 | 79,787 | 68.5 | 300.6595 | 162.0041 |
| Domain-Partitioned Subagent | 58.2 | 139,323 | **73.5** | 535.0643 | 299.6504 |
| Tail-Injected Deferred | 100.0 | 35,516 | 68.5 | **177.6055** | **141.7332** |

### k = 5 / 10 / 15 recall-vs-cost (tool-output-tokens = 2,000, search-hop on)

Domain-Partitioned ignores `k` for the loaded set (full namespace of top-1), so its row is constant across k.

**Native 129**

| k | Naive R% | Domain R% | Tail R% | Naive Anth $/1k | Domain Anth $/1k | Tail Anth $/1k | cheapest Anth |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 5 | 75.3 | **84.0** | 77.6 | 84.7828 | 67.3307 | **62.2266** | Tail-Injected |
| 10 | 84.7 | 84.0 | **88.4** | 95.3585 | **67.3307** | 77.4679 | Domain-Partitioned |
| 15 | 89.0 | 84.0 | **92.7** | 105.5376 | **67.3307** | 90.5543 | Domain-Partitioned |

**+ ToolRet 3,129**

| k | Naive R% | Domain R% | Tail R% | Naive Anth $/1k | Domain Anth $/1k | Tail Anth $/1k | cheapest Anth |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 5 | 66.3 | **73.5** | 68.5 | 85.4822 | 385.4663 | **65.9740** | Tail-Injected |
| 10 | 74.8 | 73.5 | **77.9** | 97.2448 | 385.4663 | **88.3375** | Tail-Injected |
| 15 | 78.8 | 73.5 | **82.6** | 108.5615 | 385.4663 | 110.1585 | Top-Header (106.7971) |

OpenAI at native k=5 / 2,000 tok: Domain **$40.34** < Naive **$45.27** < Tail **$48.11**. Extra hops + historical `<|tool_result|>` writes lose to a 0.25× cache-read vendor when the domain slice is small.

### Break-even (this VM)

| Question | Measured answer |
| --- | --- |
| Does Tail-Injected still win *net* after the extra `tool_search` hop? | **Only once dialogue sits behind the header.** At 0 tok/turn it loses to Top-Header/Naive on both corpora. At 2,000 tok/turn it wins Anthropic on both corpora at k=5. At 8,000 tok/turn it wins Anthropic by a wide margin (and OpenAI on the 3,129-tool pool). |
| When does Domain-Partitioned beat Tail on cost? | Native catalog, k≥10, 2,000 tok/turn (fixed ~17-tool namespaces, 84% recall, $67.33 vs Tail $77–$91). Also OpenAI at native 2k/8k. |
| When does Domain-Partitioned lose badly? | Pooled ToolRet: namespaces up to 1,470 tools → **$335–$535 Anth/1k** vs Tail **$29–$178**. |
| When does Naive beat Tail? | Raw BFCL (0 tok) on cost; OpenAI native 2,000 tok ($45.27 vs $48.11); ToolRet k=15 / 2,000 tok Anthropic ($108.56 vs $110.16). |
| Recall vs k | Tail/Top-Header native: 77.6% → 88.4% → 92.7% at k=5/10/15. ToolRet: 68.5% → 77.9% → 82.6%. Domain stays 84.0% native / 73.5% ToolRet (namespace dump, not top-k). |

Tail-Injected extra-hop output alone is **$3.32 Anth / $2.21 OpenAI per 1k sessions** (~221 output tokens/session). The rest of the hop tax is the second cached-prefix read plus a second new-schema write.

## Layout

| path | role |
| --- | --- |
| `src/bin/agent_tool_search.rs` | Installable CLI: query / session / serve / verify / bench |
| `src/core_spec.rs` | Integer spec shared with Lean 4 and C11 |
| `proofs/` | Lean 4 Lake project (KV prefix, BM25F, RBAC, cost) |
| `c/` | Zero-dep C11 library + `ats-c` + ASan tests |
| `spec/diff_vectors.txt` | Differential vectors (Rust ↔ C ↔ Lean) |
| `data/sample-catalog.jsonl` | Bundled catalog for `query` |
| `src/schema.rs` | MCP-style tool + JSON dump + token estimate (`ceil(chars/4)`) |
| `src/tokenize.rs` | identifier split, stem, abbrev expand, consonant fold, char trigrams |
| `src/bm25.rs` | BM25F postings, inverted build, prefix expansion, WAND, RBAC mask |
| `src/hybrid.rs` | inverted trigram IDF index, coverage fusion, confidence, namespace ACL |
| `src/baselines.rs` | full prompt dump, linear JSON grep |
| `src/dataset.rs` | deterministic catalog + 135 labeled queries |
| `src/eval.rs` | R@k, MRR, NDCG@10, Completeness@10, p50/p99, concurrent QPS |
| `src/jsonl.rs` | std-only JSON/JSONL loader (MCP, OpenAI, Anthropic, OpenAPI, generic docs, directories) |
| `src/session.rs` | `ToolSession` / `TailInjectedSession`, `CacheStrategy` (incl. `DomainPartitioned`), byte-LCP + extra-hop accounting |
| `bench/demo.sh` | release build + test gate + scaling tables |
| `bench/fetch_real_datasets.py` | BFCL Live + BFCL multi-turn + ToolRet → `bench/data/*.jsonl` |
| `bench/run_real_benchmarks.sh` | fetch + `eval-dataset` for both public sets |
| `bench/run_multiturn_benchmark.sh` | fetch + dump vs naive vs append-only vs tail-injected on real BFCL trajectories |
| `bench/run_production_benchmark.sh` | long-context + extra-hop + domain-subagent + k-sweep on BFCL × ToolRet |
| `src/bin/server.rs` | HTTP playground; real search + bench + session loader |
| `static/index.html` | single-page UI served at `/` |

Zero runtime crate dependencies. `std` only. Dataset fetch uses Python + `pyarrow` to read HuggingFace parquet.
